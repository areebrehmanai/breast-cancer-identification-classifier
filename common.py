"""Shared code: dataset, stratified split, the two models, and Grad-CAM.

Dataset: BUSI (Breast Ultrasound Images, Al-Dhabyani et al., 2020).
780 breast ultrasound images from 600 women, in three classes:
    normal (133), benign (437), malignant (210).
Each image comes with a hand-drawn tumour mask, which we use only to CHECK
whether Grad-CAM looks at the tumour (never for training).
"""

import glob
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset
from torchvision import models, transforms

CLASSES = ["normal", "benign", "malignant"]
IMG_SIZE = 224
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]  # ImageNet statistics
# Layout of the Kaggle download: one folder per class, each image next to its mask(s),
# e.g. benign/benign (1).png and benign/benign (1)_mask.png
DATA_DIR = "data/Dataset_BUSI_with_GT"
MASK_DIR = DATA_DIR
SPLIT_FILE = "splits.csv"


# ----------------------------------------------------------------- data
def list_images(data_dir=DATA_DIR):
    """All (path, label) pairs; mask files are skipped."""
    items = []
    for label, cls in enumerate(CLASSES):
        for p in sorted(glob.glob(os.path.join(data_dir, cls, "*.png"))):
            if "_mask" not in os.path.basename(p):
                items.append((p, label))
    return items


def load_split(split_file=SPLIT_FILE):
    """Read splits.csv -> {"train": [(path, label)], "val": [...], "test": [...]}."""
    out = {"train": [], "val": [], "test": []}
    with open(split_file) as f:
        next(f)
        for line in f:
            path, label, split = line.rstrip("\n").rsplit(",", 2)
            out[split].append((path, int(label)))
    return out


def get_transforms(train: bool):
    """Train: light augmentation. Val/test: only resize + normalise."""
    steps = [transforms.Resize((IMG_SIZE, IMG_SIZE))]
    if train:
        steps += [
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
        ]
    steps += [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
    return transforms.Compose(steps)


class BUSIDataset(Dataset):
    """Ultrasound images are grayscale; we copy them to 3 channels for ImageNet models.
    Images are loaded once and kept in memory (the whole dataset is small)."""

    def __init__(self, items, train=False):
        self.items = items
        self.tf = get_transforms(train)
        self.cache = [Image.open(p).convert("L").convert("RGB").resize((256, 256)) for p, _ in items]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.tf(self.cache[i]), self.items[i][1]


def load_mask(img_path, size=IMG_SIZE):
    """Union of all tumour masks for one image (some images have 2-3 masks)."""
    cls = os.path.basename(os.path.dirname(img_path))
    stem = os.path.splitext(os.path.basename(img_path))[0]
    paths = glob.glob(os.path.join(MASK_DIR, cls, glob.escape(stem) + "_mask*.png"))
    if not paths:
        return None
    m = np.zeros((size, size), dtype=bool)
    for p in paths:
        m |= np.array(Image.open(p).convert("L").resize((size, size))) > 127
    return m


# ----------------------------------------------------------------- models
class SmallCNN(nn.Module):
    """Baseline CNN trained from scratch: 4 conv blocks (32-64-128-256 filters)."""

    def __init__(self, n_classes=3):
        super().__init__()

        def block(cin, cout):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )

        self.features = nn.Sequential(block(3, 32), block(32, 64), block(64, 128), block(128, 256))
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.4), nn.Linear(256, n_classes)
        )

    def forward(self, x):
        return self.head(self.features(x))


# ImageNet-pretrained ResNet-18 (timm "a1" recipe). Same layer names as torchvision's resnet18,
# so it loads straight into it. Downloaded once and cached by PyTorch.
IMAGENET_WEIGHTS_URL = ("https://github.com/rwightman/pytorch-image-models/releases/download/"
                        "v0.1-rsb-weights/resnet18_a1_0-d63eafa0.pth")


def build_model(name: str, pretrained: bool = True, n_classes: int = 3):
    """Returns (model, target_layer_for_gradcam)."""
    if name == "cnn":
        m = SmallCNN(n_classes)
        return m, m.features[-1]
    if name == "resnet18":
        m = models.resnet18()
        if pretrained:
            sd = torch.hub.load_state_dict_from_url(IMAGENET_WEIGHTS_URL, map_location="cpu")
            m.load_state_dict(sd)
        m.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(m.fc.in_features, n_classes))
        return m, m.layer4
    raise ValueError(f"unknown model {name}")


# ----------------------------------------------------------------- Grad-CAM
class GradCAM:
    """Grad-CAM: which part of the image pushed the model towards a class.

    1. Forward the image and keep the feature maps of the last conv layer.
    2. Backpropagate the score of the chosen class to those feature maps.
    3. Average the gradients over each feature map -> one weight per channel.
    4. Weighted sum of the feature maps, ReLU, resize to image size, scale to 0..1.
    """

    def __init__(self, model, target_layer):
        self.model = model
        self.acts = None
        self.grads = None
        target_layer.register_forward_hook(self._save_acts)
        target_layer.register_full_backward_hook(self._save_grads)

    def _save_acts(self, module, inp, out):
        self.acts = out.detach()

    def _save_grads(self, module, grad_in, grad_out):
        self.grads = grad_out[0].detach()

    def __call__(self, x, class_idx=None):
        self.model.eval()
        x = x.clone().requires_grad_(True)
        logits = self.model(x)
        if class_idx is None:
            class_idx = int(logits.argmax(1)[0])
        self.model.zero_grad()
        logits[0, class_idx].backward()
        weights = self.grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.acts).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam.cpu().numpy(), class_idx, torch.softmax(logits, 1)[0].detach().cpu().numpy()


def denormalize(t):
    """Normalised tensor (3,H,W) -> numpy image (H,W,3) in 0..1 for plotting."""
    img = t.cpu().numpy().transpose(1, 2, 0) * np.array(STD) + np.array(MEAN)
    return np.clip(img, 0, 1)
