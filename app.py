"""Gradio web app: upload a breast ultrasound image, get the class probabilities and a Grad-CAM heatmap.

    python app.py            # opens http://127.0.0.1:7860
    python app.py --share    # also gives a temporary public link (useful on Colab)

Research demo only. It is not a medical device and must not be used for diagnosis.
"""

import argparse

import gradio as gr
import matplotlib.cm as cm
import numpy as np
import torch
from PIL import Image

from common import CLASSES, GradCAM, build_model, denormalize, get_transforms

MODEL_NAME = "resnet18"
CKPT = f"results/{MODEL_NAME}_best.pt"

model, layer = build_model(MODEL_NAME, pretrained=False)
model.load_state_dict(torch.load(CKPT, map_location="cpu"))
model.eval()
cam = GradCAM(model, layer)
tf = get_transforms(train=False)


def predict(image: Image.Image):
    """PIL image -> ({class: probability}, Grad-CAM overlay image)."""
    if image is None:
        return {}, None
    x = tf(image.convert("L").convert("RGB")).unsqueeze(0)
    heat, pred, probs = cam(x)
    img = denormalize(x[0])
    overlay = 0.55 * img + 0.45 * cm.jet(heat)[..., :3]
    overlay = Image.fromarray((np.clip(overlay, 0, 1) * 255).astype(np.uint8))
    return {c: float(p) for c, p in zip(CLASSES, probs)}, overlay


demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="Breast ultrasound image"),
    outputs=[gr.Label(num_top_classes=3, label="Prediction"),
             gr.Image(type="pil", label="Grad-CAM: where the model looked")],
    title="Breast Cancer Identification Classifier (BUSI, ResNet-18)",
    description="Upload a breast ultrasound image. The model predicts normal / benign / malignant "
                "and shows a Grad-CAM heatmap. Research demo only, not for medical diagnosis.",
    flagging_mode="never",
)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", action="store_true")
    demo.launch(share=ap.parse_args().share)
