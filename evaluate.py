"""Evaluate the trained models on the held-out TEST set and draw every figure.

    python evaluate.py --models resnet18 cnn

Saves to results/:
    metrics.json                 accuracy, per-class precision / recall / F1, ROC-AUC, Grad-CAM check
    training_curves.png          loss, accuracy and validation ROC-AUC per epoch
    confusion_matrix_<model>.png confusion matrix drawn as a seaborn heatmap
    roc_curves.png               one-vs-rest ROC curve per class for the best model
    gradcam_examples.png         Grad-CAM heatmaps on test images, tumour outline in white
"""

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score,
                             roc_auc_score, roc_curve)
from torch.utils.data import DataLoader

from common import CLASSES, BUSIDataset, GradCAM, build_model, denormalize, load_mask, load_split


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    probs, labels = [], []
    for x, y in loader:
        probs.append(torch.softmax(model(x.to(device)), 1).cpu())
        labels.append(y)
    return torch.cat(probs).numpy(), torch.cat(labels).numpy()


def gradcam_check(cam, test_ds, device):
    """How often does the Grad-CAM peak fall inside the tumour mask? (benign + malignant only)

    'Pointing game': for each image with a tumour, find the hottest pixel of the heatmap and
    check whether it lies inside the hand-drawn tumour mask. We also report the share of
    heatmap 'energy' that falls inside the mask."""
    hits, energy, n = 0, [], 0
    for i, (path, label) in enumerate(test_ds.items):
        if CLASSES[label] == "normal":
            continue
        mask = load_mask(path)
        if mask is None or mask.sum() == 0:
            continue
        x, _ = test_ds[i]
        heat, _, _ = cam(x.unsqueeze(0).to(device), class_idx=label)
        r, c = np.unravel_index(np.argmax(heat), heat.shape)
        hits += int(mask[r, c])
        energy.append(float(heat[mask].sum() / (heat.sum() + 1e-8)))
        n += 1
    return dict(images=n, pointing_game_hit_rate=round(hits / n, 4),
                mean_heat_share_inside_tumour=round(float(np.mean(energy)), 4),
                mean_tumour_area_share=None)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=["resnet18", "cnn"])
    p.add_argument("--out", default="results")
    args = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    test_ds = BUSIDataset(load_split()["test"], train=False)
    dl = DataLoader(test_ds, batch_size=64)

    metrics, probs_by_model, trained = {}, {}, {}
    for name in args.models:
        ckpt = os.path.join(args.out, f"{name}_best.pt")
        if not os.path.exists(ckpt):
            print(f"skip {name}: {ckpt} not found")
            continue
        model, layer = build_model(name, pretrained=False)
        model.load_state_dict(torch.load(ckpt, map_location=device))
        model.to(device)
        trained[name] = (model, layer)

        prob, y = predict(model, dl, device)
        pred = prob.argmax(1)
        probs_by_model[name] = (prob, y)
        rep = classification_report(y, pred, target_names=CLASSES, output_dict=True, zero_division=0)
        per_class_auc = {c: roc_auc_score((y == k).astype(int), prob[:, k]) for k, c in enumerate(CLASSES)}
        cm = confusion_matrix(y, pred, labels=[0, 1, 2])
        metrics[name] = dict(
            test_images=int(len(y)),
            accuracy=round(accuracy_score(y, pred), 4),
            macro_f1=round(f1_score(y, pred, average="macro"), 4),
            macro_roc_auc=round(roc_auc_score(y, prob, multi_class="ovr", average="macro"), 4),
            per_class={c: dict(precision=round(rep[c]["precision"], 4), recall=round(rep[c]["recall"], 4),
                               f1=round(rep[c]["f1-score"], 4), roc_auc=round(per_class_auc[c], 4),
                               support=int(rep[c]["support"])) for c in CLASSES},
            confusion_matrix=cm.tolist(),
        )
        print(name, json.dumps(metrics[name], indent=1))

        plt.figure(figsize=(4.6, 3.9))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASSES, yticklabels=CLASSES, cbar=False)
        plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.title(f"Confusion matrix (test): {name}")
        plt.tight_layout(); plt.savefig(os.path.join(args.out, f"confusion_matrix_{name}.png"), dpi=150)
        plt.close()

    if not trained:
        return
    best = max(metrics, key=lambda k: metrics[k]["macro_roc_auc"])

    # ROC curves (one-vs-rest) for the best model
    prob, y = probs_by_model[best]
    plt.figure(figsize=(5, 4.3))
    for k, c in enumerate(CLASSES):
        fpr, tpr, _ = roc_curve((y == k).astype(int), prob[:, k])
        plt.plot(fpr, tpr, label=f"{c} vs rest (AUC = {metrics[best]['per_class'][c]['roc_auc']:.3f})")
    plt.plot([0, 1], [0, 1], "k--", lw=1, label="random guess (AUC = 0.5)")
    plt.xlabel("False positive rate"); plt.ylabel("True positive rate (recall)")
    plt.title(f"ROC curves on the test set ({best})"); plt.legend(loc="lower right", fontsize=8)
    plt.tight_layout(); plt.savefig(os.path.join(args.out, "roc_curves.png"), dpi=150); plt.close()

    # Training curves
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    for name in trained:
        hp = os.path.join(args.out, f"{name}_history.json")
        if not os.path.exists(hp):
            continue
        h = json.load(open(hp))["history"]
        e = [r["epoch"] for r in h]
        ax[0].plot(e, [r["train_loss"] for r in h], label=f"{name} train")
        ax[0].plot(e, [r["val_loss"] for r in h], "--", label=f"{name} val")
        ax[1].plot(e, [r["train_acc"] for r in h], label=f"{name} train")
        ax[1].plot(e, [r["val_acc"] for r in h], "--", label=f"{name} val")
        ax[2].plot(e, [r["val_auc"] for r in h], label=f"{name} val")
    for a, t in zip(ax, ["Loss", "Accuracy", "Validation ROC-AUC (macro)"]):
        a.set_title(t); a.set_xlabel("epoch"); a.legend(fontsize=7)
    plt.tight_layout(); plt.savefig(os.path.join(args.out, "training_curves.png"), dpi=150); plt.close()

    # Grad-CAM with the best model
    model, layer = trained[best]
    cam = GradCAM(model, layer)
    metrics[best]["gradcam_check"] = gradcam_check(cam, test_ds, device)
    metrics[best]["gradcam_check"].pop("mean_tumour_area_share")
    print("Grad-CAM check:", metrics[best]["gradcam_check"])

    rng = np.random.default_rng(0)
    idx = []
    for k in [2, 2, 2, 1, 1, 1, 0, 0]:   # 3 malignant, 3 benign, 2 normal
        pool = [i for i, (_, l) in enumerate(test_ds.items) if l == k and i not in idx]
        idx.append(int(rng.choice(pool)))
    fig, ax = plt.subplots(2, len(idx), figsize=(2.3 * len(idx), 5.8))
    for j, i in enumerate(idx):
        x, label = test_ds[i]
        heat, pc, pr = cam(x.unsqueeze(0).to(device))
        img = denormalize(x)
        mask = load_mask(test_ds.items[i][0])
        ax[0, j].imshow(img); ax[0, j].axis("off")
        ax[0, j].set_title(f"true: {CLASSES[label]}", fontsize=8)
        ax[1, j].imshow(img); ax[1, j].imshow(heat, cmap="jet", alpha=0.45); ax[1, j].axis("off")
        if mask is not None and mask.any():
            ax[1, j].contour(mask, levels=[0.5], colors="white", linewidths=0.8)
        ax[1, j].set_title(f"pred: {CLASSES[pc]} ({pr[pc]:.2f})", fontsize=8)
    fig.suptitle(f"Grad-CAM heatmaps ({best}): red = regions that drove the prediction, white = tumour outline")
    plt.tight_layout(h_pad=1.6); plt.savefig(os.path.join(args.out, "gradcam_examples.png"), dpi=150); plt.close()

    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump({"best_model": best, "models": metrics}, f, indent=2)
    print("best model:", best, "| figures and metrics.json saved in", args.out)


if __name__ == "__main__":
    main()
