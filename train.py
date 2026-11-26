"""Train a breast ultrasound classifier: normal / benign / malignant.

    python train.py --model resnet18      # transfer learning (main model)
    python train.py --model cnn           # small CNN from scratch (baseline)

Saves to results/: <model>_best.pt (best weights by validation ROC-AUC) and <model>_history.json.
"""

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from common import BUSIDataset, build_model, load_split


def run_epoch(model, loader, loss_fn, device, optimizer=None):
    train = optimizer is not None
    model.train(train)
    total_loss, correct, n = 0.0, 0, 0
    probs, labels = [], []
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = loss_fn(logits, y)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            n += len(y)
            probs.append(torch.softmax(logits, 1).detach().cpu())
            labels.append(y.cpu())
    probs, labels = torch.cat(probs).numpy(), torch.cat(labels).numpy()
    # Macro one-vs-rest ROC-AUC: an AUC for each class against the other two, then the average.
    auc = roc_auc_score(labels, probs, multi_class="ovr", average="macro")
    return total_loss / n, correct / n, auc


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="resnet18", choices=["resnet18", "cnn"])
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=None, help="default: 1e-4 for resnet18, 1e-3 for cnn")
    p.add_argument("--patience", type=int, default=6, help="early stopping on validation ROC-AUC")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="results")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)
    lr = args.lr or (1e-4 if args.model == "resnet18" else 1e-3)

    split = load_split()
    train_ds = BUSIDataset(split["train"], train=True)
    val_ds = BUSIDataset(split["val"], train=False)
    print(f"train {len(train_ds)} | val {len(val_ds)} | device {device}")
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=64)

    # Class weights: benign images outnumber the others, so mistakes on the
    # smaller classes (normal, malignant) are given more weight in the loss.
    y_train = np.array([y for _, y in split["train"]])
    counts = np.bincount(y_train, minlength=3)
    weights = torch.tensor(len(y_train) / (3 * counts), dtype=torch.float32, device=device)
    print("train class counts [normal, benign, malignant]:", counts.tolist(),
          "| loss weights:", [round(w, 2) for w in weights.tolist()])

    model, _ = build_model(args.model, pretrained=True)
    model.to(device)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)

    history, best_auc, bad_epochs = [], -1.0, 0
    ckpt = os.path.join(args.out, f"{args.model}_best.pt")
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc, tr_auc = run_epoch(model, train_dl, loss_fn, device, optimizer)
        va_loss, va_acc, va_auc = run_epoch(model, val_dl, loss_fn, device)
        scheduler.step(va_auc)
        history.append(dict(epoch=epoch, train_loss=tr_loss, train_acc=tr_acc, train_auc=tr_auc,
                            val_loss=va_loss, val_acc=va_acc, val_auc=va_auc))
        print(f"epoch {epoch:2d} | train loss {tr_loss:.3f} acc {tr_acc:.3f} | "
              f"val loss {va_loss:.3f} acc {va_acc:.3f} auc {va_auc:.3f} | {time.time() - t0:.0f}s",
              flush=True)
        if va_auc > best_auc:
            best_auc, bad_epochs = va_auc, 0
            torch.save(model.state_dict(), ckpt)
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"early stopping: no validation AUC improvement for {args.patience} epochs")
                break

    with open(os.path.join(args.out, f"{args.model}_history.json"), "w") as f:
        json.dump({"args": vars(args), "lr": lr, "best_val_auc": best_auc,
                   "epochs_run": len(history), "minutes": round((time.time() - t0) / 60, 1),
                   "history": history}, f, indent=2)
    print(f"best validation AUC {best_auc:.3f}; saved {ckpt}")


if __name__ == "__main__":
    main()
