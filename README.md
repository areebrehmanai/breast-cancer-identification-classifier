# Breast Cancer Identification Classifier (Breast Ultrasound, CNN + Grad-CAM)

A deep learning classifier that sorts breast ultrasound images into **normal**, **benign** (non-cancerous) and **malignant** (cancerous). It compares a small CNN trained from scratch with a pretrained **ResNet-18**, reports accuracy, precision, recall, F1 and **ROC-AUC**, and uses **Grad-CAM heatmaps** to check whether the model looks at the tumour. A **Gradio** web app serves the trained model.

I first worked on breast cancer classification during my Nodebook internship (2025). This repository is a new, more complete version that I built in November 2026 on the public BUSI ultrasound dataset, adding a CNN, ROC-AUC and Grad-CAM.

> Research and learning project only. It is not a medical device and must not be used for diagnosis.

## Results (held-out test set, 117 images)

| Model | Accuracy | Macro F1 | Macro ROC-AUC | Malignant recall | Malignant ROC-AUC |
| --- | --- | --- | --- | --- | --- |
| **ResNet-18 (ImageNet-pretrained, fine-tuned)** | **85.5%** | **0.846** | **0.960** | **87.1%** (27 of 31) | **0.966** |
| Small CNN (from scratch) | 45.3% | 0.463 | 0.804 | 80.6% (25 of 31) | 0.904 |

Per class, ResNet-18:

| Class | Precision | Recall | F1 | ROC-AUC (one-vs-rest) | Test images |
| --- | --- | --- | --- | --- | --- |
| normal | 0.704 | 0.950 | 0.809 | 0.971 | 20 |
| benign | 0.931 | 0.818 | 0.871 | 0.943 | 66 |
| malignant | 0.844 | 0.871 | 0.857 | 0.966 | 31 |

Confusion matrix (rows = actual, columns = predicted: normal, benign, malignant):

```
normal     19   1   0
benign      7  54   5
malignant   1   3  27
```

**Grad-CAM check.** On the 97 test images that have a tumour, the hottest point of the ResNet-18 heatmap falls inside the doctor-drawn tumour mask in **53.6%** of images ("pointing game"). On average, 30.5% of the heatmap's total weight lies inside the tumour outline. The masks are used only for this check, never for training.

![Grad-CAM examples](results/gradcam_examples.png)
![ROC curves](results/roc_curves.png)
![Training curves](results/training_curves.png)
![Confusion matrix](results/confusion_matrix_resnet18.png)

## Pipeline

1. **Data.** BUSI: 780 breast ultrasound images from 600 women aged 25 to 75, collected at Baheya Hospital, Cairo (Al-Dhabyani et al., 2020). Three classes: normal 133, benign 437, malignant 210. Each tumour image comes with a hand-drawn mask.
2. **Preprocessing.** Grayscale images copied to 3 channels (pretrained models expect RGB), resized to 224 x 224, normalised with ImageNet mean and standard deviation.
3. **Augmentation (training images only).** Random horizontal flip, rotation up to 10 degrees, brightness and contrast jitter of 20%.
4. **Split.** Stratified 70 / 15 / 15: 546 train, 117 validation, 117 test, each with the same class proportions (`prepare_data.py`, seed 42, saved in `splits.csv`). The test set is used once, at the end.
5. **Models.**
   - *Small CNN from scratch:* 4 blocks of Conv 3x3 + BatchNorm + ReLU + MaxPool (32, 64, 128, 256 filters), global average pooling, dropout 0.4, linear layer to 3 classes.
   - *ResNet-18, transfer learning:* ImageNet-pretrained weights, the final layer replaced by dropout 0.3 + a linear layer to 3 classes, and all layers fine-tuned at a small learning rate.
6. **Training.** Cross-entropy loss with class weights (normal 1.96, benign 0.59, malignant 1.24), because benign images are the majority. Adam optimiser with weight decay 1e-4; learning rate 1e-4 for ResNet-18 and 1e-3 for the CNN, halved when validation AUC stops improving for 3 epochs. Batch size 32, up to 25 epochs, **early stopping** with patience 6 on validation macro ROC-AUC, keeping the best checkpoint. The CNN stopped early at epoch 12; ResNet-18 kept improving and ran all 25 epochs (about 17 minutes on a laptop CPU).
7. **Evaluation.** Accuracy, per-class precision, recall and F1, macro F1, one-vs-rest ROC-AUC per class and macro average, ROC curves, and a confusion matrix drawn as a seaborn heatmap.
8. **Explainability.** Grad-CAM on the last convolutional block (`layer4` of ResNet-18), compared against the tumour masks.
9. **Deployment.** `app.py` loads the trained ResNet-18 into a Gradio web app: upload an ultrasound image and get the three class probabilities plus the Grad-CAM overlay.

## How to run

```bash
pip install -r requirements.txt
```

**Get the data.** Download the "Breast Ultrasound Images Dataset" (BUSI) from Kaggle and unzip it so that the folders look like `data/Dataset_BUSI_with_GT/{normal,benign,malignant}/`, with each image next to its `_mask` file(s). In Colab:

```python
import kagglehub, shutil
path = kagglehub.dataset_download("aryashah2k/breast-ultrasound-images-dataset")
shutil.copytree(f"{path}/Dataset_BUSI_with_GT", "data/Dataset_BUSI_with_GT")
```

**Train, evaluate, deploy:**

```bash
python prepare_data.py               # stratified split -> splits.csv
python train.py --model resnet18     # main model (a few minutes on a Colab GPU)
python train.py --model cnn          # baseline
python evaluate.py                   # test metrics + all figures in results/
python app.py --share                # Gradio app (public link on Colab)
```

My trained weights are included: `results/resnet18_best.pt` (ResNet-18, 45 MB) and `results/cnn_best.pt`, so `evaluate.py` and `app.py` work right away. Running `train.py` again overwrites them.

## Files

| File | What it does |
| --- | --- |
| `common.py` | Dataset loading, augmentation, the two models, Grad-CAM |
| `prepare_data.py` | Stratified train / validation / test split |
| `train.py` | Training loop with class weights, LR scheduling and early stopping |
| `evaluate.py` | Test metrics, confusion matrix, ROC curves, training curves, Grad-CAM figure and check |
| `app.py` | Gradio web app for the trained model |
| `results/` | Trained weights, metrics (`metrics.json`), training and evaluation logs, and figures from my run |

## Libraries

PyTorch and torchvision (models, training, augmentation), scikit-learn (stratified split, metrics, ROC-AUC), NumPy, Pillow, Matplotlib and seaborn (figures), Gradio (web app).

## What I learned and limitations

- **Transfer learning matters on small medical datasets.** With only 546 training images, the CNN from scratch overfits and is unstable (validation accuracy jumped between 19% and 57%), while ImageNet features give ResNet-18 a strong start.
- **Accuracy alone hides the important errors.** For cancer, missing a malignant tumour is the costly mistake, so I track malignant recall and ROC-AUC. ResNet-18 missed 4 of 31 malignant images (1 called normal, 3 called benign).
- **Grad-CAM only partly agrees with the doctors' masks** (53.6% pointing-game hits). Some BUSI images contain the sonographer's calliper marks and text around the lesion, so the model may partly use these shortcuts. A next step is to crop or inpaint the marks and check again.
- **The test set is small (117 images) and comes from one hospital,** so the numbers have wide uncertainty. Next steps: 5-fold cross-validation, longer training (the ResNet validation AUC was still rising at epoch 25), EfficientNet, and testing on a second dataset.

## Reference

Al-Dhabyani, W., Gomaa, M., Khaled, H., and Fahmy, A. (2020). Dataset of breast ultrasound images. *Data in Brief*, 28, 104863.
