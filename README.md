# Transfer Learning Across Medical Image Domains: BloodMNIST → PathMNIST

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/anneliisel/medmnist-transfer-learning/blob/main/notebooks/transfer_learning_pathmnist.ipynb)
![Python](https://img.shields.io/badge/python-3-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-CNN-ee4c2c)

Do features learned on one biomedical imaging task help on a different one? This project takes a small CNN pretrained on **BloodMNIST** (8 blood-cell types) and tests whether it helps classify **PathMNIST** (9 colorectal-histology tissue types) when only **4,500 training images** are available.

Three strategies are compared under identical conditions (same seed, mini-batch order, optimizer, learning rate and epoch budget):

| Strategy | What is trained | Trainable parameters |
|---|---|---:|
| **Scratch** | Randomly initialized CNN, all layers | 28,777 |
| **Frozen** | Pretrained convolutional features frozen; only the new 9-way classifier | 5,193 |
| **Fine-tuned** | Pretrained CNN, all layers | 28,777 |

## Results

Test-set performance, using each model's best checkpoint by validation macro F1:

| Model | Test accuracy | Test macro F1 | Test loss | Best epoch | Train time (s)* |
|---|---:|---:|---:|---:|---:|
| **Scratch** | **0.764** | **0.711** | 0.887 | 15 | 48.7 |
| Frozen | 0.542 | 0.446 | 1.277 | 12 | 47.1 |
| Fine-tuned | 0.732 | 0.648 | **0.780** | 14 | 48.2 |

\*15 epochs on a single T4 GPU.

![Learning curves for the three strategies](results/learning_curves.png)

**Key findings**

- **Neither transfer strategy beat training from scratch** on accuracy or macro F1. BloodMNIST features did not carry over well to histology images.
- **Frozen features were clearly the weakest** (macro F1 0.45). With only the classifier trainable, training and validation loss stayed high throughout.
- **Fine-tuning recovered most of that gap** (macro F1 0.65) but still trailed scratch. Interestingly, it reached the *lowest* test loss (0.78 vs. 0.89), so the ranking depends on the metric.
- **Two classes were hard for every model:** debris and cancer-associated stroma. In the scratch model's confusion matrix, stroma is most often mistaken for debris (110 images) and for colorectal adenocarcinoma epithelium (78 images).
- Training time was nearly identical (47–49 s) because the network is tiny; the differences are in generalization, not cost.

<details>
<summary><b>Per-class precision / recall (test set)</b></summary>

| Class | Scratch P / R | Frozen P / R | Fine-tuned P / R |
|---|:---:|:---:|:---:|
| adipose | 0.93 / 0.89 | 0.88 / 0.90 | 0.88 / 0.97 |
| background | 0.86 / 1.00 | 0.90 / 0.97 | 0.90 / 0.99 |
| debris | 0.41 / 0.60 | 0.14 / 0.37 | 0.33 / 0.27 |
| lymphocytes | 0.67 / 0.86 | 0.47 / 0.23 | 0.93 / 0.65 |
| mucus | 0.88 / 0.63 | 0.45 / 0.49 | 0.74 / 0.71 |
| smooth muscle | 0.70 / 0.59 | 0.17 / 0.10 | 0.45 / 0.54 |
| normal colon mucosa | 0.67 / 0.68 | 0.48 / 0.24 | 0.66 / 0.71 |
| cancer-associated stroma | 0.58 / 0.40 | 0.17 / 0.19 | 0.30 / 0.20 |
| colorectal adenocarcinoma epithelium | 0.78 / 0.82 | 0.55 / 0.62 | 0.74 / 0.76 |

Full-precision values: [`results/per_class_metrics.csv`](results/per_class_metrics.csv). Confusion matrices: [scratch](results/confusion_matrix_scratch.png), [frozen](results/confusion_matrix_frozen.png), [fine-tuned](results/confusion_matrix_finetuned.png).

</details>

## Approach

**Data.** [MedMNIST v2](https://medmnist.com/) 28×28 RGB images. PathMNIST uses a random 4,500-image subset of the training split (fixed seed) and the complete original validation (10,004 images) and test (7,180 images) splits.

![Example PathMNIST images, one per class](results/sample_images.png)

**Model.** A compact CNN: three blocks of 3×3 convolution → ReLU → 2×2 max-pool (16, 32, 64 filters), then a linear classifier on the flattened 576-d features. For transfer, the 8-way BloodMNIST classifier is replaced by a freshly initialized 9-way layer; the three experimental models all start from the *same* new classifier weights.

**Training and evaluation.**
- Adam, learning rate 1e-3, batch size 128, 15 epochs, cross-entropy loss.
- Fixed seeds, deterministic cuDNN, and a shared generator so every model sees the same sequence of shuffled mini-batches.
- The best epoch is chosen by **validation macro F1**, which weights all nine classes equally. Macro F1 is computed over full-split predictions rather than averaged across batches.

## Limitations and possible extensions

- Each configuration was run **once with a single seed**; differences of a few points in macro F1 (e.g. scratch vs. fine-tuned) should be read with caution.
- All strategies used the same learning rate (1e-3). Fine-tuning a pretrained network often benefits from a smaller rate, or from different rates for pretrained and new layers, so the fine-tuned result may understate what that strategy can do.
- Ideas to extend this: partial unfreezing (training only the last conv block), multiple seeds with confidence intervals, data augmentation, a larger training subset, and a stronger pretrained backbone.

## Repository structure

```
.
├── notebooks/
│   └── transfer_learning_pathmnist.ipynb   # full experiment with saved outputs
├── weights/                                # trained checkpoints (PyTorch state_dicts)
├── results/                                # figures and metric tables
├── requirements.txt
└── README.md
```

## Trained weights

[`weights/`](weights/) holds the exact checkpoints behind the results above, saved as PyTorch `state_dict`s for the CNN defined in the notebook (about 117–119 KB each):

| File | Model | Output classes |
|---|---|:---:|
| [`hw3_cnn_weights.pt`](weights/hw3_cnn_weights.pt) | Source CNN pretrained on BloodMNIST, the starting point for transfer | 8 |
| [`hw4_scratch_weights.pt`](weights/hw4_scratch_weights.pt) | Scratch, best checkpoint (epoch 15) | 9 |
| [`hw4_frozen_weights.pt`](weights/hw4_frozen_weights.pt) | Frozen features, best checkpoint (epoch 12) | 9 |
| [`hw4_finetune_weights.pt`](weights/hw4_finetune_weights.pt) | Fine-tuned, best checkpoint (epoch 14) | 9 |

Load one with the `CNN` class from the notebook:

```python
import torch
model = CNN(num_classes=9)   # use num_classes=8 for hw3_cnn_weights.pt
model.load_state_dict(torch.load("weights/hw4_finetune_weights.pt",
                                 map_location="cpu", weights_only=True))
model.eval()
```

## Reproducing

The notebook is written for Google Colab with a GPU runtime (Runtime → Change runtime type), and the Colab badge above opens it directly. It installs `medmnist`, downloads PathMNIST automatically, and reads and writes checkpoints in `MyDrive/Deep_Learning_Homework/` on Google Drive. To reproduce the results, upload [`weights/hw3_cnn_weights.pt`](weights/hw3_cnn_weights.pt) to that Drive folder before running. Re-running the training cells regenerates the three `hw4_*` checkpoints.

To run locally instead, install the dependencies, replace the Google Drive cells with a local checkpoint path (for example `weights/`), and open the notebook in Jupyter:

```bash
pip install -r requirements.txt
jupyter notebook notebooks/transfer_learning_pathmnist.ipynb
```

## Acknowledgments and data

This project was completed as coursework for a deep learning class. The course supplied scaffolding for data loading, the training/evaluation/plotting helpers and the report format; my own contributions are the transfer-learning setup (replacing the classifier, freezing layers, building the three comparable experimental conditions), running the experiments, and the analysis.

Data: [MedMNIST v2](https://medmnist.com/), licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

> Yang, J., Shi, R., Wei, D. *et al.* MedMNIST v2 — A large-scale lightweight benchmark for 2D and 3D biomedical image classification. *Scientific Data* 10, 41 (2023). https://doi.org/10.1038/s41597-022-01721-8
