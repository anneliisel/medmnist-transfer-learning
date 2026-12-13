# Deep Learning on Medical Images: MLP vs. CNN and Transfer Learning on MedMNIST

Anneliise Larson  
Texas Christian University  
COSC 50523 – Deep Learning | Fall 2026

![Python](https://img.shields.io/badge/python-3-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-CNN-ee4c2c)

Two connected PyTorch experiments on 28×28 biomedical images from [MedMNIST](https://medmnist.com/):

| | Notebook | Question | Data |
|---|---|---|---|
| **Part 1** | [`01_bloodmnist_mlp_vs_cnn.ipynb`](notebooks/01_bloodmnist_mlp_vs_cnn.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/anneliisel/medmnist-transfer-learning/blob/main/notebooks/01_bloodmnist_mlp_vs_cnn.ipynb) | Does a small CNN beat a much larger MLP at classifying blood cells? | BloodMNIST, 8 classes |
| **Part 2** | [`02_transfer_learning_pathmnist.ipynb`](notebooks/02_transfer_learning_pathmnist.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/anneliisel/medmnist-transfer-learning/blob/main/notebooks/02_transfer_learning_pathmnist.ipynb) | Do the CNN's features transfer to a different medical domain when labeled data is scarce? | PathMNIST, 9 classes, 4,500 training images |

The CNN trained in Part 1 is the pretrained model used in Part 2.

---

## Part 1: MLP vs. CNN on BloodMNIST

An MLP (flatten → 512 → 256 → 8) and a three-block CNN are trained on eight blood-cell types (11,959 training, 1,712 validation and 3,421 test images; the classes are imbalanced) with the identical procedure: Adam, learning rate 1e-3, batch size 128, 30 epochs, a shared seed and mini-batch order, and best-epoch selection by validation macro F1.

| Model | Parameters | Train time (s)* | Test accuracy | Test macro F1 |
|---|---:|---:|---:|---:|
| MLP | 1,338,120 | 116.5 | 87.52% | 0.863 |
| **CNN** | **28,200** | 118.3 | **92.25%** | **0.908** |

\*30 epochs on a single T4 GPU.

![Learning curves for the MLP and CNN](results/part1_bloodmnist/learning_curves.png)

**Key findings**

- **The CNN was more accurate with roughly 47× fewer parameters** (28,200 vs. 1,338,120): +4.7 points of test accuracy and +0.045 macro F1. This suggests that convolutional structure matters more than raw capacity for this task.
- **Training cost was comparable** (116.5 s vs. 118.3 s).
- **The MLP overfit more.** Its training loss kept falling (to about 0.1) while its validation loss plateaued near 0.4 and fluctuated in later epochs; the CNN's training and validation losses stayed much closer together.
- **Immature granulocytes, monocytes and basophils were among the weakest classes for both models;** platelets and eosinophils were the easiest. Monocytes (class 5) were sometimes predicted as immature granulocytes (class 3) by both models: 36 of 284 monocyte images for the MLP and 31 of 284 for the CNN.

<details>
<summary><b>Per-class precision / recall (test set)</b></summary>

| Class | MLP P / R | CNN P / R |
|---|:---:|:---:|
| basophil | 0.80 / 0.74 | 0.86 / 0.82 |
| eosinophil | 0.93 / 0.97 | 0.99 / 0.98 |
| erythroblast | 0.94 / 0.84 | 0.97 / 0.89 |
| immature granulocytes | 0.74 / 0.77 | 0.84 / 0.83 |
| lymphocyte | 0.82 / 0.90 | 0.80 / 0.95 |
| monocyte | 0.75 / 0.83 | 0.82 / 0.85 |
| neutrophil | 0.94 / 0.88 | 0.98 / 0.97 |
| platelet | 0.99 / 1.00 | 1.00 / 1.00 |

Full-precision values: [`results/part1_bloodmnist/per_class_metrics.csv`](results/part1_bloodmnist/per_class_metrics.csv). Confusion matrices: [MLP](results/part1_bloodmnist/confusion_matrix_mlp.png), [CNN](results/part1_bloodmnist/confusion_matrix_cnn.png).

</details>

---

## Part 2: Transfer learning, BloodMNIST → PathMNIST

Do features learned on blood cells help classify **colorectal-histology tissue** (PathMNIST, 9 classes) when only **4,500 training images** are available? Three strategies are compared under identical conditions (same seed, mini-batch order, optimizer, learning rate and epoch budget):

| Strategy | What is trained | Trainable parameters |
|---|---|---:|
| **Scratch** | Randomly initialized CNN, all layers | 28,777 |
| **Frozen** | Pretrained convolutional features frozen; only the new 9-way classifier | 5,193 |
| **Fine-tuned** | Pretrained CNN, all layers | 28,777 |

### Results

Test-set performance, using each model's best checkpoint by validation macro F1:

| Model | Test accuracy | Test macro F1 | Test loss | Best epoch | Train time (s)* |
|---|---:|---:|---:|---:|---:|
| **Scratch** | **0.764** | **0.711** | 0.887 | 15 | 48.7 |
| Frozen | 0.542 | 0.446 | 1.277 | 12 | 47.1 |
| Fine-tuned | 0.732 | 0.648 | **0.780** | 14 | 48.2 |

\*15 epochs on a single T4 GPU.

![Learning curves for the three strategies](results/part2_pathmnist/learning_curves.png)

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

Full-precision values: [`results/part2_pathmnist/per_class_metrics.csv`](results/part2_pathmnist/per_class_metrics.csv). Confusion matrices: [scratch](results/part2_pathmnist/confusion_matrix_scratch.png), [frozen](results/part2_pathmnist/confusion_matrix_frozen.png), [fine-tuned](results/part2_pathmnist/confusion_matrix_finetuned.png).

</details>

### Approach

**Data.** PathMNIST uses a random 4,500-image subset of the training split (fixed seed) and the complete original validation (10,004 images) and test (7,180 images) splits.

![Example PathMNIST images, one per class](results/part2_pathmnist/sample_images.png)

**Model.** The Part 1 CNN: three blocks of 3×3 convolution → ReLU → 2×2 max-pool (16, 32, 64 filters), then a linear classifier on the flattened 576-d features. For transfer, the 8-way BloodMNIST classifier is replaced by a freshly initialized 9-way layer; the three experimental models all start from the *same* new classifier weights.

**Training and evaluation.**
- Adam, learning rate 1e-3, batch size 128, 15 epochs, cross-entropy loss.
- Fixed seeds, deterministic cuDNN, and a shared generator so every model sees the same sequence of shuffled mini-batches.
- The best epoch is chosen by **validation macro F1**, which weights all classes equally. Macro F1 is computed over full-split predictions rather than averaged across batches.

---

## Limitations and possible extensions

- Each configuration was run **once with a single seed**; differences of a few points (e.g. scratch vs. fine-tuned in Part 2, or MLP vs. CNN in Part 1) should be read with caution.
- In Part 2 all strategies used the same learning rate (1e-3). Fine-tuning a pretrained network often benefits from a smaller rate, or from different rates for pretrained and new layers, so the fine-tuned result may understate what that strategy can do.
- Ideas to extend this: partial unfreezing (training only the last conv block), multiple seeds with confidence intervals, data augmentation, a larger PathMNIST training subset, and a stronger pretrained backbone.

## Repository structure

```
.
├── notebooks/
│   ├── 01_bloodmnist_mlp_vs_cnn.ipynb        # Part 1: MLP vs. CNN (with saved outputs)
│   └── 02_transfer_learning_pathmnist.ipynb  # Part 2: transfer learning
├── weights/                                  # trained checkpoints (PyTorch state_dicts)
├── results/
│   ├── part1_bloodmnist/                     # figures and metric tables
│   └── part2_pathmnist/
├── requirements.txt
└── README.md
```

## Trained weights

[`weights/`](weights/) holds the exact checkpoints behind the results above, saved as PyTorch `state_dict`s for the models defined in the notebooks:

| File | Model | Size |
|---|---|---:|
| [`hw3_mlp_weights.pt`](weights/hw3_mlp_weights.pt) | Part 1 MLP, best checkpoint (1,338,120 parameters) | 5.4 MB |
| [`hw3_cnn_weights.pt`](weights/hw3_cnn_weights.pt) | Part 1 CNN, 8 classes; the pretrained starting point for Part 2 | 117 KB |
| [`hw4_scratch_weights.pt`](weights/hw4_scratch_weights.pt) | Part 2 scratch, best checkpoint (epoch 15), 9 classes | 119 KB |
| [`hw4_frozen_weights.pt`](weights/hw4_frozen_weights.pt) | Part 2 frozen features, best checkpoint (epoch 12), 9 classes | 119 KB |
| [`hw4_finetune_weights.pt`](weights/hw4_finetune_weights.pt) | Part 2 fine-tuned, best checkpoint (epoch 14), 9 classes | 119 KB |

The `hw3_*` checkpoints come from the Part 1 training run that Part 2 started from. Part 1 was later re-run to save the outputs shown in its notebook, so the numbers there may differ slightly from those of these checkpoints.

Load a CNN checkpoint with the `CNN` class from either notebook:

```python
import torch
model = CNN(num_classes=9)   # use num_classes=8 for hw3_cnn_weights.pt
model.load_state_dict(torch.load("weights/hw4_finetune_weights.pt",
                                 map_location="cpu", weights_only=True))
model.eval()
```

## Reproducing

Both notebooks are written for Google Colab with a GPU runtime (Runtime → Change runtime type); the Colab badges above open them directly. They install `medmnist`, download the data automatically, and read and write checkpoints in `MyDrive/Deep_Learning_Homework/` on Google Drive.

- **Part 1** trains both models from scratch and saves `hw3_mlp_weights.pt` and `hw3_cnn_weights.pt` there.
- **Part 2** loads `hw3_cnn_weights.pt` from that folder. Run Part 1 first, or upload [`weights/hw3_cnn_weights.pt`](weights/hw3_cnn_weights.pt) to the Drive folder. Re-running its training cells regenerates the three `hw4_*` checkpoints.

To run locally instead, install the dependencies, replace the Google Drive cells with a local checkpoint path (for example `weights/`), and open a notebook in Jupyter:

```bash
pip install -r requirements.txt
jupyter notebook notebooks/
```

## Data

[MedMNIST v2](https://medmnist.com/), licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

> Yang, J., Shi, R., Wei, D. *et al.* MedMNIST v2 — A large-scale lightweight benchmark for 2D and 3D biomedical image classification. *Scientific Data* 10, 41 (2023). https://doi.org/10.1038/s41597-022-01721-8
