# Deep Learning on Medical Images: MLP vs. CNN and Transfer Learning

Anneliise Larson  
Texas Christian University  
COSC 50523 – Deep Learning | Fall 2026

![Python](https://img.shields.io/badge/python-3-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-CNN-ee4c2c)

This project has two parts. Both use PyTorch and small 28×28 medical images from [MedMNIST](https://medmnist.com/).

| | Notebook | Question | Data |
|---|---|---|---|
| **Part 1** | [`01_bloodmnist_mlp_vs_cnn.ipynb`](notebooks/01_bloodmnist_mlp_vs_cnn.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/anneliisel/medmnist-transfer-learning/blob/main/notebooks/01_bloodmnist_mlp_vs_cnn.ipynb) | Does a small CNN do better than a much bigger MLP at classifying blood cells? | BloodMNIST (8 classes) |
| **Part 2** | [`02_transfer_learning_pathmnist.ipynb`](notebooks/02_transfer_learning_pathmnist.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/anneliisel/medmnist-transfer-learning/blob/main/notebooks/02_transfer_learning_pathmnist.ipynb) | Does the CNN from Part 1 help on a different kind of medical image when there is little training data? | PathMNIST (9 classes), 4,500 training images |

The CNN I trained in Part 1 is the pretrained model I use in Part 2.

---

## Part 1: MLP vs. CNN on BloodMNIST

I trained an MLP and a CNN to classify eight types of blood cells. Both used the same settings: Adam, learning rate 0.001, batch size 128, and 30 epochs. For each model I kept the checkpoint from the epoch with the best validation macro F1. (Macro F1 gives every class the same weight, so small classes count as much as big ones.)

The data has 11,959 training, 1,712 validation, and 3,421 test images.

| Model | Parameters | Train time (s)* | Test accuracy | Test macro F1 |
|---|---:|---:|---:|---:|
| MLP | 1,338,120 | 116.5 | 87.52% | 0.863 |
| **CNN** | **28,200** | 118.3 | **92.25%** | **0.908** |

\*30 epochs on a T4 GPU.

![Learning curves for the MLP and CNN](results/part1_bloodmnist/learning_curves.png)

**What I found**

- The CNN did better than the MLP, even though it has about 47 times fewer parameters (28,200 vs. 1,338,120). Its test accuracy was 92.25% compared to 87.52%.
- Training time was about the same (116.5 vs. 118.3 seconds).
- The MLP's training loss kept going down, but its validation loss stopped improving and went up and down in the later epochs. This may mean it was overfitting. The CNN's training and validation losses stayed close together.
- Immature granulocytes, monocytes, and basophils were the hardest classes for both models. Both models sometimes predicted monocytes (class 5) as immature granulocytes (class 3): 36 of 284 for the MLP and 31 of 284 for the CNN.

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

More exact values: [`results/part1_bloodmnist/per_class_metrics.csv`](results/part1_bloodmnist/per_class_metrics.csv). Confusion matrices: [MLP](results/part1_bloodmnist/confusion_matrix_mlp.png), [CNN](results/part1_bloodmnist/confusion_matrix_cnn.png).

</details>

---

## Part 2: Transfer learning from BloodMNIST to PathMNIST

PathMNIST has nine types of colon tissue. I only used 4,500 training images, to see if starting from the Part 1 CNN would help. I compared three models, all trained with the same settings (Adam, learning rate 0.001, batch size 128, 15 epochs):

| Model | What was trained | Trainable parameters |
|---|---|---:|
| **Scratch** | A new CNN with random weights, all layers | 28,777 |
| **Frozen** | The Part 1 CNN with its convolutional layers frozen; only the new classifier was trained | 5,193 |
| **Fine-tuned** | The Part 1 CNN, all layers | 28,777 |

For the Part 1 CNN, I replaced the 8-output classifier with a new 9-output layer. All three models start from the same new classifier weights.

### Results

Test results, using each model's best epoch by validation macro F1:

| Model | Test accuracy | Test macro F1 | Test loss | Best epoch | Train time (s)* |
|---|---:|---:|---:|---:|---:|
| **Scratch** | **0.764** | **0.711** | 0.887 | 15 | 48.7 |
| Frozen | 0.542 | 0.446 | 1.277 | 12 | 47.1 |
| Fine-tuned | 0.732 | 0.648 | **0.780** | 14 | 48.2 |

\*15 epochs on a T4 GPU.

![Learning curves for the three models](results/part2_pathmnist/learning_curves.png)

**What I found**

- Training from scratch did the best. Starting from the blood-cell CNN did not help much in my experiment.
- The frozen model was the worst (macro F1 0.45). Its training and validation loss stayed high.
- The fine-tuned model did better than the frozen model (macro F1 0.65) but not as well as scratch (0.71). It did have the lowest test loss (0.78, compared to 0.89 for scratch).
- Debris and cancer-associated stroma were the hardest classes for all three models. In the scratch model, stroma was most often mistaken for debris (110 images) and for colorectal adenocarcinoma epithelium (78 images).
- All three models took about the same time to train (47 to 49 seconds).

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

More exact values: [`results/part2_pathmnist/per_class_metrics.csv`](results/part2_pathmnist/per_class_metrics.csv). Confusion matrices: [scratch](results/part2_pathmnist/confusion_matrix_scratch.png), [frozen](results/part2_pathmnist/confusion_matrix_frozen.png), [fine-tuned](results/part2_pathmnist/confusion_matrix_finetuned.png).

</details>

### Details

- I used a random 4,500-image subset of the PathMNIST training set. I used the full validation set (10,004 images) and test set (7,180 images).
- All three models used the same random seed and saw the same batches in the same order.
- The CNN has three blocks of convolution, ReLU, and max pooling (16, 32, and 64 filters), followed by one linear layer.

![Example PathMNIST images, one per class](results/part2_pathmnist/sample_images.png)

---

## What I would try next

- I only ran each experiment once, so small differences (like scratch vs. fine-tuned) might not be real.
- I used the same learning rate (0.001) for everything. Fine-tuning often works better with a smaller learning rate, so the fine-tuned model might do better with some tuning.
- Other ideas: only unfreezing the last block of the CNN, running several random seeds, adding data augmentation, and using more PathMNIST training images.

## Repository structure

```
.
├── notebooks/
│   ├── 01_bloodmnist_mlp_vs_cnn.ipynb        # Part 1: MLP vs. CNN (with saved outputs)
│   └── 02_transfer_learning_pathmnist.ipynb  # Part 2: transfer learning
├── weights/                                  # trained models (PyTorch state_dicts)
├── results/
│   ├── part1_bloodmnist/                     # figures and tables
│   └── part2_pathmnist/
├── requirements.txt
└── README.md
```

## Trained weights

The [`weights/`](weights/) folder has the saved models:

| File | What it is |
|---|---|
| [`hw3_mlp_weights.pt`](weights/hw3_mlp_weights.pt) | Part 1 MLP (1,338,120 parameters) |
| [`hw3_cnn_weights.pt`](weights/hw3_cnn_weights.pt) | Part 1 CNN with 8 outputs; the starting point for Part 2 |
| [`hw4_scratch_weights.pt`](weights/hw4_scratch_weights.pt) | Part 2 scratch model (epoch 15) |
| [`hw4_frozen_weights.pt`](weights/hw4_frozen_weights.pt) | Part 2 frozen model (epoch 12) |
| [`hw4_finetune_weights.pt`](weights/hw4_finetune_weights.pt) | Part 2 fine-tuned model (epoch 14) |

The `hw3_*` files are from the Part 1 training run that Part 2 started from. I re-ran Part 1 later to save the outputs in its notebook, so the numbers there may be a little different from these files.

To load one, use the `CNN` class from the notebooks:

```python
import torch
model = CNN(num_classes=9)   # use num_classes=8 for hw3_cnn_weights.pt
model.load_state_dict(torch.load("weights/hw4_finetune_weights.pt",
                                 map_location="cpu", weights_only=True))
model.eval()
```

## Running the notebooks

Both notebooks run in Google Colab with a GPU (Runtime → Change runtime type). Click the Colab badges above to open them. They install `medmnist`, download the data, and save checkpoints to `MyDrive/Deep_Learning_Homework/` on Google Drive.

- Part 1 trains the MLP and CNN and saves `hw3_mlp_weights.pt` and `hw3_cnn_weights.pt`.
- Part 2 needs `hw3_cnn_weights.pt` in that Drive folder. Run Part 1 first, or upload [`weights/hw3_cnn_weights.pt`](weights/hw3_cnn_weights.pt) yourself.

To run them on your own computer, install the packages, change the Google Drive cells to use a local folder, and open the notebooks with Jupyter:

```bash
pip install -r requirements.txt
jupyter notebook notebooks/
```

## Data

[MedMNIST v2](https://medmnist.com/), licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

> Yang, J., Shi, R., Wei, D. *et al.* MedMNIST v2 — A large-scale lightweight benchmark for 2D and 3D biomedical image classification. *Scientific Data* 10, 41 (2023). https://doi.org/10.1038/s41597-022-01721-8
