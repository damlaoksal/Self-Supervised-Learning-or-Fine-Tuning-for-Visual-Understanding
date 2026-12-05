## Self-Supervised Learning or Fine-Tuning for Visual Understanding

## Table of Contents
 
## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Project Structure](#2-project-structure)
3. [Environment Setup](#3-environment-setup)
4. [Dataset Preparation](#4-dataset-preparation)
5. [Running Experiments](#5-running-experiments)
6. [Evaluation Metrics](#6-evaluation-metrics)
7. [Results and Visualizations](#7-results-and-visualizations)
8. [Model Checkpoints](#8-model-checkpoints)
9. [References](#9-references)
 
## 1. Project Overview
 
This project investigates the effect of self-supervised learning and transfer learning on image classification performance using the CIFAR-10 dataset.
 
ResNet18 is used as the backbone architecture, and three main training approaches are compared:
 
- **Training from Scratch:** ResNet18 is trained from random initialization.
- **Self-Supervised Learning (SimCLR):** ResNet18 is pretrained using contrastive learning and subsequently fine-tuned on CIFAR-10.
- **ImageNet Pretraining:** An ImageNet-pretrained ResNet18 is fine-tuned on CIFAR-10.
 
Additionally, linear evaluation is performed using the frozen encoder learned through SimCLR to assess the quality of its learned representations.
 
## 2. Project Structure

```text

CMP722_Assignment/
├── checkpoints/
│   ├── imagenet/
│   ├── scratch/
│   ├── simclr/
│   │   └── linear_evaluation/
│   ├── simclr_224/
│   └── simclr_224_finetune/
├── data/
│   └── cifar-10-batches-py/
├── logs/
│   ├── evaluation/
│   ├── imagenet/
│   ├── linear_evaluation/
│   ├── scratch/
│   └── simclr/
├── results/
│   ├── final_comparison/
│   ├── imagenet/
│   ├── linear_evaluation/
│   ├── plots/
│   ├── scratch/
│   ├── simclr/
│   ├── simclr_224/
│   └── simclr_224_finetune/
├── scripts/
├── src/
├── requirements.txt
└── README.md
```
 

### Main Source Files

| File | Description |
|---|---|
| `models.py` | ResNet18 and SimCLR model definitions |
| `dataset.py` | CIFAR-10 dataset loading and DataLoader creation |
| `augmentations.py` | Data augmentation and preprocessing pipelines |
| `losses.py` | NT-Xent contrastive loss implementation |
| `train_scratch.py` | ResNet18 training from scratch at 32×32 |
| `scratch_224.py` | ResNet18 training from scratch at 224×224 |
| `train_simclr.py` | SimCLR self-supervised pretraining at 32×32 |
| `train_simclr_224.py` | SimCLR self-supervised pretraining at 224×224 |
| `finetune_simclr.py` | Fine-tuning the SimCLR-pretrained encoder at 32×32 |
| `finetune_simclr_224.py` | Fine-tuning the SimCLR-pretrained encoder at 224×224 |
| `linear_evaluation.py` | Linear evaluation using frozen SimCLR features |
| `finetune_imagenet.py` | Fine-tuning ImageNet-pretrained ResNet18 at 224×224 |
| `evaluate.py` | Final model evaluation and comparison |
| `plot_training_curves.py` | Training and validation curve visualization |
| `plot_confusion_matrices.py` | Confusion matrix visualization |

 
## 3. Environment Setup
 
The experiments were conducted using Python 3.11, PyTorch 2.8.0, and CUDA 12.8 on the TRUBA computing infrastructure.
 
Create and activate the Conda environment:
 
```bash
conda create -n CMP722_Assignment_ENV python=3.11 -y
conda activate CMP722_Assignment_ENV
```
 
Install the required dependencies:
 
```bash
pip install -r requirements.txt
```
 
Verify the PyTorch and CUDA installation:
 
```bash
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'Not available')"
```
 

## 4. Dataset Preparation

The project uses the **CIFAR-10** dataset.

CIFAR-10 consists of 60,000 color images of size 32×32, distributed across 10 classes. It contains 50,000 training images and 10,000 test images.

The dataset is handled by `src/dataset.py` and is automatically downloaded into the project's `data/` directory if it is not already available locally.

Alternatively, it can be downloaded manually from the [official website](https://www.cs.toronto.edu/~kriz/cifar.html). Download the Python version, extract the archive, and place the `cifar-10-batches-py/` directory inside the project's `data/` directory.

Expected directory structure:

```text
data/
└── cifar-10-batches-py/
    ├── data_batch_1
    ├── data_batch_2
    ├── data_batch_3
    ├── data_batch_4
    ├── data_batch_5
    ├── test_batch
    └── batches.meta
```

 
## 5. Running Experiments
 
Experiments can be launched on the TRUBA cluster using the SLURM scripts in the `scripts/` directory.
 
```bash
sbatch scripts/run_scratch.sh
sbatch scripts/run_scratch_224.sh
sbatch scripts/run_simclr.sh
sbatch scripts/run_finetune_simclr.sh
sbatch scripts/run_simclr_224.sh
sbatch scripts/run_simclr_224_ft.sh
sbatch scripts/run_linear_evaluation.sh
sbatch scripts/run_imagenet_224.sh
sbatch scripts/run_evaluation.sh
```
 
## 6. Evaluation Metrics
 
The classification models are evaluated on the CIFAR-10 test set using:
 
- **Accuracy:** Measures the proportion of correctly classified test images.
- **Macro F1-score:** Calculates the F1-score independently for each class and averages the results with equal class weighting.
- **Confusion Matrix:** Provides a class-wise view of correct and incorrect predictions.
 
Training and validation loss and accuracy are also monitored throughout training.
 
## 7. Results and Visualizations
 
Generated outputs are organized into the following directories:
 
| Directory | Contents |
|---|---|
| `checkpoints/` | Trained model checkpoints |
| `logs/` | SLURM job and training logs |
| `results/scratch/` | Scratch training results |
| `results/simclr/` | SimCLR pretraining and fine-tuning results |
| `results/imagenet/` | ImageNet fine-tuning results |
| `results/linear_evaluation/` | Linear evaluation results |
| `results/final_comparison/` | Final evaluation metrics and confusion matrices |
| `results/plots/` | Training curves and confusion matrix visualizations |
 
Generate the comparison plots from the project root directory:
 
```bash
python -m src.plot_training_curves
python -m src.plot_confusion_matrices
```

 
## 8. Model Checkpoints

Pretrained and fine-tuned model checkpoints are available on Google Drive.

**[Download Model Checkpoints](https://drive.google.com/drive/folders/1st43rtt0OtQ5V1rA_ynh2aCCT_0Sp0yY?usp=drive_link)**

Download the checkpoint files and place them in the corresponding
directories under the project's `checkpoints/` folder.
 
## 9. References
 
1. Chen, T., Kornblith, S., Norouzi, M., & Hinton, G. (2020). *A Simple Framework for Contrastive Learning of Visual Representations*. International Conference on Machine Learning (ICML).
2. He, K., Zhang, X., Ren, S., & Sun, J. (2016). *Deep Residual Learning for Image Recognition*. IEEE Conference on Computer Vision and Pattern Recognition (CVPR).
3. Krizhevsky, A. (2009). *Learning Multiple Layers of Features from Tiny Images*. University of Toronto.

## Damla Oksal