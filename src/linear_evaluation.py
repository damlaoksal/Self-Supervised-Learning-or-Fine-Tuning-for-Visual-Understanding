
import os
import csv
import random

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from src.dataset import get_dataloaders
from src.models import SimCLRModel


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

# Select GPU when available; otherwise, use CPU.
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Training configuration.
SEED = 42
BATCH_SIZE = 128
EPOCHS = 50
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0001

# Early stopping configuration.
PATIENCE = 12
MIN_DELTA = 0.0001

# Path to the encoder weights obtained from SimCLR pretraining.
ENCODER_CHECKPOINT = "checkpoints/simclr/simclr_encoder.pth"

# Directories for saving classifier checkpoints and evaluation results.
CHECKPOINT_DIR = "checkpoints/simclr/linear_evaluation"
RESULTS_DIR = "results/linear_evaluation"


# --------------------------------------------------
# REPRODUCIBILITY
# --------------------------------------------------

def set_seed(seed):
    """Set random seeds for improved experiment reproducibility."""

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    # Set random seeds for all available CUDA devices.
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# --------------------------------------------------
# FEATURE EXTRACTOR AND LINEAR CLASSIFIER
# --------------------------------------------------

def create_linear_evaluation_model():

    # Initialize the SimCLR architecture.
    simclr_model = SimCLRModel()

    # Load the pretrained encoder weights.
    encoder_state = torch.load(
        ENCODER_CHECKPOINT,
        map_location="cpu",
        weights_only=True
    )

    # Load pretrained weights into the encoder.
    simclr_model.encoder.load_state_dict(
        encoder_state,
        strict=True
    )

    encoder = simclr_model.encoder

    # Freeze all encoder parameters.
    # The encoder will not be updated during linear evaluation.
    for parameter in encoder.parameters():
        parameter.requires_grad = False

    # Keep the encoder in evaluation mode.
    encoder.eval()

    # ResNet18 produces 512-dimensional feature vectors.
    # Only this linear classification layer will be trained.
    classifier = nn.Linear(512, 10)

    return encoder.to(DEVICE), classifier.to(DEVICE)


# --------------------------------------------------
# FEATURE EXTRACTION
# --------------------------------------------------

def extract_features(encoder, images):

    # Extract features without computing gradients.
    # This reduces memory consumption and computational overhead.
    with torch.no_grad():

        features = encoder(images)

    return features


# --------------------------------------------------
# TRAINING AND VALIDATION
# --------------------------------------------------

def run_epoch(encoder, classifier, loader, criterion, optimizer=None):
    """Run one training or validation epoch."""

    # Determine whether the current epoch is a training or validation pass.
    is_training = optimizer is not None

    # Keep the frozen encoder in evaluation mode.
    encoder.eval()

    # Switch the classifier between training and evaluation modes.
    if is_training:
        classifier.train()
    else:
        classifier.eval()

    total_loss = 0.0
    all_predictions = []
    all_targets = []

    for images, labels in loader:

        # Move input images and labels to the selected device.
        images = images.to(DEVICE, non_blocking=True)
        labels = labels.to(DEVICE, non_blocking=True)

        # Reset classifier gradients before the training step.
        if is_training:
            optimizer.zero_grad(set_to_none=True)

        # Extract feature vectors using the frozen encoder.
        features = extract_features(encoder, images)

        # Enable gradient computation only during classifier training.
        with torch.set_grad_enabled(is_training):

            # Predict class scores using the linear classifier.
            outputs = classifier(features)

            # Calculate classification loss.
            loss = criterion(outputs, labels)

            if is_training:
                # Update only the classifier parameters.
                loss.backward()
                optimizer.step()

        # Accumulate loss weighted by the number of samples.
        total_loss += loss.item() * labels.size(0)

        # Convert class scores into predicted class indices.
        predictions = torch.argmax(outputs, dim=1)

        # Collect predictions and ground-truth labels for metric calculation.
        all_predictions.extend(predictions.detach().cpu().numpy())
        all_targets.extend(labels.cpu().numpy())

    # Calculate average loss and classification accuracy.
    average_loss = total_loss / len(loader.dataset)

    accuracy = accuracy_score(
        all_targets,
        all_predictions
    )

    return average_loss, accuracy


# --------------------------------------------------
# FINAL TEST EVALUATION
# --------------------------------------------------

def evaluate_test(encoder, classifier, test_loader, criterion):
    """Evaluate the frozen encoder and trained classifier on the test set."""

    # Set both models to evaluation mode.
    encoder.eval()
    classifier.eval()

    total_loss = 0.0

    all_predictions = []
    all_targets = []

    # Disable gradient computation during final evaluation.
    with torch.no_grad():

        for images, labels in test_loader:

            # Move test data to the selected device.
            images = images.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)

            # Extract features using the frozen encoder.
            features = encoder(images)

            # Generate class predictions using the trained classifier.
            outputs = classifier(features)

            # Calculate test loss.
            loss = criterion(outputs, labels)

            total_loss += loss.item() * labels.size(0)

            # Collect predicted and ground-truth class indices.
            predictions = torch.argmax(outputs, dim=1)

            all_predictions.extend(predictions.cpu().numpy())
            all_targets.extend(labels.cpu().numpy())

    # Calculate average test loss.
    average_loss = total_loss / len(test_loader.dataset)

    # Calculate final classification metrics.
    metrics = {
        "loss": average_loss,

        "accuracy": accuracy_score(
            all_targets,
            all_predictions
        ),

        # Calculate macro-averaged precision across all classes.
        "precision": precision_score(
            all_targets,
            all_predictions,
            average="macro",
            zero_division=0
        ),

        # Calculate macro-averaged recall across all classes.
        "recall": recall_score(
            all_targets,
            all_predictions,
            average="macro",
            zero_division=0
        ),

        # Calculate macro-averaged F1-score across all classes.
        "f1_score": f1_score(
            all_targets,
            all_predictions,
            average="macro",
            zero_division=0
        )
    }

    # Generate the confusion matrix for class-wise evaluation.
    cm = confusion_matrix(
        all_targets,
        all_predictions
    )

    return metrics, cm


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    # Initialize random seeds.
    set_seed(SEED)

    # Create output directories if they do not already exist.
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("=" * 65)
    print("CMP722 - SIMCLR LINEAR EVALUATION")
    print("=" * 65)

    print(f"Device: {DEVICE}")

    if DEVICE.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # 1. Load CIFAR-10 training, validation, and test datasets.
    train_loader, val_loader, test_loader = get_dataloaders(
        batch_size=BATCH_SIZE
    )

    print(f"Training samples:   {len(train_loader.dataset)}")
    print(f"Validation samples: {len(val_loader.dataset)}")
    print(f"Test samples:       {len(test_loader.dataset)}")

    # 2. Create the frozen encoder and trainable linear classifier.
    encoder, classifier = create_linear_evaluation_model()

    # Count the number of trainable classifier parameters.
    trainable_parameters = sum(
        p.numel()
        for p in classifier.parameters()
        if p.requires_grad
    )

    # Count the number of frozen encoder parameters.
    frozen_parameters = sum(
        p.numel()
        for p in encoder.parameters()
    )

    print(f"\nFrozen encoder parameters: {frozen_parameters:,}")
    print(f"Trainable classifier parameters: {trainable_parameters:,}")

    # 3. Define the classification loss and optimizer.
    criterion = nn.CrossEntropyLoss()

    # Optimize only the linear classifier parameters.
    optimizer = AdamW(
        classifier.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    # Reduce the learning rate when validation loss stops improving.
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=4
    )

    # 4. Initialize variables for training and early stopping.
    best_val_loss = float("inf")
    best_epoch = 0
    patience_counter = 0

    # Store epoch-level training and validation metrics.
    history = []

    # Define the path for the best classifier checkpoint.
    best_checkpoint_path = os.path.join(
        CHECKPOINT_DIR,
        "linear_eval_best.pth"
    )

    # Train the linear classifier while keeping the encoder frozen.
    for epoch in range(1, EPOCHS + 1):

        # Train the classifier using frozen encoder features.
        train_loss, train_acc = run_epoch(
            encoder,
            classifier,
            train_loader,
            criterion,
            optimizer
        )

        # Evaluate classifier performance on the validation dataset.
        val_loss, val_acc = run_epoch(
            encoder,
            classifier,
            val_loader,
            criterion
        )

        # Update the learning rate based on validation loss.
        scheduler.step(val_loss)

        current_lr = optimizer.param_groups[0]["lr"]

        # Store metrics and learning rate for this epoch.
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "val_loss": val_loss,
            "val_accuracy": val_acc,
            "learning_rate": current_lr
        })

        print(
            f"Epoch [{epoch:02d}/{EPOCHS}] "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc * 100:.2f}% | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc * 100:.2f}% | "
            f"LR: {current_lr:.6f}"
        )

        # Save the best classifier according to validation loss.
        if val_loss < best_val_loss - MIN_DELTA:

            best_val_loss = val_loss
            best_epoch = epoch
            patience_counter = 0

            torch.save(
                {
                    "epoch": epoch,
                    "classifier_state_dict": classifier.state_dict(),
                    "best_val_loss": best_val_loss,
                    "val_accuracy": val_acc
                },
                best_checkpoint_path
            )

            print("  -> Best checkpoint saved.")

        else:

            # Increase the early stopping counter if validation loss
            # does not improve by the required minimum amount.
            patience_counter += 1

            print(
                f"  -> Early stopping counter: "
                f"{patience_counter}/{PATIENCE}"
            )

        # Stop training when the early stopping patience is exhausted.
        if patience_counter >= PATIENCE:

            print("\nEarly stopping triggered.")
            break

    # 5. Save the complete training and validation history.
    history_path = os.path.join(
        RESULTS_DIR,
        "linear_eval_training.csv"
    )

    with open(history_path, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=history[0].keys()
        )

        writer.writeheader()
        writer.writerows(history)

    # 6. Load the classifier checkpoint with the best validation loss.
    checkpoint = torch.load(
        best_checkpoint_path,
        map_location=DEVICE,
        weights_only=True
    )

    classifier.load_state_dict(
        checkpoint["classifier_state_dict"]
    )

    # 7. Perform final evaluation on the independent test dataset.
    metrics, cm = evaluate_test(
        encoder,
        classifier,
        test_loader,
        criterion
    )

    # 8. Save final test metrics as a CSV file.
    metrics_path = os.path.join(
        RESULTS_DIR,
        "linear_eval_test_metrics.csv"
    )

    result = {
        "Experiment": "SimCLR_Linear_Evaluation",
        "Checkpoint Epoch": checkpoint["epoch"],
        "Test Loss": metrics["loss"],
        "Accuracy": metrics["accuracy"],
        "Precision": metrics["precision"],
        "Recall": metrics["recall"],
        "F1-score": metrics["f1_score"]
    }

    with open(metrics_path, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=result.keys()
        )

        writer.writeheader()
        writer.writerow(result)

    # 9. Save the final test confusion matrix.
    cm_path = os.path.join(
        RESULTS_DIR,
        "confusion_matrix_simclr_linear.csv"
    )

    np.savetxt(
        cm_path,
        cm,
        delimiter=",",
        fmt="%d"
    )

    # 10. Print final test results and output file locations.
    print("\n" + "=" * 65)
    print("SIMCLR LINEAR EVALUATION - FINAL TEST RESULTS")
    print("=" * 65)

    print(f"Best checkpoint epoch: {checkpoint['epoch']}")
    print(f"Best validation loss: {checkpoint['best_val_loss']:.4f}")

    print(f"Test Loss:  {metrics['loss']:.4f}")
    print(f"Accuracy:   {metrics['accuracy'] * 100:.2f}%")
    print(f"Precision:  {metrics['precision']:.4f}")
    print(f"Recall:     {metrics['recall']:.4f}")
    print(f"F1-score:   {metrics['f1_score']:.4f}")

    print("\nSaved files:")
    print(best_checkpoint_path)
    print(history_path)
    print(metrics_path)
    print(cm_path)

    print("\nLinear evaluation completed.")


if __name__ == "__main__":
    main()
