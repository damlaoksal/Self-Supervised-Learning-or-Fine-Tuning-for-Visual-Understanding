
import os
import csv

import torch
import torch.nn as nn
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from src.dataset import (
    get_dataloaders,
    get_imagenet_dataloaders
)

from src.models import create_resnet18


# Select GPU if available; otherwise, use CPU.
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Batch size used during test evaluation.
BATCH_SIZE = 128


# Define the experiments, their checkpoints, and required preprocessing.
EXPERIMENTS = {
    "Scratch": {
        "checkpoint": "checkpoints/scratch/scratch_32_best.pth",
        "preprocessing": "cifar"
    },
    "Scratch_224": {
        "checkpoint": "checkpoints/scratch/scratch_224_best.pth",
        "preprocessing": "imagenet"
    },
    "SimCLR": {
        "checkpoint": "checkpoints/simclr/simclr_finetune_best.pth",
        "preprocessing": "cifar"
    },
    "ImageNet_224": {
        "checkpoint": "checkpoints/imagenet/imagenet_224_best.pth",
        "preprocessing": "imagenet"
    },
    "SimCLR_224": {
        "checkpoint": "checkpoints/simclr_224_finetune/simclr_224_finetune_best.pth",
        "preprocessing": "imagenet"
    }
}


def evaluate_model(model, test_loader, criterion):

    # Set the model to evaluation mode.
    model.eval()

    total_loss = 0.0
    all_predictions = []
    all_targets = []

    # Disable gradient computation during test evaluation.
    with torch.no_grad():

        for images, labels in test_loader:

            # Transfer images and labels to the selected device.
            images = images.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)

            # Forward pass.
            outputs = model(images)
            loss = criterion(outputs, labels)

            # Accumulate loss weighted by batch size.
            total_loss += loss.item() * labels.size(0)

            # Obtain predicted class indices.
            predictions = torch.argmax(outputs, dim=1)

            # Store predictions and ground-truth labels on the CPU.
            all_predictions.extend(predictions.cpu().numpy())
            all_targets.extend(labels.cpu().numpy())

    # Calculate average test loss.
    average_loss = total_loss / len(test_loader.dataset)

    # Calculate overall classification accuracy.
    accuracy = accuracy_score(
        all_targets,
        all_predictions
    )

    # Calculate macro-averaged precision.
    precision = precision_score(
        all_targets,
        all_predictions,
        average="macro",
        zero_division=0
    )

    # Calculate macro-averaged recall.
    recall = recall_score(
        all_targets,
        all_predictions,
        average="macro",
        zero_division=0
    )

    # Calculate macro-averaged F1-score.
    f1 = f1_score(
        all_targets,
        all_predictions,
        average="macro",
        zero_division=0
    )

    # Generate the confusion matrix.
    cm = confusion_matrix(
        all_targets,
        all_predictions
    )

    # Return evaluation metrics and confusion matrix.
    return {
        "loss": average_loss,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1
    }, cm


def main():

    # Save final comparison results separately to preserve previous results.
    output_dir = "results/final_comparison"
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 60)
    print("CMP722 - FINAL TEST EVALUATION")
    print("=" * 60)

    print(f"Device: {DEVICE}")

    if DEVICE.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # 1. Load CIFAR-10 test data with standard 32x32 preprocessing.
    _, _, cifar_test_loader = get_dataloaders(
        batch_size=BATCH_SIZE
    )

    # 2. Load CIFAR-10 test data with 224x224 ImageNet preprocessing.
    _, _, imagenet_test_loader = get_imagenet_dataloaders(
        batch_size=BATCH_SIZE
    )

    print(f"Test samples: {len(cifar_test_loader.dataset)}")

    # Define the loss function used for test evaluation.
    criterion = nn.CrossEntropyLoss()

    results = []

    # 3. Evaluate each experiment independently.
    for experiment_name, config in EXPERIMENTS.items():

        print("\n" + "-" * 60)
        print(f"Evaluating: {experiment_name}")
        print("-" * 60)

        checkpoint_path = config["checkpoint"]

        # Verify that the required checkpoint exists.
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(
                f"Checkpoint not found: {checkpoint_path}"
            )

        # Select the preprocessing pipeline used during training.
        if config["preprocessing"] == "imagenet":

            test_loader = imagenet_test_loader

            print(
                "Preprocessing: 224x224 + ImageNet normalization"
            )

        else:

            test_loader = cifar_test_loader

            print(
                "Preprocessing: 32x32 + CIFAR-10 normalization"
            )

        # Create a ResNet18 classifier with 10 output classes.
        model = create_resnet18(
            pretrained=False,
            num_classes=10
        )

        # Load the best checkpoint selected using validation loss.
        checkpoint = torch.load(
            checkpoint_path,
            map_location=DEVICE,
            weights_only=False
        )

        # Restore the trained model parameters.
        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        model = model.to(DEVICE)

        # Evaluate the model on the test set.
        metrics, cm = evaluate_model(
            model,
            test_loader,
            criterion
        )

        # Collect experiment metadata and evaluation metrics.
        result = {
            "Experiment": experiment_name,
            "Checkpoint Epoch": checkpoint["epoch"],
            "Test Loss": metrics["loss"],
            "Accuracy": metrics["accuracy"],
            "Precision": metrics["precision"],
            "Recall": metrics["recall"],
            "F1-score": metrics["f1_score"]
        }

        results.append(result)

        # Display evaluation results.
        print(f"Checkpoint epoch: {checkpoint['epoch']}")
        print(f"Test Loss:  {metrics['loss']:.4f}")
        print(f"Accuracy:   {metrics['accuracy'] * 100:.2f}%")
        print(f"Precision:  {metrics['precision']:.4f}")
        print(f"Recall:     {metrics['recall']:.4f}")
        print(f"F1-score:   {metrics['f1_score']:.4f}")

        # Save the confusion matrix for the current experiment.
        cm_path = os.path.join(
            output_dir,
            f"confusion_matrix_{experiment_name.lower()}.csv"
        )

        np.savetxt(
            cm_path,
            cm,
            delimiter=",",
            fmt="%d"
        )

        print(f"Confusion matrix saved: {cm_path}")

        # Release model memory before evaluating the next experiment.
        del model

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 4. Save metrics from all experiments into a single CSV file.
    output_path = os.path.join(
        output_dir,
        "final_test_metrics.csv"
    )

    with open(output_path, "w", newline="") as csvfile:

        writer = csv.DictWriter(
            csvfile,
            fieldnames=results[0].keys()
        )

        writer.writeheader()
        writer.writerows(results)

    # 5. Print the final comparison of all experiments.
    print("\n" + "=" * 75)
    print("FINAL TEST RESULTS")
    print("=" * 75)

    for result in results:

        print(
            f"{result['Experiment']:15s} | "
            f"Accuracy: {result['Accuracy'] * 100:.2f}% | "
            f"Precision: {result['Precision']:.4f} | "
            f"Recall: {result['Recall']:.4f} | "
            f"F1: {result['F1-score']:.4f}"
        )

    print("\nResults saved to:", output_path)
    print("Evaluation completed.")


if __name__ == "__main__":
    # Start the final evaluation process.
    main()
