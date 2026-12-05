
import os
import csv
import random
import argparse

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from src.models import create_resnet18
from src.dataset import get_dataloaders


def set_seed(seed):
    # Set random seeds to improve reproducibility.
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, criterion, device, optimizer=None):
    # Determine whether the current epoch is for training or validation.
    training = optimizer is not None

    # Enable training mode or evaluation mode accordingly.
    model.train() if training else model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    # Disable gradient computation during validation.
    context = torch.enable_grad() if training else torch.no_grad()

    with context:
        for images, labels in tqdm(loader, leave=False):
            # Transfer input images and labels to the selected device.
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            if training:
                # Clear gradients from the previous iteration.
                optimizer.zero_grad(set_to_none=True)

            # Forward pass.
            outputs = model(images)
            loss = criterion(outputs, labels)

            if training:
                # Backpropagation and parameter update.
                loss.backward()
                optimizer.step()

            # Accumulate loss and classification accuracy.
            total_loss += loss.item() * images.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += labels.size(0)

    # Return average loss and accuracy for the entire dataset.
    return total_loss / total, 100.0 * correct / total


def main(args):
    # Initialize random seeds.
    set_seed(args.seed)

    # Select GPU if available; otherwise, use CPU.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # Create directories for model checkpoints and training results.
    os.makedirs("checkpoints/scratch", exist_ok=True)
    os.makedirs("results/scratch", exist_ok=True)

    # Load CIFAR-10 training and validation data.
    train_loader, val_loader, _ = get_dataloaders(args.batch_size)

    # Initialize ResNet18 from scratch without pretrained weights.
    model = create_resnet18(pretrained=False).to(device)

    # Use cross-entropy loss with label smoothing.
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    # Configure the AdamW optimizer.
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )

    # Reduce the learning rate when validation loss stops improving.
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=4,
        min_lr=1e-6
    )

    # Track the best validation performance and early stopping counter.
    best_val_loss = float("inf")
    best_val_acc = 0.0
    epochs_without_improvement = 0

    # Define the CSV file used to store training metrics.
    csv_path = "results/scratch/scratch_32_training.csv"

    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)

        # Write the CSV header.
        writer.writerow([
            "epoch", "train_loss", "train_accuracy",
            "val_loss", "val_accuracy", "learning_rate"
        ])

        for epoch in range(1, args.epochs + 1):
            print(f"\nEpoch {epoch}/{args.epochs}")

            # Perform one training epoch.
            train_loss, train_acc = run_epoch(
                model, train_loader, criterion, device, optimizer
            )

            # Evaluate the model on the validation set.
            val_loss, val_acc = run_epoch(
                model, val_loader, criterion, device
            )

            # Update the learning rate based on validation loss.
            scheduler.step(val_loss)
            current_lr = optimizer.param_groups[0]["lr"]

            # Save epoch metrics to the CSV file.
            writer.writerow([
                epoch, train_loss, train_acc,
                val_loss, val_acc, current_lr
            ])
            f.flush()

            # Display training and validation metrics.
            print(
                f"Train Loss: {train_loss:.4f} | "
                f"Train Acc: {train_acc:.2f}%"
            )
            print(
                f"Val Loss: {val_loss:.4f} | "
                f"Val Acc: {val_acc:.2f}%"
            )
            print(f"Learning Rate: {current_lr:.7f}")

            # Save the model whenever validation loss improves.
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_val_acc = val_acc
                epochs_without_improvement = 0

                torch.save({
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_loss": val_loss,
                    "val_accuracy": val_acc
                }, "checkpoints/scratch/scratch_32_best.pth")

                print("Best checkpoint saved.")

            else:
                # Increment the counter if validation loss does not improve.
                epochs_without_improvement += 1

            # Stop training if validation loss does not improve
            # for the specified number of consecutive epochs.
            if epochs_without_improvement >= args.patience:
                print("Early stopping triggered.")
                break

    # Display final training information.
    print("\nScratch training completed.")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Best validation accuracy: {best_val_acc:.2f}%")
    print(f"Results saved to: {csv_path}")


if __name__ == "__main__":
    # Define command-line arguments and their default values.
    parser = argparse.ArgumentParser()

    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=0.001)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)

    # Start training using the parsed arguments.
    main(parser.parse_args())
