
import os
import csv
import random
import argparse

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from src.models import create_resnet18
from src.dataset import get_imagenet_dataloaders


def set_seed(seed=42):
    # Set random seeds to improve reproducibility.
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_one_epoch(model, loader, criterion, optimizer,
                    device, scaler, use_amp):

    # Enable training mode.
    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    # Display training progress.
    progress = tqdm(loader, desc="Training", leave=False)

    for images, labels in progress:
        # Transfer images and labels to the selected device.
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        # Clear gradients from the previous iteration.
        optimizer.zero_grad(set_to_none=True)

        # Perform the forward pass using mixed precision when enabled.
        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=use_amp
        ):
            outputs = model(images)
            loss = criterion(outputs, labels)

        # Scale the loss before backpropagation to improve numerical stability.
        scaler.scale(loss).backward()

        # Update model parameters and adjust the gradient scaling factor.
        scaler.step(optimizer)
        scaler.update()

        # Accumulate loss and classification accuracy.
        running_loss += loss.item() * images.size(0)

        predictions = outputs.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

        # Update the progress bar with current batch metrics.
        progress.set_postfix(
            loss=f"{loss.item():.4f}",
            acc=f"{100.0 * correct / total:.2f}%"
        )

    # Return average training loss and accuracy.
    return running_loss / total, 100.0 * correct / total


@torch.no_grad()
def validate(model, loader, criterion, device):

    # Enable evaluation mode and disable gradient computation.
    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in tqdm(loader, desc="Validation", leave=False):
        # Transfer images and labels to the selected device.
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        # Forward pass without gradient computation.
        outputs = model(images)
        loss = criterion(outputs, labels)

        # Accumulate validation loss and accuracy.
        running_loss += loss.item() * images.size(0)

        predictions = outputs.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    # Return average validation loss and accuracy.
    return running_loss / total, 100.0 * correct / total


def main(args):

    # Initialize random seeds.
    set_seed(args.seed)

    # Select GPU if available; otherwise, use CPU.
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # Create directories for checkpoints and training results.
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    os.makedirs(args.results_dir, exist_ok=True)

    # Display experiment configuration.
    print("=" * 60)
    print("Scratch ResNet18 Training")
    print("224x224 Input + ImageNet Normalization")
    print("=" * 60)
    print(f"Device: {device}")

    # 1. Load CIFAR-10 data with ImageNet-style preprocessing.
    train_loader, val_loader, _ = get_imagenet_dataloaders(
        batch_size=args.batch_size
    )

    print(f"Training samples: {len(train_loader.dataset)}")
    print(f"Validation samples: {len(val_loader.dataset)}")

    # 2. Initialize ResNet18 with random weights.
    model = create_resnet18(
        pretrained=False,
        num_classes=10
    )

    model = model.to(device)

    print("Model initialized with random weights.")

    # 3. Define cross-entropy loss with label smoothing.
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    # 4. Configure AdamW optimizer with a shared learning rate.
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )

    # 5. Reduce the learning rate when validation loss stops improving.
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=4
    )

    # Enable automatic mixed precision only when requested and using CUDA.
    use_amp = args.amp and device.type == "cuda"

    # Initialize gradient scaler for mixed precision training.
    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=use_amp
    )

    # Track the best validation performance and early stopping counter.
    best_val_loss = float("inf")
    best_val_acc = 0.0
    epochs_without_improvement = 0

    # Define the CSV file for storing training metrics.
    csv_path = os.path.join(
        args.results_dir,
        "scratch_224_training.csv"
    )

    with open(csv_path, "w", newline="") as csv_file:

        writer = csv.writer(csv_file)

        # Write the CSV header.
        writer.writerow([
            "epoch",
            "train_loss",
            "train_accuracy",
            "val_loss",
            "val_accuracy",
            "learning_rate"
        ])

        for epoch in range(1, args.epochs + 1):

            print(f"\nEpoch [{epoch}/{args.epochs}]")

            # Perform one training epoch.
            train_loss, train_acc = train_one_epoch(
                model, train_loader, criterion,
                optimizer, device, scaler, use_amp
            )

            # Evaluate the model on the validation set.
            val_loss, val_acc = validate(
                model, val_loader, criterion, device
            )

            # Update the learning rate based on validation loss.
            scheduler.step(val_loss)

            current_lr = optimizer.param_groups[0]["lr"]

            # Record training and validation metrics.
            writer.writerow([
                epoch, train_loss, train_acc,
                val_loss, val_acc, current_lr
            ])

            csv_file.flush()

            # Display epoch metrics.
            print(
                f"Train Loss: {train_loss:.4f} | "
                f"Train Acc: {train_acc:.2f}%"
            )
            print(
                f"Val Loss: {val_loss:.4f} | "
                f"Val Acc: {val_acc:.2f}%"
            )
            print(f"Learning Rate: {current_lr:.7f}")

            # Prepare checkpoint containing model and optimizer states.
            checkpoint = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": val_loss,
                "val_accuracy": val_acc
            }

            # Save the latest checkpoint after every epoch.
            torch.save(
                checkpoint,
                os.path.join(
                    args.checkpoint_dir,
                    "scratch_224_last.pth"
                )
            )

            # Save the best checkpoint based on validation loss.
            if val_loss < best_val_loss - args.min_delta:

                best_val_loss = val_loss
                best_val_acc = val_acc
                epochs_without_improvement = 0

                torch.save(
                    checkpoint,
                    os.path.join(
                        args.checkpoint_dir,
                        "scratch_224_best.pth"
                    )
                )

                print("Best checkpoint updated.")

            else:
                # Increment the counter when sufficient improvement is absent.
                epochs_without_improvement += 1

            # Display the early stopping counter.
            print(
                f"Early stopping counter: "
                f"{epochs_without_improvement}/{args.patience}"
            )

            # Stop training if validation loss does not improve sufficiently.
            if epochs_without_improvement >= args.patience:
                print("Early stopping triggered.")
                break

    # Display final experiment results.
    print("\n" + "=" * 60)
    print("Scratch 224 training completed.")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Validation accuracy at best loss: {best_val_acc:.2f}%")
    print(f"Training log: {csv_path}")
    print("=" * 60)


if __name__ == "__main__":

    # Define command-line arguments and default hyperparameters.
    parser = argparse.ArgumentParser(
        description="Train Scratch ResNet18 on CIFAR-10 at 224x224"
    )

    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=0.001)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--min-delta", type=float, default=0.0001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--amp", action="store_true")

    # Configure output directories.
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default="checkpoints/scratch"
    )

    parser.add_argument(
        "--results-dir",
        type=str,
        default="results/scratch"
    )

    # Parse arguments and start training.
    args = parser.parse_args()
    main(args)
