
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


def set_seed(seed=42):
    """Set random seeds for improved experiment reproducibility."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # Set random seeds for all available CUDA devices.
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_simclr_encoder(model, checkpoint_path, device):
    """Load pretrained SimCLR encoder weights into ResNet18."""

    # Load the encoder checkpoint onto the selected device.
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True
    )

    # Support different checkpoint formats.
    if "encoder_state_dict" in checkpoint:
        encoder_state = checkpoint["encoder_state_dict"]
    elif "state_dict" in checkpoint:
        encoder_state = checkpoint["state_dict"]
    elif "encoder" in checkpoint:
        encoder_state = checkpoint["encoder"]
    else:
        # Handle checkpoints containing only the encoder state dictionary.
        encoder_state = checkpoint

    # Remove possible DataParallel prefixes from parameter names.
    encoder_state = {
        key.replace("module.", "", 1) if key.startswith("module.") else key: value
        for key, value in encoder_state.items()
    }

    # Load pretrained encoder parameters into the classification model.
    # The classification layer is initialized separately.
    incompatible = model.load_state_dict(
        encoder_state,
        strict=False
    )

    # Only the classification layer parameters are allowed to be missing.
    allowed_missing = {"fc.weight", "fc.bias"}
    unexpected_missing = set(incompatible.missing_keys) - allowed_missing

    # Raise an error if the checkpoint does not match the expected architecture.
    if unexpected_missing or incompatible.unexpected_keys:
        raise RuntimeError(
            f"Checkpoint mismatch. "
            f"Missing: {incompatible.missing_keys}, "
            f"Unexpected: {incompatible.unexpected_keys}"
        )

    print(f"Loaded SimCLR encoder from: {checkpoint_path}")
    print("Classification layer will be trained from scratch.")


def train_one_epoch(model, loader, criterion, optimizer,
                    device, scaler, use_amp):
    """Train the model for one epoch."""

    # Enable training mode.
    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    # Display batch-level training progress.
    progress = tqdm(loader, desc="Training", leave=False)

    for images, labels in progress:

        # Move images and labels to the selected device.
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        # Reset gradients before processing the current batch.
        optimizer.zero_grad(set_to_none=True)

        # Perform forward pass using automatic mixed precision when enabled.
        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=use_amp
        ):
            outputs = model(images)
            loss = criterion(outputs, labels)

        # Backpropagate the scaled loss and update model parameters.
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        # Accumulate the batch loss weighted by the number of samples.
        running_loss += loss.item() * images.size(0)

        # Calculate predictions and update training accuracy statistics.
        predictions = outputs.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

        # Update progress information.
        progress.set_postfix(
            loss=f"{loss.item():.4f}",
            acc=f"{100.0 * correct / total:.2f}%"
        )

    # Calculate average loss and accuracy for the epoch.
    epoch_loss = running_loss / total
    epoch_acc = 100.0 * correct / total

    return epoch_loss, epoch_acc


@torch.no_grad()
def validate(model, loader, criterion, device):
    """Evaluate the model on the validation dataset."""

    # Disable training-specific layers such as dropout.
    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    # Iterate over validation batches without computing gradients.
    for images, labels in tqdm(loader, desc="Validation", leave=False):

        # Move validation data to the selected device.
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        # Perform forward pass and calculate classification loss.
        outputs = model(images)
        loss = criterion(outputs, labels)

        # Accumulate validation loss.
        running_loss += loss.item() * images.size(0)

        # Calculate validation accuracy.
        predictions = outputs.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    # Calculate average validation loss and accuracy.
    epoch_loss = running_loss / total
    epoch_acc = 100.0 * correct / total

    return epoch_loss, epoch_acc


def main(args):

    # Initialize random seeds for reproducibility.
    set_seed(args.seed)

    # Select GPU when available; otherwise, use CPU.
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("=" * 60)
    print("SimCLR Fine-tuning")
    print("=" * 60)
    print(f"Device: {device}")

    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # Create directories for model checkpoints and training results.
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    os.makedirs(args.results_dir, exist_ok=True)

    # 1. Load CIFAR-10 training and validation data.
    train_loader, val_loader, _ = get_dataloaders(
        batch_size=args.batch_size
    )

    print(f"Training samples: {len(train_loader.dataset)}")
    print(f"Validation samples: {len(val_loader.dataset)}")

    # 2. Initialize a ResNet18 classification model.
    # The classification layer is configured for 10 CIFAR-10 classes.
    model = create_resnet18(
        pretrained=False,
        num_classes=10
    )

    # 3. Load pretrained encoder weights from SimCLR pretraining.
    # The classification layer remains randomly initialized.
    load_simclr_encoder(
        model,
        args.pretrained_checkpoint,
        device
    )

    model = model.to(device)

    # 4. Define cross-entropy loss with label smoothing.
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    # 5. Separate encoder and classification head parameters.
    # This allows different learning rates for the two components.
    encoder_params = [
        p for name, p in model.named_parameters()
        if not name.startswith("fc.")
    ]

    # Configure AdamW with differential learning rates.
    optimizer = torch.optim.AdamW(
        [
            {
                "params": encoder_params,
                "lr": args.encoder_lr
            },
            {
                "params": model.fc.parameters(),
                "lr": args.head_lr
            }
        ],
        weight_decay=args.weight_decay
    )

    # 6. Reduce learning rates when validation loss stops improving.
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=4
    )

    # Enable automatic mixed precision only when requested and using CUDA.
    use_amp = args.amp and device.type == "cuda"

    # Initialize gradient scaling for mixed precision training.
    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=use_amp
    )

    # Initialize variables for validation-based checkpoint selection.
    best_val_loss = float("inf")
    best_val_acc = 0.0
    epochs_without_improvement = 0

    # Define the CSV path for recording training and validation metrics.
    csv_path = os.path.join(
        args.results_dir,
        "simclr_finetuning.csv"
    )

    # 7. Main training loop.
    with open(csv_path, "w", newline="") as csv_file:

        writer = csv.writer(csv_file)

        # Write column names to the training log.
        writer.writerow([
            "epoch",
            "train_loss",
            "train_accuracy",
            "val_loss",
            "val_accuracy",
            "encoder_lr",
            "head_lr"
        ])

        for epoch in range(1, args.epochs + 1):

            print(f"\nEpoch [{epoch}/{args.epochs}]")

            # Train the model for one epoch.
            train_loss, train_acc = train_one_epoch(
                model,
                train_loader,
                criterion,
                optimizer,
                device,
                scaler,
                use_amp
            )

            # Evaluate the model on the validation dataset.
            val_loss, val_acc = validate(
                model,
                val_loader,
                criterion,
                device
            )

            # Update the scheduler based on validation loss.
            scheduler.step(val_loss)

            # Retrieve the current learning rates of both parameter groups.
            encoder_lr = optimizer.param_groups[0]["lr"]
            head_lr = optimizer.param_groups[1]["lr"]

            # Record epoch-level metrics and learning rates.
            writer.writerow([
                epoch,
                train_loss,
                train_acc,
                val_loss,
                val_acc,
                encoder_lr,
                head_lr
            ])

            # Flush buffered data to ensure the log is written.
            csv_file.flush()

            print(
                f"Train Loss: {train_loss:.4f} | "
                f"Train Acc: {train_acc:.2f}%"
            )

            print(
                f"Val Loss: {val_loss:.4f} | "
                f"Val Acc: {val_acc:.2f}%"
            )

            print(
                f"Encoder LR: {encoder_lr:.7f} | "
                f"Head LR: {head_lr:.7f}"
            )

            # Store the current model and validation metrics.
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
                    "simclr_finetune_last.pth"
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
                        "simclr_finetune_best.pth"
                    )
                )

                print("Best checkpoint updated.")

            else:
                # Increment the early stopping counter if improvement is insufficient.
                epochs_without_improvement += 1

            print(
                f"Early stopping counter: "
                f"{epochs_without_improvement}/{args.patience}"
            )

            # Stop training when validation loss does not improve sufficiently.
            if epochs_without_improvement >= args.patience:
                print("Early stopping triggered.")
                break

    print("\n" + "=" * 60)
    print("SimCLR fine-tuning completed.")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Validation accuracy at best loss: {best_val_acc:.2f}%")
    print(f"Training log: {csv_path}")
    print("=" * 60)


if __name__ == "__main__":

    # Define command-line arguments for configuring fine-tuning.
    parser = argparse.ArgumentParser(
        description="Fine-tune SimCLR pretrained ResNet18 on CIFAR-10"
    )

    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=128)

    # Use separate learning rates for the encoder and classification head.
    parser.add_argument("--encoder-lr", type=float, default=0.0001)
    parser.add_argument("--head-lr", type=float, default=0.001)

    parser.add_argument("--weight-decay", type=float, default=0.001)

    # Configure early stopping based on validation loss.
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--min-delta", type=float, default=0.0001)

    parser.add_argument("--seed", type=int, default=42)

    # Path to the encoder weights obtained from SimCLR pretraining.
    parser.add_argument(
        "--pretrained-checkpoint",
        type=str,
        default="checkpoints/simclr/simclr_encoder.pth"
    )

    # Directory for saving fine-tuning checkpoints.
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default="checkpoints/simclr"
    )

    # Directory for saving training and validation results.
    parser.add_argument(
        "--results-dir",
        type=str,
        default="results/simclr"
    )

    # Enable mixed precision training when this flag is provided.
    parser.add_argument("--amp", action="store_true")

    args = parser.parse_args()

    main(args)
