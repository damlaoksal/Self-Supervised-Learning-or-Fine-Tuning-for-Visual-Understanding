
import os
import csv
import argparse
import random

import numpy as np
import torch
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from src.dataset import get_simclr_dataloader
from src.models import SimCLRModel
from src.losses import NTXentLoss


def set_seed(seed=42):
    """Set random seeds for improved experiment reproducibility."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # Set seeds for all available CUDA devices.
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_checkpoint(path, model, optimizer, scheduler, epoch, loss):
    """Save the complete training state for later use or resumption."""

    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),

        # Save encoder weights separately for downstream tasks.
        "encoder_state_dict": model.encoder.state_dict(),

        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "loss": loss,
    }

    torch.save(checkpoint, path)


def train(args):

    # Initialize random seeds before creating the dataset and model.
    set_seed(args.seed)

    # Select GPU when available; otherwise, use CPU.
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("=" * 60)
    print("SimCLR Self-Supervised Pretraining")
    print("=" * 60)
    print("Device:", device)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    # Create directories for checkpoints and training results.
    os.makedirs("checkpoints/simclr", exist_ok=True)
    os.makedirs("results/simclr", exist_ok=True)

    # Load CIFAR-10 with two independently augmented views per image.
    print("\nLoading CIFAR-10 dataset...")

    train_loader = get_simclr_dataloader(
        batch_size=args.batch_size
    )

    print("Training samples:", len(train_loader.dataset))
    print("Batches per epoch:", len(train_loader))

    # Initialize the SimCLR encoder and projection head.
    print("\nInitializing SimCLR model...")

    model = SimCLRModel(
        projection_dim=args.projection_dim
    ).to(device)

    # Initialize the NT-Xent contrastive loss.
    criterion = NTXentLoss(
        temperature=args.temperature
    )

    # Configure Adam optimizer for all model parameters.
    optimizer = Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )

    # Apply cosine annealing to gradually reduce the learning rate.
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=args.epochs
    )

    # Enable automatic mixed precision only when requested and using CUDA.
    use_amp = args.amp and device.type == "cuda"

    # Initialize the gradient scaler for mixed precision training.
    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=use_amp
    )

    print("AMP enabled:", use_amp)
    print("Batch size:", args.batch_size)
    print("Epochs:", args.epochs)
    print("Learning rate:", args.lr)
    print("Temperature:", args.temperature)

    # Define the CSV file used to record epoch-level training metrics.
    csv_path = "results/simclr/simclr_training.csv"

    best_loss = float("inf")
    best_epoch = 0

    with open(csv_path, "w", newline="") as csv_file:

        writer = csv.writer(csv_file)

        # Write the CSV column names.
        writer.writerow([
            "epoch",
            "train_loss",
            "learning_rate"
        ])

        for epoch in range(args.epochs):

            # Set the model to training mode.
            model.train()

            running_loss = 0.0
            total_samples = 0

            # Display batch-level training progress.
            progress_bar = tqdm(
                train_loader,
                desc=f"Epoch [{epoch + 1}/{args.epochs}]"
            )

            for views, _ in progress_bar:

                # Retrieve the two independently augmented views.
                # CIFAR-10 labels are not used during self-supervised training.
                view1, view2 = views

                # Move both views to the selected device.
                non_blocking = True

                view1 = view1.to(
                    device,
                    non_blocking=non_blocking
                )

                view2 = view2.to(
                    device,
                    non_blocking=non_blocking
                )

                # Reset gradients before processing the current batch.
                optimizer.zero_grad(set_to_none=True)

                # Perform the forward passes using automatic mixed precision.
                with torch.autocast(
                    device_type=device.type,
                    dtype=torch.float16,
                    enabled=use_amp
                ):

                    # Extract projection vectors from both augmented views.
                    _, z1 = model(view1)
                    _, z2 = model(view2)

                # Compute contrastive loss in float32 for numerical stability.
                loss = criterion(
                    z1.float(),
                    z2.float()
                )

                # Backpropagate the scaled loss.
                scaler.scale(loss).backward()

                # Update model parameters and adjust the gradient scaler.
                scaler.step(optimizer)
                scaler.update()

                # Accumulate the batch loss weighted by its sample count.
                batch_size = view1.size(0)

                running_loss += loss.item() * batch_size
                total_samples += batch_size

                # Update the progress bar with the current batch loss.
                progress_bar.set_postfix(
                    loss=f"{loss.item():.4f}"
                )

            # Calculate the average training loss for the epoch.
            epoch_loss = running_loss / total_samples

            # Update the learning rate scheduler after the epoch.
            scheduler.step()

            current_lr = optimizer.param_groups[0]["lr"]

            print(
                f"\nEpoch [{epoch + 1}/{args.epochs}] "
                f"Loss: {epoch_loss:.4f} "
                f"LR: {current_lr:.7f}"
            )

            # Record epoch-level metrics in the CSV file.
            writer.writerow([
                epoch + 1,
                epoch_loss,
                current_lr
            ])

            # Flush buffered data to ensure the log is written.
            csv_file.flush()

            # Save the latest checkpoint after every epoch.
            save_checkpoint(
                "checkpoints/simclr/simclr_last.pth",
                model,
                optimizer,
                scheduler,
                epoch + 1,
                epoch_loss
            )

            # Keep the checkpoint with the lowest training loss.
            if epoch_loss < best_loss:

                best_loss = epoch_loss
                best_epoch = epoch + 1

                save_checkpoint(
                    "checkpoints/simclr/simclr_best.pth",
                    model,
                    optimizer,
                    scheduler,
                    epoch + 1,
                    epoch_loss
                )

            # Save additional checkpoints every 10 epochs.
            if (epoch + 1) % 10 == 0:

                save_checkpoint(
                    f"checkpoints/simclr/simclr_epoch_{epoch + 1}.pth",
                    model,
                    optimizer,
                    scheduler,
                    epoch + 1,
                    epoch_loss
                )

    # Load the checkpoint corresponding to the lowest training loss.
    best_checkpoint = torch.load(
        "checkpoints/simclr/simclr_best.pth",
        map_location="cpu",
        weights_only=False
    )

    # Extract and save the best encoder weights for downstream tasks.
    torch.save(
        best_checkpoint["encoder_state_dict"],
        "checkpoints/simclr/simclr_encoder.pth"
    )

    print("\n" + "=" * 60)
    print("SimCLR pretraining completed!")
    print("Best training loss:", best_loss)
    print("Best epoch:", best_epoch)
    print("Best checkpoint: checkpoints/simclr/simclr_best.pth")
    print("Last checkpoint: checkpoints/simclr/simclr_last.pth")
    print("Encoder: checkpoints/simclr/simclr_encoder.pth")
    print("Training log:", csv_path)
    print("=" * 60)


if __name__ == "__main__":

    # Define command-line arguments for configuring SimCLR pretraining.
    parser = argparse.ArgumentParser(
        description="SimCLR Self-Supervised Pretraining"
    )

    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-6)
    parser.add_argument("--temperature", type=float, default=0.5)
    parser.add_argument("--projection-dim", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)

    # Enable mixed precision training when this flag is provided.
    parser.add_argument(
        "--amp",
        action="store_true",
        help="Enable mixed precision training"
    )

    args = parser.parse_args()

    train(args)
