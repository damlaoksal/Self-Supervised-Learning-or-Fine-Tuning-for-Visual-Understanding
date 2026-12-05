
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
    """Set random seeds for improved experiment reproducibility."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_simclr_encoder(model, checkpoint_path, device):
    """Load pretrained 224x224 SimCLR encoder weights."""

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True
    )

    if "encoder_state_dict" in checkpoint:
        encoder_state = checkpoint["encoder_state_dict"]
    elif "state_dict" in checkpoint:
        encoder_state = checkpoint["state_dict"]
    elif "encoder" in checkpoint:
        encoder_state = checkpoint["encoder"]
    else:
        encoder_state = checkpoint

    encoder_state = {
        key.replace("module.", "", 1)
        if key.startswith("module.") else key: value
        for key, value in encoder_state.items()
    }

    incompatible = model.load_state_dict(
        encoder_state,
        strict=False
    )

    allowed_missing = {"fc.weight", "fc.bias"}
    unexpected_missing = set(incompatible.missing_keys) - allowed_missing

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

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    progress = tqdm(loader, desc="Training", leave=False)

    for images, labels in progress:

        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=use_amp
        ):
            outputs = model(images)
            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item() * images.size(0)

        predictions = outputs.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

        progress.set_postfix(
            loss=f"{loss.item():.4f}",
            acc=f"{100.0 * correct / total:.2f}%"
        )

    epoch_loss = running_loss / total
    epoch_acc = 100.0 * correct / total

    return epoch_loss, epoch_acc


@torch.no_grad()
def validate(model, loader, criterion, device):

    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in tqdm(
        loader,
        desc="Validation",
        leave=False
    ):

        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        outputs = model(images)
        loss = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)

        predictions = outputs.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    epoch_loss = running_loss / total
    epoch_acc = 100.0 * correct / total

    return epoch_loss, epoch_acc


def main(args):

    set_seed(args.seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("=" * 60)
    print("SimCLR 224x224 Fine-Tuning")
    print("=" * 60)
    print("Device:", device)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    os.makedirs(args.results_dir, exist_ok=True)

    # 1. Load CIFAR-10 using 224x224 ImageNet preprocessing.
    train_loader, val_loader, _ = get_imagenet_dataloaders(
        batch_size=args.batch_size
    )

    print("Training samples:", len(train_loader.dataset))
    print("Validation samples:", len(val_loader.dataset))

    # 2. Initialize ResNet18 classification model.
    model = create_resnet18(
        pretrained=False,
        num_classes=10
    )

    # 3. Load the encoder pretrained with 224x224 SimCLR.
    load_simclr_encoder(
        model,
        args.pretrained_checkpoint,
        device
    )

    model = model.to(device)

    # 4. Define classification loss.
    criterion = nn.CrossEntropyLoss(
        label_smoothing=0.1
    )

    # 5. Configure separate learning rates for encoder and head.
    encoder_params = [
        p for name, p in model.named_parameters()
        if not name.startswith("fc.")
    ]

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

    # 6. Adjust learning rates based on validation loss.
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=4
    )

    use_amp = args.amp and device.type == "cuda"

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=use_amp
    )

    print("AMP enabled:", use_amp)
    print("Batch size:", args.batch_size)
    print("Epochs:", args.epochs)
    print("Encoder LR:", args.encoder_lr)
    print("Head LR:", args.head_lr)

    best_val_loss = float("inf")
    best_val_acc = 0.0
    epochs_without_improvement = 0

    csv_path = os.path.join(
        args.results_dir,
        "simclr_224_finetuning.csv"
    )

    with open(csv_path, "w", newline="") as csv_file:

        writer = csv.writer(csv_file)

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

            train_loss, train_acc = train_one_epoch(
                model,
                train_loader,
                criterion,
                optimizer,
                device,
                scaler,
                use_amp
            )

            val_loss, val_acc = validate(
                model,
                val_loader,
                criterion,
                device
            )

            scheduler.step(val_loss)

            encoder_lr = optimizer.param_groups[0]["lr"]
            head_lr = optimizer.param_groups[1]["lr"]

            writer.writerow([
                epoch,
                train_loss,
                train_acc,
                val_loss,
                val_acc,
                encoder_lr,
                head_lr
            ])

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

            checkpoint = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": val_loss,
                "val_accuracy": val_acc
            }

            torch.save(
                checkpoint,
                os.path.join(
                    args.checkpoint_dir,
                    "simclr_224_finetune_last.pth"
                )
            )

            if val_loss < best_val_loss - args.min_delta:

                best_val_loss = val_loss
                best_val_acc = val_acc
                epochs_without_improvement = 0

                torch.save(
                    checkpoint,
                    os.path.join(
                        args.checkpoint_dir,
                        "simclr_224_finetune_best.pth"
                    )
                )

                print("Best checkpoint updated.")

            else:
                epochs_without_improvement += 1

            print(
                f"Early stopping counter: "
                f"{epochs_without_improvement}/{args.patience}"
            )

            if epochs_without_improvement >= args.patience:
                print("Early stopping triggered.")
                break

    print("\n" + "=" * 60)
    print("SimCLR 224x224 fine-tuning completed.")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Validation accuracy at best loss: {best_val_acc:.2f}%")
    print(f"Training log: {csv_path}")
    print("=" * 60)


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Fine-tune 224x224 SimCLR pretrained ResNet18"
    )

    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=128)

    parser.add_argument("--encoder-lr", type=float, default=0.0001)
    parser.add_argument("--head-lr", type=float, default=0.001)

    parser.add_argument("--weight-decay", type=float, default=0.001)

    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--min-delta", type=float, default=0.0001)

    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument(
        "--pretrained-checkpoint",
        type=str,
        default="checkpoints/simclr_224/simclr_224_encoder.pth"
    )

    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default="checkpoints/simclr_224_finetune"
    )

    parser.add_argument(
        "--results-dir",
        type=str,
        default="results/simclr_224_finetune"
    )

    parser.add_argument("--amp", action="store_true")

    args = parser.parse_args()

    main(args)
