
import os
import pandas as pd
import matplotlib.pyplot as plt

# Define the directory where the generated plots will be saved.
output_dir = "results/plots"
os.makedirs(output_dir, exist_ok=True)

# Map each experiment to its corresponding training history CSV file.
experiments = {
    "Scratch 32x32": "results/scratch/scratch_32_training.csv",
    "Scratch 224x224": "results/scratch/scratch_224_training.csv",
    "SimCLR Fine-tuning 32x32": "results/simclr/simclr_finetuning.csv",
    "SimCLR Fine-tuning 224x224": "results/simclr_224_finetune/simclr_224_finetuning.csv",
    "ImageNet Fine-tuning 224x224": "results/imagenet/imagenet_224_finetuning.csv"
}

# Create separate 3x2 subplot grids for loss and accuracy comparisons.
fig_loss, axes_loss = plt.subplots(3, 2, figsize=(16, 17))
fig_acc, axes_acc = plt.subplots(3, 2, figsize=(16, 17))

# Load and visualize the training history of each experiment.
for idx, (name, path) in enumerate(experiments.items()):

    # Read the recorded training and validation metrics.
    df = pd.read_csv(path)

    # Select the corresponding subplot.
    ax_loss = axes_loss.flat[idx]
    ax_acc = axes_acc.flat[idx]

    # Plot training and validation loss across epochs.
    ax_loss.plot(df["epoch"], df["train_loss"], label="Training Loss")
    ax_loss.plot(df["epoch"], df["val_loss"], label="Validation Loss")

    ax_loss.set_title(name, fontweight="bold")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss")
    ax_loss.legend()
    ax_loss.grid(alpha=0.3)

    # Plot training and validation accuracy across epochs.
    ax_acc.plot(df["epoch"], df["train_accuracy"], label="Training Accuracy")
    ax_acc.plot(df["epoch"], df["val_accuracy"], label="Validation Accuracy")

    ax_acc.set_title(name, fontweight="bold")
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Accuracy (%)")
    ax_acc.legend()
    ax_acc.grid(alpha=0.3)

# Hide the unused sixth subplot.
axes_loss.flat[5].axis("off")
axes_acc.flat[5].axis("off")

# Add a shared title and adjust the layout of the loss figure.
fig_loss.suptitle(
    "Training and Validation Loss Comparison",
    fontsize=16,
    fontweight="bold"
)
fig_loss.tight_layout(rect=[0, 0, 1, 0.97])

# Save the loss comparison figure.
fig_loss.savefig(
    os.path.join(output_dir, "loss_curves_comparison.png"),
    dpi=300,
    bbox_inches="tight"
)

# Add a shared title and adjust the layout of the accuracy figure.
fig_acc.suptitle(
    "Training and Validation Accuracy Comparison",
    fontsize=16,
    fontweight="bold"
)
fig_acc.tight_layout(rect=[0, 0, 1, 0.97])

# Save the accuracy comparison figure.
fig_acc.savefig(
    os.path.join(output_dir, "accuracy_curves_comparison.png"),
    dpi=300,
    bbox_inches="tight"
)

# Close all figures to release memory.
plt.close("all")

# Print the paths of the generated figures.
print("SUCCESS: Training curves generated.")
print("Saved:")
print(os.path.join(output_dir, "loss_curves_comparison.png"))
print(os.path.join(output_dir, "accuracy_curves_comparison.png"))
