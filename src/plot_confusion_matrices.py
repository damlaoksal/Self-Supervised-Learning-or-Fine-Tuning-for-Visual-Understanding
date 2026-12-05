
import os
import numpy as np
import matplotlib.pyplot as plt

# Define input and output directories.
base_dir = "results/final_comparison"
output_dir = "results/plots"

# Create the output directory if it does not exist.
os.makedirs(output_dir, exist_ok=True)

# CIFAR-10 class names in the same order as the dataset labels.
classes = [
    "Airplane", "Automobile", "Bird", "Cat", "Deer",
    "Dog", "Frog", "Horse", "Ship", "Truck"
]

# Define all five experiments and their confusion matrix files.
experiments = [
    ("Scratch 32x32", "confusion_matrix_scratch.csv"),
    ("Scratch 224x224", "confusion_matrix_scratch_224.csv"),
    ("SimCLR Fine-tuning 32x32", "confusion_matrix_simclr.csv"),
    ("SimCLR Fine-tuning 224x224", "confusion_matrix_simclr_224.csv"),
    ("ImageNet Fine-tuning 224x224", "confusion_matrix_imagenet_224.csv")
]

# Create a 3x2 grid to display all five confusion matrices.
fig, axes = plt.subplots(3, 2, figsize=(20, 22))

# Process and visualize each experiment.
for ax, (title, filename) in zip(axes.flat, experiments):

    # Load the confusion matrix from the CSV file.
    matrix = np.loadtxt(
        os.path.join(base_dir, filename),
        delimiter=","
    )

    # Normalize each row to obtain per-class percentages.
    normalized = (
        matrix / matrix.sum(axis=1, keepdims=True) * 100
    )

    # Display the normalized matrix as a heatmap.
    im = ax.imshow(
        normalized,
        cmap="Blues",
        vmin=0,
        vmax=100
    )

    # Set the experiment title and axis labels.
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")

    # Configure tick positions and CIFAR-10 class labels.
    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    ax.set_xticklabels(classes, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(classes, fontsize=8)

    # Annotate each cell with its normalized percentage.
    for i in range(10):
        for j in range(10):
            value = normalized[i, j]

            ax.text(
                j,
                i,
                f"{value:.1f}",
                ha="center",
                va="center",
                fontsize=7,
                color="white" if value > 50 else "black"
            )

# Hide the unused sixth subplot.
axes.flat[5].axis("off")

# Add one shared color bar for all confusion matrices.
fig.colorbar(
    im,
    ax=axes.ravel().tolist(),
    fraction=0.025,
    pad=0.02,
    label="Percentage (%)"
)

# Add a shared title.
fig.suptitle(
    "Normalized Confusion Matrices - CIFAR-10",
    fontsize=18,
    fontweight="bold"
)

# Adjust the layout.
plt.tight_layout(rect=[0, 0, 0.96, 0.97])

# Save the comparison figure.
output_path = os.path.join(
    output_dir,
    "confusion_matrices_comparison.png"
)

plt.savefig(
    output_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print(f"SUCCESS: {output_path}")
