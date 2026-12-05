
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets

from src.augmentations import (
    get_supervised_train_transform,
    get_eval_transform,
    SimCLRTransform,
    get_imagenet_train_transform,
    get_imagenet_eval_transform
)


# Dataset configuration
DATA_ROOT = "./data"

NUM_CLASSES = 10
BATCH_SIZE = 128
NUM_WORKERS = 4
SEED = 42

# CIFAR-10 training set split: 90% training and 10% validation.
TRAIN_SIZE = 45000
VAL_SIZE = 5000


def get_train_val_indices():
    """
    Generate a fixed and reproducible train/validation split.

    The same indices are used across experiments to ensure
    consistent training and validation subsets.
    """

    # Set a fixed random seed to ensure reproducibility.
    generator = torch.Generator().manual_seed(SEED)

    # Randomly shuffle all 50,000 training sample indices.
    indices = torch.randperm(
        TRAIN_SIZE + VAL_SIZE,
        generator=generator
    ).tolist()

    # Split the indices into training and validation subsets.
    train_indices = indices[:TRAIN_SIZE]
    val_indices = indices[TRAIN_SIZE:]

    return train_indices, val_indices


def get_dataloaders(batch_size=BATCH_SIZE):
    """
    Create standard CIFAR-10 dataloaders for training,
    validation, and testing.

    Used for scratch training and SimCLR fine-tuning experiments.
    """

    # Create separate dataset objects to apply different transformations
    # to the training and validation subsets.
    train_dataset = datasets.CIFAR10(
        root=DATA_ROOT,
        train=True,
        download=True,
        transform=get_supervised_train_transform()
    )

    eval_dataset = datasets.CIFAR10(
        root=DATA_ROOT,
        train=True,
        download=True,
        transform=get_eval_transform()
    )

    # Use the same reproducible split across all experiments.
    train_indices, val_indices = get_train_val_indices()

    # Create training and validation subsets using the selected indices.
    train_subset = Subset(train_dataset, train_indices)
    val_subset = Subset(eval_dataset, val_indices)

    # Load the independent CIFAR-10 test set.
    test_dataset = datasets.CIFAR10(
        root=DATA_ROOT,
        train=False,
        download=True,
        transform=get_eval_transform()
    )

    # Common DataLoader settings.
    common_loader_args = {
        "num_workers": NUM_WORKERS,
        "pin_memory": torch.cuda.is_available()
    }

    # Shuffle training samples at each epoch.
    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        **common_loader_args
    )

    # Keep validation and test samples in a fixed order.
    val_loader = DataLoader(
        val_subset,
        batch_size=batch_size,
        shuffle=False,
        **common_loader_args
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        **common_loader_args
    )

    return train_loader, val_loader, test_loader


def get_imagenet_dataloaders(batch_size=BATCH_SIZE):
    """
    Create dedicated CIFAR-10 dataloaders for ImageNet-pretrained ResNet18.

    Images are resized/cropped to 224x224 and normalized
    using ImageNet statistics.

    The same 45K/5K train/validation split is used
    to ensure consistency across experiments.
    """

    # Apply ImageNet-specific augmentation to training images.
    train_dataset = datasets.CIFAR10(
        root=DATA_ROOT,
        train=True,
        download=True,
        transform=get_imagenet_train_transform()
    )

    # Apply ImageNet-specific evaluation preprocessing
    # to validation images.
    eval_dataset = datasets.CIFAR10(
        root=DATA_ROOT,
        train=True,
        download=True,
        transform=get_imagenet_eval_transform()
    )

    # Reuse the same training and validation indices.
    train_indices, val_indices = get_train_val_indices()

    train_subset = Subset(train_dataset, train_indices)
    val_subset = Subset(eval_dataset, val_indices)

    # Keep the test set separate from training and validation.
    test_dataset = datasets.CIFAR10(
        root=DATA_ROOT,
        train=False,
        download=True,
        transform=get_imagenet_eval_transform()
    )

    # Common DataLoader settings.
    common_loader_args = {
        "num_workers": NUM_WORKERS,
        "pin_memory": torch.cuda.is_available()
    }

    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        **common_loader_args
    )

    val_loader = DataLoader(
        val_subset,
        batch_size=batch_size,
        shuffle=False,
        **common_loader_args
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        **common_loader_args
    )

    return train_loader, val_loader, test_loader


def get_simclr_dataloader(batch_size=BATCH_SIZE):
    """
    Create the training dataloader for SimCLR self-supervised pretraining.

    Each image is transformed into two augmented views.
    The labels returned by CIFAR-10 are not used during contrastive learning.
    """

    # Apply SimCLR augmentations to generate two views of each image.
    simclr_dataset = datasets.CIFAR10(
        root=DATA_ROOT,
        train=True,
        download=True,
        transform=SimCLRTransform()
    )

    # Use only the training subset; validation and test images
    # are excluded from self-supervised pretraining.
    train_indices, _ = get_train_val_indices()

    train_subset = Subset(
        simclr_dataset,
        train_indices
    )

    # drop_last=True ensures all batches have the same size,
    # which is useful for contrastive learning.
    simclr_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
        drop_last=True
    )

    return simclr_loader

def get_simclr_224_dataloader(batch_size=128):

    simclr_dataset = datasets.CIFAR10(
        root=DATA_ROOT,
        train=True,
        download=True,
        transform=SimCLRTransform(
            image_size=224,
            imagenet_normalization=True
        )
    )

    train_indices, _ = get_train_val_indices()

    train_subset = Subset(
        simclr_dataset,
        train_indices
    )

    simclr_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
        drop_last=True
    )

    return simclr_loader


if __name__ == "__main__":

    # Test standard CIFAR-10 dataloaders.
    print("Testing standard CIFAR-10 dataloaders...")

    train_loader, val_loader, test_loader = get_dataloaders()

    print("Train samples:", len(train_loader.dataset))
    print("Validation samples:", len(val_loader.dataset))
    print("Test samples:", len(test_loader.dataset))

    images, labels = next(iter(train_loader))

    print("Train image shape:", images.shape)
    print("Train labels shape:", labels.shape)

    # Test ImageNet-specific dataloaders.
    print("\nTesting ImageNet dataloaders...")

    imagenet_train, imagenet_val, imagenet_test = (
        get_imagenet_dataloaders()
    )

    print("ImageNet train samples:", len(imagenet_train.dataset))
    print("ImageNet validation samples:", len(imagenet_val.dataset))
    print("ImageNet test samples:", len(imagenet_test.dataset))

    imagenet_images, imagenet_labels = next(iter(imagenet_train))

    print("ImageNet train image shape:", imagenet_images.shape)
    print("ImageNet train labels shape:", imagenet_labels.shape)

    # Test SimCLR dataloader and its two augmented views.
    print("\nTesting SimCLR dataloader...")

    simclr_loader = get_simclr_dataloader()

    views, labels = next(iter(simclr_loader))

    view1, view2 = views

    print("SimCLR samples:", len(simclr_loader.dataset))
    print("View 1 shape:", view1.shape)
    print("View 2 shape:", view2.shape)
