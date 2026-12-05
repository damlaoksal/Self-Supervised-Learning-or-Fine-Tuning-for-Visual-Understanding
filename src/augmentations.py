
from torchvision import transforms


# CIFAR-10 channel-wise mean and standard deviation.
# Used for standard CIFAR-10 experiments and 32x32 SimCLR.
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


# ImageNet channel-wise mean and standard deviation.
# Used for 224x224 experiments.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def get_supervised_train_transform(image_size=32):
    """Training augmentation for supervised CIFAR-10 experiments."""

    return transforms.Compose([
        # Apply random cropping with padding.
        transforms.RandomCrop(image_size, padding=4),

        # Random horizontal flipping.
        transforms.RandomHorizontalFlip(),

        # Convert PIL image to tensor.
        transforms.ToTensor(),

        # Normalize using CIFAR-10 statistics.
        transforms.Normalize(
            mean=CIFAR10_MEAN,
            std=CIFAR10_STD
        )
    ])


def get_eval_transform():
    """Evaluation transform for standard CIFAR-10 experiments."""

    return transforms.Compose([
        transforms.ToTensor(),

        # CIFAR-10 normalization.
        transforms.Normalize(
            mean=CIFAR10_MEAN,
            std=CIFAR10_STD
        )
    ])


def get_simclr_transform(image_size=32, imagenet_normalization=False):
    """
    Single-view augmentation for SimCLR.

    Default configuration:
        32x32 images with CIFAR-10 normalization.

    224x224 configuration:
        224x224 images with ImageNet normalization.
    """

    # Select normalization statistics.
    if imagenet_normalization:
        mean = IMAGENET_MEAN
        std = IMAGENET_STD
    else:
        mean = CIFAR10_MEAN
        std = CIFAR10_STD

    return transforms.Compose([
        transforms.RandomResizedCrop(
            size=image_size,
            scale=(0.5, 1.0)
        ),

        transforms.RandomHorizontalFlip(),

        transforms.RandomApply([
            transforms.ColorJitter(
                brightness=0.4,
                contrast=0.4,
                saturation=0.4,
                hue=0.1
            )
        ], p=0.8),

        transforms.RandomGrayscale(p=0.2),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=mean,
            std=std
        )
    ])


class SimCLRTransform:
    """
    Generate two independently augmented views of an image.

    Default: 32x32 with CIFAR-10 normalization.
    Optional: 224x224 with ImageNet normalization.
    """

    def __init__(self, image_size=32, imagenet_normalization=False):

        self.transform = get_simclr_transform(
            image_size=image_size,
            imagenet_normalization=imagenet_normalization
        )

    def __call__(self, image):

        # Generate two independent augmented views.
        view1 = self.transform(image)
        view2 = self.transform(image)

        return view1, view2


def get_imagenet_train_transform():
    """
    Training augmentation for ImageNet-pretrained ResNet18
    fine-tuning on CIFAR-10.

    Images are resized and cropped to 224x224.
    ImageNet normalization is applied.
    """

    return transforms.Compose([
        transforms.Resize(256),

        transforms.RandomResizedCrop(
            224,
            scale=(0.8, 1.0)
        ),

        transforms.RandomHorizontalFlip(),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=IMAGENET_MEAN,
            std=IMAGENET_STD
        )
    ])


def get_imagenet_eval_transform():
    """
    Evaluation transform for ImageNet-pretrained ResNet18.

    Images are resized to 256x256 and center-cropped
    to 224x224.
    """

    return transforms.Compose([
        transforms.Resize(256),

        transforms.CenterCrop(224),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=IMAGENET_MEAN,
            std=IMAGENET_STD
        )
    ])
