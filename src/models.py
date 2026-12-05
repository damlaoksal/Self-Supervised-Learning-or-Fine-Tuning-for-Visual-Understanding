
import torch
import torch.nn as nn
from torchvision import models


NUM_CLASSES = 10
PROJECTION_DIM = 128


def create_resnet18(pretrained=False, num_classes=NUM_CLASSES):
    """
    Creates a ResNet18 classification model.

    Args:
        pretrained (bool): If True, loads ImageNet pretrained weights.
                           If False, initializes the model from scratch.
        num_classes (int): Number of output classes.

    Returns:
        torch.nn.Module: ResNet18 classification model.
    """

    # Load ImageNet pretrained weights if requested.
    # Otherwise, initialize the network with random weights.
    weights = (
        models.ResNet18_Weights.IMAGENET1K_V1
        if pretrained
        else None
    )

    model = models.resnet18(weights=weights)

    # Replace the original fully connected layer with a classifier
    # adapted to the number of target classes.
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)

    return model


class SimCLRModel(nn.Module):
    """
    SimCLR architecture consisting of:
    - ResNet18 encoder for feature extraction.
    - MLP projection head for contrastive representation learning.
    """

    def __init__(self, projection_dim=PROJECTION_DIM):
        super().__init__()

        # Initialize the ResNet18 encoder from scratch.
        self.encoder = models.resnet18(weights=None)

        # Obtain the dimensionality of the encoder's output features.
        feature_dim = self.encoder.fc.in_features

        # Remove the original classification layer.
        # The encoder now outputs a feature representation instead of class scores.
        self.encoder.fc = nn.Identity()

        # Define the MLP projection head.
        # It maps encoder features to a lower-dimensional representation
        # used by the contrastive learning objective.
        self.projector = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.ReLU(),
            nn.Linear(feature_dim, projection_dim)
        )

    def forward(self, x):
        # Extract feature representations using the ResNet18 encoder.
        features = self.encoder(x)

        # Map the extracted features into the projection space.
        projections = self.projector(features)

        return features, projections


if __name__ == "__main__":

    # Initialize a ResNet18 model with random weights.
    scratch_model = create_resnet18(pretrained=False)

    # Initialize a ResNet18 model with ImageNet pretrained weights.
    pretrained_model = create_resnet18(pretrained=True)

    # Initialize the SimCLR model with a randomly initialized encoder.
    simclr_model = SimCLRModel()

    # Create a dummy batch of 8 RGB images with CIFAR-10 resolution.
    x = torch.randn(8, 3, 32, 32)

    # Verify the output dimensions of the classification models.
    scratch_output = scratch_model(x)
    pretrained_output = pretrained_model(x)

    # Verify the output dimensions of the SimCLR encoder and projection head.
    features, projections = simclr_model(x)

    print("Scratch model output:", scratch_output.shape)
    print("Pretrained model output:", pretrained_output.shape)
    print("SimCLR features:", features.shape)
    print("SimCLR projections:", projections.shape)
