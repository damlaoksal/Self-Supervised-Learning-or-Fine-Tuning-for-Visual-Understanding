
import torch
import torch.nn as nn
import torch.nn.functional as F


class NTXentLoss(nn.Module):
    """Normalized Temperature-scaled Cross Entropy loss for SimCLR."""

    def __init__(self, temperature=0.5):
        super().__init__()

        # Temperature controls the concentration of the similarity distribution.
        self.temperature = temperature

    def forward(self, z1, z2):
        """
        Compute the contrastive loss between two augmented views.

        Args:
            z1, z2: Projection vectors from two augmented views.
                    Shape: [batch_size, projection_dim]

        Returns:
            Scalar contrastive loss.
        """

        # Get batch size and device information.
        batch_size = z1.shape[0]
        device = z1.device

        # L2-normalize projection vectors along the feature dimension.
        # This makes the dot product equivalent to cosine similarity.
        z1 = F.normalize(z1, dim=1)
        z2 = F.normalize(z2, dim=1)

        # Concatenate both augmented views into a single tensor.
        # Resulting shape: [2 * batch_size, projection_dim]
        z = torch.cat([z1, z2], dim=0)

        # Compute pairwise cosine similarities between all projections.
        # Scale similarities using the temperature parameter.
        # Resulting shape: [2 * batch_size, 2 * batch_size]
        similarity = torch.matmul(z, z.T) / self.temperature

        # Create a mask to exclude self-similarity from the loss.
        mask = torch.eye(
            2 * batch_size,
            dtype=torch.bool,
            device=device
        )

        # Set diagonal entries to negative infinity.
        similarity = similarity.masked_fill(mask, float("-inf"))

        # Define positive pair indices.
        # Each view is paired with the corresponding sample from the other view.
        labels = torch.cat([
            torch.arange(batch_size, 2 * batch_size, device=device),
            torch.arange(0, batch_size, device=device)
        ])

        # Calculate the cross-entropy loss.
        # Positive pairs are the target classes, while other samples act as negatives.
        loss = F.cross_entropy(similarity, labels)

        return loss
