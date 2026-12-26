"""Small Siamese CNN for word-level handwriting writer verification."""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F


class HandwritingEncoder(nn.Module):
    """Map grayscale word images [B, 1, 64, 256] to L2-normalized embeddings [B, D]."""
    def __init__(self, embedding_dim: int = 256, dropout: float = 0.15):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                         # [B, 32, 32, 128]
            nn.Conv2d(32, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                         # [B, 64, 16, 64]
            nn.Conv2d(64, 128, 3, padding=1, bias=False), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                         # [B, 128, 8, 32]
            nn.Conv2d(128, 192, 3, padding=1, bias=False), nn.BatchNorm2d(192), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                         # [B, 192, 4, 16]
        )
        # Mean and max pooling preserve global stroke statistics without a huge flattened layer.
        self.projection = nn.Sequential(
            nn.Linear(192 * 2, 512), nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(512, embedding_dim),
        )
        self.embedding_dim = embedding_dim

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if images.ndim != 4 or images.shape[1] != 1:
            raise ValueError(f"Expected images [B, 1, H, W], got {tuple(images.shape)}")
        x = self.features(images)
        avg = F.adaptive_avg_pool2d(x, 1).flatten(1)
        mx = F.adaptive_max_pool2d(x, 1).flatten(1)
        return F.normalize(self.projection(torch.cat([avg, mx], dim=1)), p=2, dim=1)


class SiameseWriterModel(nn.Module):
    """Shared encoder + pair comparison head. Returns one logit per pair [B]."""
    def __init__(self, embedding_dim: int = 256, dropout: float = 0.15):
        super().__init__()
        self.encoder = HandwritingEncoder(embedding_dim, dropout)
        # Symmetric pair features: |a-b| and a*b; order of the two images does not matter.
        self.comparison_head = nn.Sequential(
            nn.Linear(embedding_dim * 2, 256), nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(256, 64), nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, image_a: torch.Tensor, image_b: torch.Tensor, return_embeddings: bool = False):
        emb_a = self.encoder(image_a)
        emb_b = self.encoder(image_b)  # same encoder instance/weights
        pair_features = torch.cat([torch.abs(emb_a - emb_b), emb_a * emb_b], dim=1)
        logits = self.comparison_head(pair_features).squeeze(1)  # [B], raw logits for BCEWithLogitsLoss
        if return_embeddings:
            return logits, emb_a, emb_b
        return logits

    def score_embeddings(self, embedding_a: torch.Tensor, embedding_b: torch.Tensor) -> torch.Tensor:
        """Compare already-computed embeddings; returns raw logits [B]."""
        features = torch.cat([torch.abs(embedding_a - embedding_b), embedding_a * embedding_b], dim=1)
        return self.comparison_head(features).squeeze(1)


def smoke_test(device: str = "cpu") -> None:
    model = SiameseWriterModel().to(device).eval()
    a, b = torch.rand(4, 1, 64, 256, device=device), torch.rand(4, 1, 64, 256, device=device)
    with torch.no_grad():
        logits, ea, eb = model(a, b, return_embeddings=True)
    assert ea.shape == eb.shape == (4, 256)
    assert logits.shape == (4,)
    loss = nn.BCEWithLogitsLoss()(logits, torch.tensor([1., 0., 1., 0.], device=device))
    print(f"input={tuple(a.shape)} embedding={tuple(ea.shape)} pair_logits={tuple(logits.shape)} loss={loss.item():.4f}")


if __name__ == "__main__":
    smoke_test()
