"""
Lightweight Person Re-Identification Feature Extractor.

Extracts deterministic L2-normalised appearance embeddings from person bounding
box crops using a pretrained torchvision backbone (ResNet18) without untrained
randomly initialised projection layers. Optional trained ReID checkpoint weights
can be supplied via ``weights_path``.
"""

from __future__ import annotations

import logging
from pathlib import Path
import threading
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms as T

logger = logging.getLogger("perception.reid")


class PersonFeatureExtractor:
    """Extracts deterministic L2-normalised person appearance embeddings from image crops."""

    def __init__(
        self,
        device: Optional[str] = None,
        embedding_dim: int = 512,
        weights_path: Optional[str] = None,
    ):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self._device = torch.device(device)

        backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        in_features = backbone.fc.in_features

        if weights_path:
            ckpt_path = Path(weights_path)
            if not ckpt_path.is_file():
                raise FileNotFoundError(f"ReID weights not found: {weights_path}")
            state = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
            if embedding_dim != in_features:
                backbone.fc = nn.Linear(in_features, embedding_dim)
            else:
                backbone.fc = nn.Identity()
            backbone.load_state_dict(state, strict=False)
            self._embedding_dim = embedding_dim
        else:
            # Remove classifier head directly; never attach untrained random linear layers.
            backbone.fc = nn.Identity()
            self._embedding_dim = in_features

        backbone.eval()
        self._model = backbone.to(self._device)
        self._lock = threading.Lock()

        # ImageNet normalisation
        self._transform = T.Compose([
            T.ToPILImage(),
            T.Resize((256, 128)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        logger.info("[ReID] Feature extractor ready on %s (dim=%d)", self._device, self._embedding_dim)

    @property
    def embedding_dim(self) -> int:
        return self._embedding_dim

    @torch.no_grad()
    def extract(self, person_crop: np.ndarray) -> np.ndarray:
        """
        Extract and L2-normalise embedding from a person crop image.

        Args:
            person_crop: BGR uint8 numpy array (H, W, 3) from OpenCV.

        Returns:
            L2-normalised float32 numpy array of shape (embedding_dim,).
        """
        # Convert BGR to RGB
        rgb = person_crop[..., ::-1].copy()

        tensor = self._transform(rgb).unsqueeze(0).to(self._device)
        with self._lock:
            embedding = self._model(tensor)  # (1, embedding_dim)
            embedding = nn.functional.normalize(embedding, p=2, dim=1)
        return embedding.squeeze(0).cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def extract_batch(self, crops: list[np.ndarray]) -> np.ndarray:
        """Extract embeddings for a batch of person crops."""
        if not crops:
            return np.empty((0, self._embedding_dim), dtype=np.float32)
        tensors = torch.stack([self._transform(c[..., ::-1].copy()) for c in crops]).to(self._device)
        with self._lock:
            embeddings = self._model(tensors)
            embeddings = nn.functional.normalize(embeddings, p=2, dim=1)
        return embeddings.cpu().numpy().astype(np.float32)