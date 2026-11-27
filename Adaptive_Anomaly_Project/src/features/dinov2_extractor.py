"""
DINOv2 Feature Extractor Module
Stage 2A: Deep Visual Feature Extraction for Industrial Anomaly Detection

This module extracts L2-normalized deep representations from images/crops
using the pretrained DINOv2 foundation model (facebook/dinov2-base).
"""

import os
import io
import logging
from typing import Union, List, Optional, Tuple
import numpy as np
from PIL import Image
import torch

# Configure logger
logger = logging.getLogger("DINOv2Extractor")
if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter("[INFO] %(message)s")
    handler.setFormatter(formatter)
    logger.addHandler(handler)
logger.setLevel(logging.INFO)


class DINOv2Extractor:
    """
    Pretrained DINOv2 Feature Extractor (facebook/dinov2-base).
    Extracts L2-normalized 768-D CLS token representation from localized crops.
    """

    def __init__(
        self,
        model_name: str = "facebook/dinov2-base",
        device: Optional[Union[str, torch.device]] = None,
        normalize: bool = True
    ):
        self.model_name = model_name
        self.normalize = normalize

        # Resolve device: auto / cuda / cpu
        if device is None or device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        elif isinstance(device, str):
            self.device = torch.device(device)
        else:
            self.device = device

        self.processor = None
        self.model = None
        self.feature_dimension = None

        self._load_model()

    def _load_model(self):
        """Loads Hugging Face DINOv2 processor and model in evaluation mode."""
        logger.info(f"Loading DINOv2 model ({self.model_name})...")
        logger.info(f"Device: {self.device}")

        from transformers import AutoImageProcessor, AutoModel

        self.processor = AutoImageProcessor.from_pretrained(self.model_name)
        self.model = AutoModel.from_pretrained(self.model_name).to(self.device)
        self.model.eval()

        # Deterministic output dimension verification from loaded model configuration
        self.feature_dimension = getattr(self.model.config, "hidden_size", 768)
        logger.info(f"Embedding dimension: {self.feature_dimension}")

    def _prepare_image(self, image: Union[Image.Image, np.ndarray, str, bytes]) -> Image.Image:
        """Converts input image to PIL RGB format."""
        if isinstance(image, Image.Image):
            return image.convert("RGB")
        elif isinstance(image, np.ndarray):
            return Image.fromarray(image).convert("RGB")
        elif isinstance(image, str):
            if not os.path.exists(image):
                raise FileNotFoundError(f"Image not found at path: {image}")
            return Image.open(image).convert("RGB")
        elif isinstance(image, bytes):
            return Image.open(io.BytesIO(image)).convert("RGB")
        else:
            raise TypeError(f"Unsupported image type: {type(image)}")

    def extract_feature(
        self,
        image: Union[Image.Image, np.ndarray, str, bytes]
    ) -> np.ndarray:
        """
        Extracts L2-normalized DINOv2 feature vector from an image or crop.
        
        Args:
            image: PIL Image, NumPy RGB array, image file path, or raw bytes.
            
        Returns:
            np.ndarray of shape (D,) representing the normalized CLS token.
        """
        pil_img = self._prepare_image(image)
        inputs = self.processor(images=pil_img, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model(**inputs)

        # Extract CLS token: outputs.last_hidden_state[:, 0, :]
        cls_token = outputs.last_hidden_state[:, 0, :].squeeze(0).cpu().numpy().astype(np.float32)

        # L2 normalization
        if self.normalize:
            norm = np.linalg.norm(cls_token)
            if norm > 1e-12:
                cls_token = cls_token / norm

        return cls_token

    def extract_feature_from_crop(
        self,
        crop: Union[Image.Image, np.ndarray, str, bytes]
    ) -> np.ndarray:
        """
        Alias / dedicated method for extracting features from a localized bounding box crop.
        """
        return self.extract_feature(crop)

    def extract_batch(
        self,
        images: List[Union[Image.Image, np.ndarray, str, bytes]],
        batch_size: int = 16
    ) -> np.ndarray:
        """
        Extracts L2-normalized features in batches.
        
        Args:
            images: List of PIL images, numpy arrays, or paths.
            batch_size: Inference batch size.
            
        Returns:
            np.ndarray of shape (N, D).
        """
        all_features = []
        pil_images = [self._prepare_image(img) for img in images]

        for i in range(0, len(pil_images), batch_size):
            batch = pil_images[i:i + batch_size]
            inputs = self.processor(images=batch, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            with torch.no_grad():
                outputs = self.model(**inputs)

            cls_tokens = outputs.last_hidden_state[:, 0, :].cpu().numpy().astype(np.float32)

            if self.normalize:
                norms = np.linalg.norm(cls_tokens, axis=-1, keepdims=True)
                norms[norms < 1e-12] = 1e-12
                cls_tokens = cls_tokens / norms

            all_features.append(cls_tokens)

        return np.vstack(all_features) if all_features else np.empty((0, self.feature_dimension), dtype=np.float32)


# Reusable global extractor instance for convenience
_default_extractor: Optional[DINOv2Extractor] = None

def get_default_extractor(device: Optional[str] = "auto") -> DINOv2Extractor:
    global _default_extractor
    if _default_extractor is None:
        _default_extractor = DINOv2Extractor(device=device)
    return _default_extractor

def extract_feature(
    image: Union[Image.Image, np.ndarray, str, bytes],
    extractor: Optional[DINOv2Extractor] = None
) -> np.ndarray:
    """Convenience functional interface for single image feature extraction."""
    ext = extractor or get_default_extractor()
    return ext.extract_feature(image)

def extract_feature_from_crop(
    crop: Union[Image.Image, np.ndarray, str, bytes],
    extractor: Optional[DINOv2Extractor] = None
) -> np.ndarray:
    """Convenience functional interface for crop feature extraction."""
    ext = extractor or get_default_extractor()
    return ext.extract_feature_from_crop(crop)
