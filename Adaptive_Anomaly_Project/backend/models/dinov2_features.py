import os
import torch
import numpy as np
from PIL import Image
from typing import Dict, Any, List, Optional, Tuple, Union, Sequence
import io

class DINOv2FeatureExtractor:
    """
    Deep Visual Feature Extractor using DINOv2 (facebook/dinov2-base).
    
    Produces 768-dimensional normalized representations from the CLS token:
      outputs.last_hidden_state[:, 0, :]
    Also supports patch token extraction for spatial heatmaps.
    """

    def __init__(
        self,
        model_name: str = "facebook/dinov2-base",
        device: Optional[torch.device] = None
    ):
        self.model_name = model_name
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.feature_model = "DINOv2-base"
        self.feature_dimension = 768
        self.processor = None
        self.model = None
        self.load_model()

    def load_model(self):
        """Loads DINOv2 image processor and model from Hugging Face."""
        print("[DINOv2] Loading model...")
        from transformers import AutoImageProcessor, AutoModel

        self.processor = AutoImageProcessor.from_pretrained(self.model_name)
        self.model = AutoModel.from_pretrained(self.model_name).to(self.device)
        self.model.eval()
        print("[DINOv2] Model loaded.")

    def _prepare_image(self, image: Union[Image.Image, np.ndarray, str, bytes]) -> Image.Image:
        """Converts input image to PIL RGB."""
        if isinstance(image, Image.Image):
            return image.convert("RGB")
        elif isinstance(image, np.ndarray):
            return Image.fromarray(image).convert("RGB")
        elif isinstance(image, str):
            return Image.open(image).convert("RGB")
        elif isinstance(image, bytes):
            return Image.open(io.BytesIO(image)).convert("RGB")
        else:
            raise ValueError(f"Unsupported image type: {type(image)}")

    def extract_global_feature(self, image: Union[Image.Image, np.ndarray, str, bytes]) -> np.ndarray:
        """
        Extracts a normalized 768-dimensional global representation from the CLS token.
        """
        pil_img = self._prepare_image(image)
        inputs = self.processor(images=pil_img, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model(**inputs)

        # CLS token representation
        cls_token = outputs.last_hidden_state[:, 0, :]  # (1, 768)
        feat = cls_token.squeeze(0).cpu().numpy().astype(np.float32)

        # L2 Normalization
        norm = np.linalg.norm(feat)
        if norm > 1e-12:
            feat = feat / norm
        return feat

    def extract_region_feature(
        self,
        image: Union[Image.Image, np.ndarray, str, bytes],
        bbox: Sequence[int]
    ) -> np.ndarray:
        """
        Crops the region specified by bbox (x1, y1, x2, y2) and extracts
        a normalized 768-dimensional DINOv2 feature.
        """
        pil_img = self._prepare_image(image)
        w, h = pil_img.size

        if bbox is not None and len(bbox) == 4:
            x1, y1, x2, y2 = [int(round(c)) for c in bbox]
            # Ensure valid bounds
            x1 = max(0, min(w - 1, x1))
            y1 = max(0, min(h - 1, y1))
            x2 = max(x1 + 2, min(w, x2))
            y2 = max(y1 + 2, min(h, y2))
            cropped = pil_img.crop((x1, y1, x2, y2))
        else:
            cropped = pil_img

        return self.extract_global_feature(cropped)

    def extract_patch_features(
        self,
        image: Union[Image.Image, np.ndarray, str, bytes]
    ) -> Tuple[np.ndarray, Tuple[int, int]]:
        """
        Extracts spatial patch embeddings from DINOv2 for dense heatmap generation.
        DINOv2 uses 14x14 patches.
        Returns:
            patches: (num_patches, 768) normalized array
            spatial_grid: (grid_h, grid_w) tuple
        """
        pil_img = self._prepare_image(image)
        inputs = self.processor(images=pil_img, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model(**inputs)

        # Patch tokens exclude the CLS token (token index 0)
        patch_tokens = outputs.last_hidden_state[:, 1:, :]  # (1, N_patches, 768)
        patches = patch_tokens.squeeze(0).cpu().numpy().astype(np.float32)

        # L2 normalize each patch
        norms = np.linalg.norm(patches, axis=-1, keepdims=True)
        norms[norms == 0] = 1e-12
        patches = patches / norms

        num_patches = patches.shape[0]
        grid_dim = int(np.sqrt(num_patches))
        spatial_grid = (grid_dim, grid_dim)

        return patches, spatial_grid
