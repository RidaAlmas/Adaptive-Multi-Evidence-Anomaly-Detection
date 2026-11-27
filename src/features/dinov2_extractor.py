import os
import sys

root_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sub_project = os.path.join(root_dir, "Adaptive_Anomaly_Project")
if sub_project not in sys.path:
    sys.path.insert(0, sub_project)

from src.features.dinov2_extractor import (
    DINOv2Extractor,
    extract_feature,
    extract_feature_from_crop,
    get_default_extractor
)
