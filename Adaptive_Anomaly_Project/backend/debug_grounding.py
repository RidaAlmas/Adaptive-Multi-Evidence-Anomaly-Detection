import os
import sys
import argparse
from typing import Optional, List
from PIL import Image

# Add current directory to path
backend_dir = os.path.dirname(os.path.abspath(__file__))
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

from pipeline import AnomalyPipeline

def run_debug(sample_names: Optional[List[str]] = None, prompt: Optional[str] = None):
    project_root = os.path.dirname(backend_dir)
    models_dir = os.path.join(project_root, "models")
    debug_dir = os.path.join(project_root, "data", "debug_outputs")
    os.makedirs(debug_dir, exist_ok=True)

    pipeline = AnomalyPipeline(models_dir=models_dir)

    if not sample_names:
        sample_names = [
            "broken_small_bottle.png",
            "broken_large_bottle.png",
            "good_bottle.png"
        ]

    results = []

    for name in sample_names:
        sample_path = os.path.join(project_root, "data", "samples", "bottle", name)
        if not os.path.isfile(sample_path):
            sample_path = os.path.join(project_root, "data", "samples", name)
        if not os.path.isfile(sample_path):
            print(f"[ERROR] Sample file not found: {name}")
            continue

        res = pipeline.debug_grounding(
            image_path=sample_path,
            prompt=prompt,
            output_dir=debug_dir
        )
        results.append(res)
        print()

    return results

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Grounding DINO Debugging & Localization Verification")
    parser.add_argument("--samples", nargs="*", default=None, help="Sample image names")
    parser.add_argument("--prompt", type=str, default=None, help="Custom prompt")
    args = parser.parse_args()

    run_debug(sample_names=args.samples, prompt=args.prompt)
