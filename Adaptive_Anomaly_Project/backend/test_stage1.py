import os
import sys
from pipeline import AnomalyPipeline

def test_stage1():
    backend_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.dirname(backend_dir)
    bottle_samples_dir = os.path.join(project_dir, "data", "samples", "bottle")
    samples_dir = bottle_samples_dir if os.path.exists(bottle_samples_dir) else os.path.join(project_dir, "data", "samples")
    models_dir = os.path.join(project_dir, "models")

    # Initialize Stage 1 Research Pipeline
    pipe = AnomalyPipeline(models_dir=models_dir)

    test_images = [
        "good_bottle.png",
        "broken_small_bottle.png",
        "broken_large_bottle.png",
        "contamination_bottle.png"
    ]

    for img_name in test_images:
        img_path = os.path.join(samples_dir, img_name)
        if not os.path.exists(img_path):
            img_path = os.path.join(project_dir, "data", "samples", img_name)
        if not os.path.exists(img_path):
            print(f"Error: {img_path} not found.")
            continue

        result = pipe.predict(img_path, product_name="Bottle")

        product_box = result.get("product_box", [])
        defect_box = result.get("defect_box")
        grounding = result.get("grounding", {})
        evidence = result.get("evidence", {})
        feat_info = result.get("feature_extractor", {})

        print("================================")
        print(f"IMAGE: {img_name}")
        print("================================")
        print()
        print("Grounding DINO:")
        print(f"Product box: {product_box}")
        print(f"Defect box: {defect_box}")
        print(f"Label: {grounding.get('label', '')}")
        print(f"Confidence: {grounding.get('confidence', 0.0):.4f}")
        print()
        print("DINOv2:")
        print(f"Model: {feat_info.get('model', 'DINOv2-base')}")
        print(f"Feature dimension: {feat_info.get('dimension', 768)}")
        print()
        print("Evidence Scores:")
        print(f"Memory: {evidence.get('memory', 0.0):.4f}")
        print(f"Flow: {evidence.get('flow', 0.0):.4f}")
        print(f"Grounding: {evidence.get('grounding', 0.0):.4f}")
        print()
        print(f"Fusion: {result.get('fusion_score', 0.0):.4f}")
        print(f"Threshold: {result.get('decision_threshold', 0.0):.4f}")
        print(f"Prediction: {result.get('prediction', '')}")
        print()

if __name__ == "__main__":
    test_stage1()
