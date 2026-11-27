"""
Verification script for FastAPI /predict endpoint
Tests good_bottle.png, broken_small_bottle.png, and broken_large_bottle.png
"""
import os
import sys
from fastapi.testclient import TestClient

backend_dir = r"c:\Users\sathw\Downloads\major\Adaptive_Anomaly_Project\backend"
project_dir = r"c:\Users\sathw\Downloads\major\Adaptive_Anomaly_Project"
for p in [project_dir, backend_dir]:
    if p not in sys.path:
        sys.path.insert(0, p)

# pyrefly: ignore [missing-import]
from main import app

client = TestClient(app)

samples_dir = os.path.join(project_dir, "data", "samples")
test_images = [
    "good_bottle.png",
    "broken_small_bottle.png",
    "broken_large_bottle.png"
]

print("=" * 65)
print("TESTING FASTAPI POST /predict ENDPOINT")
print("=" * 65)

for img_name in test_images:
    img_path = os.path.join(samples_dir, img_name)
    if not os.path.exists(img_path):
        img_path = os.path.join(samples_dir, "bottle", img_name)
    
    print(f"\nSending POST /predict with file: {img_name}")
    with open(img_path, "rb") as f:
        response = client.post(
            "/predict",
            files={"file": (img_name, f, "image/png")},
            data={"product": "Bottle", "threshold": "0.3550"}
        )
    
    if response.status_code != 200:
        print(f"FAILED with status {response.status_code}: {response.text}")
        continue
        
    data = response.json()
    print(f"Status Code: {response.status_code}")
    print(f"  detected:                 {data.get('detected')}")
    print(f"  grounding_score:          {data.get('grounding_score')}")
    print(f"  bounding_box:             {data.get('bounding_box')}")
    print(f"  nearest_normal_image:     {data.get('nearest_normal_image')}")
    print(f"  memory_similarity:        {data.get('memory_similarity')}")
    print(f"  memory_deviation:         {data.get('memory_deviation')}")
    print(f"  flow_nll:                 {data.get('flow_nll')}")
    print(f"  flow_anomaly_score:       {data.get('flow_anomaly_score')}")
    print(f"  calibrated_anomaly_score: {data.get('calibrated_anomaly_score')}")
    print(f"  threshold:                {data.get('threshold')}")
    print(f"  decision:                 {data.get('decision')}")
    print("-" * 50)
