import os
import glob
import pickle
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from sklearn.decomposition import PCA

from models.loader import SimpleNormalizingFlow

def extract_features_from_img(img_path, model, transform, device):
    img = Image.open(img_path).convert("RGB")
    tensor = transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        # Hook layer2 and layer3
        feats = []
        def hook(m, inp, out):
            feats.append(out)
        h1 = model.layer2.register_forward_hook(hook)
        h2 = model.layer3.register_forward_hook(hook)
        _ = model(tensor)
        h1.remove()
        h2.remove()
        
        # Resize layer3 to layer2 resolution and concatenate
        f1 = feats[0]  # (1, 128, H, W)
        f2 = feats[1]  # (1, 256, H/2, W/2)
        f2_up = nn.functional.interpolate(f2, size=f1.shape[2:], mode="bilinear", align_corners=False)
        combined = torch.cat([f1, f2_up], dim=1) # (1, 384, H, W)
        
        # Flatten patches: (H*W, 384)
        patches = combined.squeeze(0).permute(1, 2, 0).reshape(-1, combined.shape[1])
        return patches.cpu().numpy()

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT).to(device)
    backbone.eval()
    
    train_files = glob.glob("Adaptive_Anomaly_Project/data/train_good/bottle/train/good/*.png")
    if not train_files:
        train_files = glob.glob("Adaptive_Anomaly_Project/data/train_good/*.png")
    print(f"Found {len(train_files)} training images")
    
    all_patches = []
    for p in train_files:
        patches = extract_features_from_img(p, backbone, transform, device)
        # Subsample for memory efficiency
        idx = np.random.choice(len(patches), size=min(len(patches), 300), replace=False)
        all_patches.append(patches[idx])
        
    all_patches = np.concatenate(all_patches, axis=0)
    print(f"Extracted {all_patches.shape[0]} normal patch features (dim={all_patches.shape[1]})")
    
    # 1. Fit PCA (384 -> 64)
    pca = PCA(n_components=64, random_state=42)
    reduced_patches = pca.fit_transform(all_patches)
    print(f"PCA reduced patches shape: {reduced_patches.shape}")
    
    out_dir = "Adaptive_Anomaly_Project/models"
    os.makedirs(out_dir, exist_ok=True)
    
    pca_path = os.path.join(out_dir, "bottle_pca.pkl")
    with open(pca_path, "wb") as f:
        pickle.dump(pca, f)
    print(f"Saved: {pca_path}")
    
    # 2. Save Memory Bank & Adaptive Memory Bank
    # Core-set / sample 1500 prototypes
    n_prototypes = min(1500, len(reduced_patches))
    proto_idx = np.random.choice(len(reduced_patches), size=n_prototypes, replace=False)
    memory_bank = torch.tensor(reduced_patches[proto_idx], dtype=torch.float32)
    
    mem_path = os.path.join(out_dir, "bottle_memory.pt")
    torch.save({"memory": memory_bank}, mem_path)
    print(f"Saved: {mem_path} (shape: {memory_bank.shape})")
    
    mem_adapt_path = os.path.join(out_dir, "bottle_memory_adaptive.pt")
    torch.save({"memory": memory_bank.clone()}, mem_adapt_path)
    print(f"Saved: {mem_adapt_path}")
    
    # 3. Train Normalizing Flow on normal patches
    flow = SimpleNormalizingFlow(dim=64, num_layers=4).to(device)
    optimizer = torch.optim.Adam(flow.parameters(), lr=1e-3, weight_decay=1e-5)
    
    dataset = torch.tensor(reduced_patches, dtype=torch.float32)
    loader = torch.utils.data.DataLoader(dataset, batch_size=256, shuffle=True)
    
    print("Training Normalizing Flow on normal feature distribution...")
    flow.train()
    for epoch in range(25):
        total_loss = 0
        for batch in loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            nll = flow.compute_nll(batch)
            loss = torch.mean(nll)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
    print(f"Normalizing Flow trained. Final Loss: {total_loss/len(loader):.4f}")
    
    flow_path = os.path.join(out_dir, "bottle_flow.pt")
    torch.save({"state_dict": flow.state_dict()}, flow_path)
    print(f"Saved: {flow_path}")
    print("All model files built successfully!")

if __name__ == "__main__":
    main()
