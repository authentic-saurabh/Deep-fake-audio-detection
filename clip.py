"""
train_grape_clip.py
Multimodal CLIP-style training for GRAPE dataset (fundus + tabular)
Author: Deepanshu
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from tqdm import tqdm

# =============================
# CONFIG
# =============================
BASE_PATH = r"C:\Users\deepa\Desktop\data\Prj-4"
EXCEL_PATH = os.path.join(BASE_PATH, "VF and clinical information.xlsx")
IMAGE_DIR = os.path.join(BASE_PATH, "ROI images\ROI images")
EPOCHS = 10
BATCH_SIZE = 8
LR = 1e-4
EMBED_DIM = 256
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# =============================
# DATA PREPARATION
# =============================
print("📂 Loading dataset...")
df = pd.read_excel(EXCEL_PATH, sheet_name="Baseline")
if df.iloc[0].isnull().sum() > 5:
    df = df.iloc[1:].reset_index(drop=True)

df.rename(columns={
    "Progression Status":"PLR2",
    "Unnamed: 8": "PLR3",
    "Unnamed: 9": "MD",
    "OCT RNFL thickness": "RNFL_thickness_mean",
    "Unnamed: 12": "RNFL_thickness_S",
    "Unnamed: 13": "RNFL_thickness_N",
    "Unnamed: 14": "RNFL_thickness_I",
    "Unnamed: 15": "RNFL_thickness_T"
}, inplace=True)

# Replace '/' or '-' with NaN
df.replace(['/', '-', ' '], np.nan, inplace=True)

# Convert the renamed RNFL and PLR columns to numeric
num_cols = [
    "PLR2", "PLR3","MD",
    "RNFL_thickness_mean",
    "RNFL_thickness_S",
    "RNFL_thickness_N",
    "RNFL_thickness_I",
    "RNFL_thickness_T"
]

for col in num_cols:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')

# Fill missing RNFL values with column mean (safe for numeric scaling)
df[num_cols] = df[num_cols].fillna(df[num_cols].mean())

# Identify numeric tabular columns (adjust as needed)
tabular_cols = ["Age", "IOP", "CCT", "RNFL_thickness_mean", "RNFL_thickness_S", 
                "RNFL_thickness_N", "RNFL_thickness_I", "RNFL_thickness_T"]

# Fallback if column names differ
tabular_cols = [c for c in tabular_cols if c in df.columns]

# Add path to each image
df["img_path"] = df["Corresponding CFP"].apply(lambda x: os.path.join(IMAGE_DIR, str(x)))

# Drop rows where image doesn’t exist
df = df[df["img_path"].apply(os.path.exists)].reset_index(drop=True)

# Scale tabular data
scaler = StandardScaler()
df[tabular_cols] = scaler.fit_transform(df[tabular_cols])

# Split train/val
train_df, val_df = train_test_split(df, test_size=0.2, random_state=42)

# =============================
# DATASET CLASS
# =============================
class GrapeDataset(Dataset):
    def __init__(self, dataframe, tab_cols, transform):
        self.df = dataframe
        self.tab_cols = tab_cols
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(row["img_path"]).convert("RGB")
        img = self.transform(img)
        tab = torch.tensor(row[self.tab_cols].values.astype(np.float32))
        return img, tab

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5,0.5,0.5], std=[0.5,0.5,0.5])
])

train_loader = DataLoader(GrapeDataset(train_df, tabular_cols, transform),
                          batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(GrapeDataset(val_df, tabular_cols, transform),
                        batch_size=BATCH_SIZE, shuffle=False)

# =============================
# MODEL DEFINITIONS
# =============================
class ImageEncoder(nn.Module):
    def __init__(self, embed_dim):
        super().__init__()
        self.backbone = models.resnet50(weights="IMAGENET1K_V2")
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, embed_dim)

    def forward(self, x):
        x = self.backbone(x)
        return F.normalize(x, dim=-1)

class TabularEncoder(nn.Module):
    def __init__(self, num_features, embed_dim):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.Linear(512, embed_dim)
        )

    def forward(self, x):
        x = self.mlp(x)
        return F.normalize(x, dim=-1)

class GrapeCLIP(nn.Module):
    def __init__(self, num_features, embed_dim):
        super().__init__()
        self.img_encoder = ImageEncoder(embed_dim)
        self.tab_encoder = TabularEncoder(num_features, embed_dim)
        self.temperature = nn.Parameter(torch.tensor(0.07))

    def forward(self, img, tab):
        img_emb = self.img_encoder(img)
        tab_emb = self.tab_encoder(tab)
        logits = img_emb @ tab_emb.T / self.temperature.exp()
        return logits

def clip_loss(logits):
    labels = torch.arange(logits.size(0)).to(logits.device)
    loss_i = F.cross_entropy(logits, labels)
    loss_t = F.cross_entropy(logits.T, labels)
    return (loss_i + loss_t) / 2

# =============================
# TRAINING LOOP
# =============================
model = GrapeCLIP(num_features=len(tabular_cols), embed_dim=EMBED_DIM).to(DEVICE)
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

print(f"🚀 Training on {DEVICE} for {EPOCHS} epochs...")

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0
    for imgs, tabs in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}"):
        imgs, tabs = imgs.to(DEVICE), tabs.to(DEVICE)
        logits = model(imgs, tabs)
        loss = clip_loss(logits)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    print(f"Epoch {epoch+1} | Loss: {total_loss / len(train_loader):.4f}")

torch.save(model.state_dict(), os.path.join(BASE_PATH, "grape_clip.pth"))
print("✅ Training complete! Model saved as grape_clip.pth")
