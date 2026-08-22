"""
train_progression_classifier.py
Fine-tune GRAPE-CLIP embeddings for glaucoma progression prediction.
Author: Deepanshu
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score
from tqdm import tqdm

# ===========================================
# CONFIGURATION
# ===========================================
BASE_PATH = r"C:\Users\deepa\Desktop\data\Prj-4"
EXCEL_PATH = os.path.join(BASE_PATH, "VF and clinical information.xlsx")
IMAGE_DIR = os.path.join(BASE_PATH, "ROI images\ROI images")
CLIP_WEIGHTS = os.path.join(BASE_PATH, "grape_clip.pth")

EPOCHS = 10
BATCH_SIZE = 8
LR = 1e-4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EMBED_DIM = 256

# ===========================================
# LOAD DATA
# ===========================================
print("📂 Loading GRAPE data...")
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
df[num_cols] = df[num_cols].fillna(0)

# Pick the progression label you want (choose any one)
LABEL_COL = "PLR2"  # try "MD Slope" or "PLR2" if available
df = df.dropna(subset=[LABEL_COL])

# Numeric columns for tabular features
tabular_cols = ["Age", "IOP", "CCT", "RNFL_thickness_mean", "RNFL_thickness_S",
                "RNFL_thickness_N", "RNFL_thickness_I", "RNFL_thickness_T"]
tabular_cols = [c for c in tabular_cols if c in df.columns]

# Convert categorical label to int if necessary
df[LABEL_COL] = df[LABEL_COL].apply(lambda x: 1 if x == 1 or x == "Progressed" else 0)

# Add image paths
df["img_path"] = df["Corresponding CFP"].apply(lambda x: os.path.join(IMAGE_DIR, str(x)))
df = df[df["img_path"].apply(os.path.exists)].reset_index(drop=True)

# Scale tabular data
scaler = StandardScaler()
df[tabular_cols] = scaler.fit_transform(df[tabular_cols])

# Split data
train_df, val_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df[LABEL_COL])

# ===========================================
# DATASET CLASS
# ===========================================
class GrapeClassifierDataset(Dataset):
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
        label = torch.tensor(row[LABEL_COL], dtype=torch.long)
        return img, tab, label

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5,0.5,0.5], std=[0.5,0.5,0.5])
])

train_loader = DataLoader(GrapeClassifierDataset(train_df, tabular_cols, transform),
                          batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(GrapeClassifierDataset(val_df, tabular_cols, transform),
                        batch_size=BATCH_SIZE, shuffle=False)

# ===========================================
# LOAD PRETRAINED CLIP MODEL
# ===========================================
class ImageEncoder(nn.Module):
    def __init__(self, embed_dim):
        super().__init__()
        self.backbone = models.resnet50(weights=None)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, embed_dim)
    def forward(self, x):
        return F.normalize(self.backbone(x), dim=-1)

class TabularEncoder(nn.Module):
    def __init__(self, num_features, embed_dim):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.Linear(512, embed_dim)
        )
    def forward(self, x):
        return F.normalize(self.mlp(x), dim=-1)

class GrapeCLIP(nn.Module):
    def __init__(self, num_features, embed_dim):
        super().__init__()
        self.img_encoder = ImageEncoder(embed_dim)
        self.tab_encoder = TabularEncoder(num_features, embed_dim)
        self.temperature = nn.Parameter(torch.tensor(0.07))

# Initialize and load weights
clip_model = GrapeCLIP(num_features=len(tabular_cols), embed_dim=EMBED_DIM)
clip_model.load_state_dict(torch.load(CLIP_WEIGHTS, map_location="cpu"))
clip_model.to(DEVICE)
clip_model.eval()

# Freeze encoders
for param in clip_model.parameters():
    param.requires_grad = False

# ===========================================
# CLASSIFIER MODEL
# ===========================================
class ProgressionClassifier(nn.Module):
    def __init__(self, clip_model):
        super().__init__()
        self.clip = clip_model
        self.fc = nn.Sequential(
            nn.Linear(EMBED_DIM*2, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 2)
        )

    def forward(self, img, tab):
        with torch.no_grad():
            img_emb = self.clip.img_encoder(img)
            tab_emb = self.clip.tab_encoder(tab)
        x = torch.cat([img_emb, tab_emb], dim=1)
        return self.fc(x)

model = ProgressionClassifier(clip_model).to(DEVICE)

# ===========================================
# LOSS FUNCTION & OPTIMIZER
# ===========================================
criterion = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)


# ===========================================
# TRAINING LOOP WITH METRICS
# ===========================================
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, RocCurveDisplay

train_losses, val_losses, val_accs, val_aucs = [], [], [], []

print(f"🚀 Fine-tuning classifier on {DEVICE}...")

for epoch in range(EPOCHS):
    model.train()
    running_loss = 0
    for imgs, tabs, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}"):
        imgs, tabs, labels = imgs.to(DEVICE), tabs.to(DEVICE), labels.to(DEVICE)
        preds = model(imgs, tabs)
        loss = criterion(preds, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    train_losses.append(running_loss / len(train_loader))

    # Validation
    model.eval()
    y_true, y_pred, y_prob = [], [], []
    val_loss = 0
    with torch.no_grad():
        for imgs, tabs, labels in val_loader:
            imgs, tabs = imgs.to(DEVICE), tabs.to(DEVICE)
            outputs = model(imgs, tabs)
            loss = criterion(outputs, labels.to(DEVICE))
            val_loss += loss.item()
            probs = F.softmax(outputs, dim=1)[:,1]
            preds = torch.argmax(outputs, dim=1)
            y_true.extend(labels.numpy())
            y_pred.extend(preds.cpu().numpy())
            y_prob.extend(probs.cpu().numpy())

    val_losses.append(val_loss / len(val_loader))
    acc = accuracy_score(y_true, y_pred)
    auc = roc_auc_score(y_true, y_prob)
    val_accs.append(acc)
    val_aucs.append(auc)

    print(f"Epoch {epoch+1} | TrainLoss: {train_losses[-1]:.4f} | ValLoss: {val_losses[-1]:.4f} | Acc: {acc:.3f} | AUC: {auc:.3f}")

# ===========================================
# FINAL EVALUATION & VISUALIZATION
# ===========================================
print("\n✅ Training complete! Saving model and generating metrics...")
torch.save(model.state_dict(), os.path.join(BASE_PATH, "grape_progression_classifier.pth"))

# Classification report
print("\n📊 Classification Report:")
print(classification_report(y_true, y_pred, digits=3))

# Confusion matrix
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(4,4))
plt.imshow(cm, cmap='Blues')
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("True")
for i in range(2):
    for j in range(2):
        plt.text(j, i, cm[i, j], ha='center', va='center', color='black')
plt.show()

# ROC Curve
RocCurveDisplay.from_predictions(y_true, y_prob)
plt.title("ROC Curve")
plt.show()

# Training curves
plt.figure(figsize=(8,5))
plt.plot(train_losses, label="Train Loss")
plt.plot(val_losses, label="Val Loss")
plt.legend()
plt.title("Loss Curves")
plt.show()

plt.figure(figsize=(8,5))
plt.plot(val_accs, label="Validation Accuracy")
plt.plot(val_aucs, label="Validation AUC")
plt.legend()
plt.title("Accuracy & AUC Curves")
plt.show()
