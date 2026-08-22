# n_classifier.py
"""
Fine-tune CLIP-based model for GRAPE progression prediction (PLR2 / PLR3 / MD)
Windows-safe version with DataLoader num_workers=0
"""

import os
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms, models

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report, confusion_matrix, RocCurveDisplay
from sklearn.utils.class_weight import compute_class_weight


# ===========================
# CONFIG
# ===========================
BASE_PATH = r"C:\Users\deepa\Desktop\data\Prj-4"
EXCEL_PATH = os.path.join(BASE_PATH, "VF and clinical information.xlsx")
IMAGE_DIR = os.path.join(BASE_PATH, "ROI images\ROI images")
CLIP_WEIGHTS = os.path.join(BASE_PATH, "grape_clip.pth")  # from your CLIP pretrain pass

EPOCHS = 100
BATCH_SIZE = 4
LR = 1e-4
ETA_MIN = 1e-5
EMBED_DIM = 256
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
RANDOM_SEED = 42

LABEL_COL = "PLR3"
MULTIMODAL = True
FINE_TUNE_TABULAR = False

np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)


# ===========================
# DATASET CLASS
# ===========================
class GrapeDataset(Dataset):
    def __init__(self, df, tab_cols=None, transform=None):
        self.df = df.reset_index(drop=True)
        self.tab_cols = tab_cols or []
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(row["img_path"]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        if self.tab_cols:
            tab = torch.tensor(row[self.tab_cols].values.astype(np.float32))
        else:
            tab = torch.tensor([], dtype=torch.float32)
        label = torch.tensor(int(row[LABEL_COL]), dtype=torch.long)
        return img, tab, label


# ===========================
# MODEL CLASSES
# ===========================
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


class ProgressionClassifier(nn.Module):
    def __init__(self, clip_model):
        super().__init__()
        self.clip = clip_model
        self.fc = nn.Sequential(
            nn.Linear(EMBED_DIM * 2 if MULTIMODAL and tabular_cols else EMBED_DIM, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 2)
        )

    def forward(self, img, tab):
        img_emb = self.clip.img_encoder(img)
        if MULTIMODAL and tab is not None and tab.shape[1] != 0:
            tab_emb = self.clip.tab_encoder(tab)
            x = torch.cat([img_emb, tab_emb], dim=1)
        else:
            x = img_emb
        return self.fc(x)


# ===========================
# MAIN SCRIPT
# ===========================
if __name__ == "__main__":

    print("📂 Loading GRAPE data...")
    df = pd.read_excel(EXCEL_PATH, sheet_name="Baseline")

    if df.shape[0] > 0 and df.iloc[0].isnull().sum() > 5:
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

    df.replace(["/", "-", " "], np.nan, inplace=True)
    df[LABEL_COL] = pd.to_numeric(df[LABEL_COL], errors='coerce')
    df = df.dropna(subset=[LABEL_COL]).reset_index(drop=True)
    df[LABEL_COL] = df[LABEL_COL].astype(int)

    df["img_path"] = df["Corresponding CFP"].apply(lambda x: os.path.join(IMAGE_DIR, str(x)))
    df = df[df["img_path"].apply(os.path.exists)].reset_index(drop=True)

    # Tabular preprocessing
    tabular_cols = []
    if MULTIMODAL:
        possible_tab_cols = ["Age", "IOP", "CCT",
                             "RNFL_thickness_mean", "RNFL_thickness_S", "RNFL_thickness_N",
                             "RNFL_thickness_I", "RNFL_thickness_T"]
        tabular_cols = [c for c in possible_tab_cols if c in df.columns]
        for c in tabular_cols:
            df[c] = pd.to_numeric(df[c], errors='coerce')
        df[tabular_cols] = df[tabular_cols].fillna(df[tabular_cols].mean())

    train_df, val_df = train_test_split(df, test_size=0.2, random_state=RANDOM_SEED, stratify=df[LABEL_COL])

    if MULTIMODAL and len(tabular_cols) > 0:
        scaler = StandardScaler()
        train_df[tabular_cols] = scaler.fit_transform(train_df[tabular_cols])
        val_df[tabular_cols] = scaler.transform(val_df[tabular_cols])

    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
    ])
    val_transform = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
    ])

    # Weighted sampler
    classes = np.unique(train_df[LABEL_COL])
    class_weights = compute_class_weight(class_weight='balanced', classes=classes, y=train_df[LABEL_COL].astype(int))
    class_weights_map = {int(c): w for c, w in zip(classes, class_weights)}
    sample_weights = train_df[LABEL_COL].map(lambda y: class_weights_map[int(y)]).values
    sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(train_df), replacement=True)

    train_ds = GrapeDataset(train_df, tabular_cols, transform=train_transform)
    val_ds = GrapeDataset(val_df, tabular_cols, transform=val_transform)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    print(f"Train size: {len(train_ds)}  Val size: {len(val_ds)}  Tabular cols used: {tabular_cols}")

    # Load model
    clip_model = GrapeCLIP(num_features=len(tabular_cols) if tabular_cols else 1, embed_dim=EMBED_DIM)
    state = torch.load(CLIP_WEIGHTS, map_location="cpu")
    try:
        clip_model.load_state_dict(state)
    except Exception:
        clip_model.load_state_dict(state, strict=False)
    clip_model.to(DEVICE)

    for param in clip_model.parameters():
        param.requires_grad = False
    for p in clip_model.img_encoder.backbone.parameters():
        p.requires_grad = True
    if FINE_TUNE_TABULAR:
        for p in clip_model.tab_encoder.parameters():
            p.requires_grad = True

    model = ProgressionClassifier(clip_model).to(DEVICE)

    weight_vec = np.array([class_weights_map.get(0, 1.0), class_weights_map.get(1, 1.0)], dtype=np.float32)
    weight_tensor = torch.tensor(weight_vec, dtype=torch.float32).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=weight_tensor)

    params_to_opt = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(params_to_opt, lr=LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=ETA_MIN)

    # ===========================
    # TRAIN LOOP
    # ===========================
    train_losses, val_losses, val_accs, val_aucs = [], [], [], []

    print("🚀 Starting fine-tuning (CLIP image encoder + classifier head)...")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0
        for imgs, tabs, labels in tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}"):
            imgs = imgs.to(DEVICE)
            tabs = tabs.to(DEVICE) if tabular_cols else None
            labels = labels.to(DEVICE)

            outputs = model(imgs, tabs)
            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * imgs.size(0)

        scheduler.step()
        train_loss = running_loss / len(train_loader.dataset)
        train_losses.append(train_loss)

        # validation
        model.eval()
        all_y, all_pred, all_prob = [], [], []
        val_loss = 0.0
        with torch.no_grad():
            for imgs, tabs, labels in val_loader:
                imgs = imgs.to(DEVICE)
                tabs = tabs.to(DEVICE) if tabular_cols else None
                labels = labels.to(DEVICE)

                outputs = model(imgs, tabs)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * imgs.size(0)

                probs = F.softmax(outputs, dim=1)[:, 1].cpu().numpy()
                preds = torch.argmax(outputs, dim=1).cpu().numpy()
                all_y.extend(labels.cpu().numpy())
                all_pred.extend(preds)
                all_prob.extend(probs)

        val_loss = val_loss / len(val_loader.dataset)
        val_losses.append(val_loss)

        acc = accuracy_score(all_y, all_pred)
        try:
            auc = roc_auc_score(all_y, all_prob)
        except ValueError:
            auc = np.nan

        val_accs.append(acc)
        val_aucs.append(auc)

        print(f"Epoch {epoch} | TrainLoss: {train_loss:.4f} | ValLoss: {val_loss:.4f} | Acc: {acc:.3f} | AUC: {auc:.3f}")

    # ===========================
    # SAVE METRICS
    # ===========================
    print("\n✅ Training finished — saving model and metrics.")
    torch.save(model.state_dict(), os.path.join(BASE_PATH, f"grape_progression_classifier_{LABEL_COL}.pth"))

    print("\n📊 Classification Report:")
    print(classification_report(all_y, all_pred, digits=3, zero_division=0))

    cm = confusion_matrix(all_y, all_pred)
    plt.figure(figsize=(4,4))
    plt.imshow(cm, cmap="Blues")
    plt.title(f"Confusion Matrix ({LABEL_COL})")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, cm[i, j], ha='center', va='center')
    plt.tight_layout()
    cm_path = os.path.join(BASE_PATH, f"confusion_matrix_{LABEL_COL}.png")
    plt.savefig(cm_path)
    plt.close()
    print(f"Saved confusion matrix to {cm_path}")

    # ROC Curve
    try:
        disp = RocCurveDisplay.from_predictions(all_y, all_prob)
        plt.title(f"ROC Curve ({LABEL_COL})")
        roc_path = os.path.join(BASE_PATH, f"roc_curve_{LABEL_COL}.png")
        plt.savefig(roc_path)
        plt.close()
        print(f"Saved ROC curve to {roc_path}")
    except Exception as e:
        print("ROC plot skipped:", e)

    # Loss curve
    plt.figure()
    plt.plot(range(1, len(train_losses)+1), train_losses, label="Train Loss")
    plt.plot(range(1, len(val_losses)+1), val_losses, label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.title("Loss Curves")
    loss_path = os.path.join(BASE_PATH, f"loss_curve_{LABEL_COL}.png")
    plt.savefig(loss_path)
    plt.close()
    print(f"Saved loss curve to {loss_path}")

    # Acc & AUC curves
    plt.figure()
    plt.plot(range(1, len(val_accs)+1), val_accs, label="Val Acc")
    plt.plot(range(1, len(val_aucs)+1), val_aucs, label="Val AUC")
    plt.xlabel("Epoch")
    plt.ylabel("Metric")
    plt.legend()
    plt.title("Val Acc & AUC")
    accauc_path = os.path.join(BASE_PATH, f"acc_auc_curve_{LABEL_COL}.png")
    plt.savefig(accauc_path)
    plt.close()
    print(f"Saved Acc/AUC curve to {accauc_path}")

    print("\nAll done. Models and plots saved in the GRAPE folder.")
