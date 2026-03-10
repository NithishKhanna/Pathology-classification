# ==============================
# 1️⃣ Mount Google Drive
# ==============================
from google.colab import drive
drive.mount('/content/drive')

# ==============================
# 2️⃣ Copy Dataset to Local Runtime (Faster)
# ==============================
!cp -r /content/drive/MyDrive/IMAGES /content/

# ==============================
# 3️⃣ Install Required Libraries
# ==============================
!pip install timm scikit-learn -q

# ==============================
# 4️⃣ Import Libraries
# ==============================
import os
import torch
import timm
import numpy as np
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, classification_report, roc_curve
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# ==============================
# 5️⃣ Load Dataset
# ==============================
dataset_path = "/content/IMAGES"

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

dataset = datasets.ImageFolder(dataset_path, transform=transform)
loader = DataLoader(dataset, batch_size=16, shuffle=False)

print("Classes:", dataset.classes)
print("Total Images:", len(dataset))

# ==============================
# 6️⃣ Load Swin Transformer as Feature Extractor
# ==============================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = timm.create_model('swin_tiny_patch4_window7_224', pretrained=True)
model.head = nn.Identity()
model = model.to(device)
model.eval()

print("Swin Feature Extractor Ready")

# ==============================
# 7️⃣ Extract Features
# ==============================
features = []
labels = []

with torch.no_grad():
    for images, target in loader:
        images = images.to(device)
        output = model(images)
        features.append(output.cpu().numpy())
        labels.append(target.numpy())

features = np.concatenate(features)
labels = np.concatenate(labels)

print("Raw Feature Shape:", features.shape)

# Flatten if needed
if len(features.shape) > 2:
    features = features.reshape(features.shape[0], -1)

print("Final Feature Shape:", features.shape)

# ==============================
# 8️⃣ Binary Risk Grouping
# Mild + M-Mo = Low Risk (0)
# Moderate + Severe = High Risk (1)
# ==============================
X = features
y_binary = np.where(labels <= 1, 0, 1)

# ==============================
# 9️⃣ 5-Fold Stratified CV + ROC Optimization
# ==============================
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

accuracies = []
kappas = []
all_preds = []
all_true = []

fold = 1

for train_idx, test_idx in skf.split(X, y_binary):
    print(f"\n===== Fold {fold} =====")
    
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y_binary[train_idx], y_binary[test_idx]
    
    model_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('svm', SVC(
            kernel='linear',
            C=1,
            class_weight='balanced',
            probability=True
        ))
    ])
    
    model_pipeline.fit(X_train, y_train)
    
    probs = model_pipeline.predict_proba(X_test)[:, 1]
    
    # ROC-based optimal threshold (Youden Index)
    fpr, tpr, thresholds = roc_curve(y_test, probs)
    youden_index = tpr - fpr
    best_threshold = thresholds[np.argmax(youden_index)]
    
    y_pred = (probs >= best_threshold).astype(int)
    
    acc = accuracy_score(y_test, y_pred)
    kappa = cohen_kappa_score(y_test, y_pred)
    
    print("Best Threshold:", round(best_threshold, 3))
    print("Accuracy:", round(acc, 4))
    print("Kappa:", round(kappa, 4))
    
    accuracies.append(acc)
    kappas.append(kappa)
    all_preds.extend(y_pred)
    all_true.extend(y_test)
    
    fold += 1

# ==============================
# 🔟 Final Aggregated Results
# ==============================
print("\n========= ROC-OPTIMIZED RESULTS =========")
print("Mean Accuracy:", round(np.mean(accuracies), 4))
print("Std Accuracy :", round(np.std(accuracies), 4))
print("Mean Kappa   :", round(np.mean(kappas), 4))

cm = confusion_matrix(all_true, all_preds)

print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")
print(classification_report(
    all_true,
    all_preds,
    target_names=["Low Risk", "High Risk"]
))
