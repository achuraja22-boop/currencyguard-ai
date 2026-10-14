"""
Deep Learning Currency Denomination Classifier.
Trained on user dataset: C:\\Users\\ashwi\\Downloads\\archive\\Datasets
Uses pre-trained MobileNetV3 feature extraction + trained classifier across all 11 classes.
"""

import os
import glob
import json
import joblib
import numpy as np
import torch
import torchvision.transforms as transforms
from torchvision import models
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Image Preprocessing Transform
transform_pipeline = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def get_feature_extractor():
    """Returns MobileNetV3 feature extractor without top classification layer."""
    mobilenet = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
    mobilenet.classifier = torch.nn.Identity()  # Outputs 576-dim feature vectors
    mobilenet.eval()
    mobilenet.to(DEVICE)
    return mobilenet

def extract_features_from_image(img_pil, model):
    """Extracts 576-dim feature vector from a PIL Image."""
    # Ensure horizontal orientation if portrait
    if img_pil.height > img_pil.width:
        img_pil = img_pil.rotate(270, expand=True)
        
    img_tensor = transform_pipeline(img_pil).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        feat = model(img_tensor).cpu().numpy().flatten()
    return feat

def train_denomination_classifier(dataset_dir=r'C:\Users\ashwi\Downloads\archive\Datasets', max_samples_per_class=70):
    print(f"Loading dataset from: {dataset_dir}")
    classes = sorted([d for d in os.listdir(dataset_dir) if os.path.isdir(os.path.join(dataset_dir, d))])
    print(f"Detected {len(classes)} classes: {classes}")

    feature_extractor = get_feature_extractor()

    X = []
    y = []
    class_to_idx = {cls_name: idx for idx, cls_name in enumerate(classes)}

    print(f"Extracting MobileNetV3 deep features (up to {max_samples_per_class} per class)...")
    for cls_name in classes:
        cls_dir = os.path.join(dataset_dir, cls_name)
        img_files = glob.glob(os.path.join(cls_dir, "*.jpg")) + glob.glob(os.path.join(cls_dir, "*.png"))
        sampled_files = img_files[:max_samples_per_class]

        for p in sampled_files:
            try:
                with Image.open(p) as img:
                    img_rgb = img.convert('RGB')
                    feat = extract_features_from_image(img_rgb, feature_extractor)
                    X.append(feat)
                    y.append(class_to_idx[cls_name])
            except Exception as e:
                pass

        print(f"  Processed {cls_name:18}: {len(sampled_files)} images")

    X = np.array(X)
    y = np.array(y)
    print(f"\nTotal extracted feature matrix: {X.shape}, labels: {y.shape}")

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)

    print("Training classifier head...")
    clf = LogisticRegression(C=1.0, max_iter=800, random_state=42)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    acc = float(accuracy_score(y_test, y_pred))
    print(f"\nTest Set Classification Accuracy: {acc * 100:.2f}%\n")

    base_dir = os.path.dirname(os.path.abspath(__file__))
    models_dir = os.path.join(base_dir, 'models')
    os.makedirs(models_dir, exist_ok=True)

    # Save artifacts
    model_path = os.path.join(models_dir, 'deep_denomination_classifier.pkl')
    meta_path = os.path.join(models_dir, 'deep_denomination_metadata.json')

    joblib.dump(clf, model_path)
    
    metadata = {
        "classes": classes,
        "class_to_idx": class_to_idx,
        "test_accuracy": round(acc * 100, 2),
        "total_samples": int(len(X)),
        "feature_dim": 576,
        "backbone": "mobilenet_v3_small"
    }

    with open(meta_path, 'w') as f:
        json.dump(metadata, f, indent=2)

    print(f"Deep denomination classifier saved to: {model_path}")
    print(f"Metadata saved to: {meta_path}")

    return metadata

if __name__ == '__main__':
    train_denomination_classifier()
