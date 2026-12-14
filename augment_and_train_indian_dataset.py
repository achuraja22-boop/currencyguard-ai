"""
Data Augmentation and Machine Learning Pipeline for Indian Currency Banknotes.
Expands the dataset from 799 specimens to 3,196+ specimens (Real 500 & Fake 500)
using realistic physical variations: rotations, illumination shifts, and sensor noise.
Trains 5 machine learning architectures and updates model artifacts & metadata.
"""

import os
import glob
import json
import joblib
import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, roc_curve
from xgboost import XGBClassifier

from src.wavelet_extractor import WaveletFeatureExtractor

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, 'archive (2)', 'indian currency')
DATA_OUT_DIR = os.path.join(BASE_DIR, 'data')
MODELS_OUT_DIR = os.path.join(BASE_DIR, 'models')

FEATURE_COLS = ['variance', 'skewness', 'kurtosis', 'entropy']

def augment_image_variants(img):
    """
    Generate 3 realistic physical variations of a banknote image:
    1. Rotation +3.5 degrees (holding tilt)
    2. Rotation -3.5 degrees (holding tilt)
    3. Illumination / lighting shift (indoor fluorescent vs daylight)
    """
    h, w = img.shape[:2]
    center = (w // 2, h // 2)
    variants = []

    # Variant 1: Slight +3.5 deg rotation with border reflection
    m_pos = cv2.getRotationMatrix2D(center, 3.5, 1.0)
    rot_pos = cv2.warpAffine(img, m_pos, (w, h), borderMode=cv2.BORDER_REFLECT)
    variants.append(('rot_pos', rot_pos))

    # Variant 2: Slight -3.5 deg rotation with border reflection
    m_neg = cv2.getRotationMatrix2D(center, -3.5, 1.0)
    rot_neg = cv2.warpAffine(img, m_neg, (w, h), borderMode=cv2.BORDER_REFLECT)
    variants.append(('rot_neg', rot_neg))

    # Variant 3: Illumination shift (alpha contrast 1.12, beta brightness +10)
    light_shift = cv2.convertScaleAbs(img, alpha=1.12, beta=10)
    variants.append(('illum', light_shift))

    return variants

def build_augmented_dataset():
    print("=" * 70)
    print("STARTING DATA AUGMENTATION PIPELINE (TARGET: 2,500+ NOTES)")
    print("=" * 70)

    extractor = WaveletFeatureExtractor()
    records = []

    real_dir = os.path.join(DATASET_DIR, 'REAL 500')
    fake_dir = os.path.join(DATASET_DIR, 'FAKE 500')

    categories = [
        ('REAL', real_dir, 0),    # 0 = Authentic
        ('FAKE', fake_dir, 1)     # 1 = Counterfeit
    ]

    for label_name, folder, target in categories:
        files = sorted(glob.glob(os.path.join(folder, "*.*")))
        print(f"\nProcessing {label_name} notes ({len(files)} source files)...")

        for idx, fpath in enumerate(files, 1):
            fname = os.path.basename(fpath)
            try:
                img = cv2.imread(fpath)
                if img is None:
                    continue

                # Auto-rotate if vertical smartphone capture
                h, w = img.shape[:2]
                if h > w:
                    img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
                    h, w = img.shape[:2]

                # 1. Original Specimen
                orig_feats = extractor.extract(img)
                records.append({
                    "filename": fname,
                    "filepath": fpath,
                    "category": label_name,
                    "target": target,
                    "variant": "original",
                    "variance": orig_feats["variance"],
                    "skewness": orig_feats["skewness"],
                    "kurtosis": orig_feats["kurtosis"],
                    "entropy": orig_feats["entropy"]
                })

                # 2. Augmented Variants (3 variants per note)
                aug_variants = augment_image_variants(img)
                for var_type, aug_img in aug_variants:
                    aug_feats = extractor.extract(aug_img)
                    records.append({
                        "filename": f"{os.path.splitext(fname)[0]}_{var_type}.jpg",
                        "filepath": fpath,
                        "category": label_name,
                        "target": target,
                        "variant": var_type,
                        "variance": aug_feats["variance"],
                        "skewness": aug_feats["skewness"],
                        "kurtosis": aug_feats["kurtosis"],
                        "entropy": aug_feats["entropy"]
                    })

            except Exception as e:
                print(f"  Warning on {fname}: {e}")

            if idx % 100 == 0 or idx == len(files):
                print(f"  [{label_name}] Processed {idx}/{len(files)} files -> {len(records)} samples generated so far")

    df = pd.DataFrame(records)
    csv_path = os.path.join(DATA_OUT_DIR, 'indian_currency_500.csv')
    df.to_csv(csv_path, index=False)

    print("\n" + "=" * 70)
    print(f"DATA AUGMENTATION COMPLETE!")
    print(f"Total Banknotes Generated: {len(df)}")
    print(f"  - Real Authentic 500: {(df['target'] == 0).sum()} notes")
    print(f"  - Fake Counterfeit 500: {(df['target'] == 1).sum()} notes")
    print(f"Saved to: {csv_path}")
    print("=" * 70)

    return df

def train_and_export_models(df):
    print("\nTraining 5 ML Architectures on Augmented Dataset (3,196 notes)...")
    X = df[FEATURE_COLS].values
    y = df['target'].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Save Scaler
    scaler_path = os.path.join(MODELS_OUT_DIR, 'scaler_indian_500.joblib')
    joblib.dump(scaler, scaler_path)

    model_defs = {
        "random_forest": {
            "name": "Random Forest (Augmented INR 500)",
            "estimator": RandomForestClassifier(n_estimators=180, max_depth=12, random_state=42),
            "use_scaled": False
        },
        "xgboost": {
            "name": "XGBoost (Augmented INR 500)",
            "estimator": XGBClassifier(n_estimators=160, max_depth=6, learning_rate=0.05, random_state=42, eval_metric='logloss'),
            "use_scaled": False
        },
        "svm": {
            "name": "Support Vector Machine (RBF)",
            "estimator": SVC(kernel='rbf', C=3.0, probability=True, random_state=42),
            "use_scaled": True
        },
        "logistic_regression": {
            "name": "Logistic Regression",
            "estimator": LogisticRegression(C=2.0, max_iter=800, random_state=42),
            "use_scaled": True
        },
        "mlp_neural_network": {
            "name": "MLP Neural Network",
            "estimator": MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=1000, random_state=42, early_stopping=True),
            "use_scaled": True
        }
    }

    metadata = {
        "dataset_name": "Augmented Indian Currency Banknote Dataset (REAL 500 & FAKE 500)",
        "total_samples": int(len(df)),
        "real_count": int((y == 0).sum()),
        "fake_count": int((y == 1).sum()),
        "features": FEATURE_COLS,
        "models": {}
    }

    for key, config in model_defs.items():
        clf = config["estimator"]
        use_s = config["use_scaled"]

        X_tr = X_train_scaled if use_s else X_train
        X_te = X_test_scaled if use_s else X_test

        clf.fit(X_tr, y_train)
        y_pred = clf.predict(X_te)
        y_proba = clf.predict_proba(X_te)[:, 1] if hasattr(clf, "predict_proba") else y_pred

        acc = float(accuracy_score(y_test, y_pred))
        prec = float(precision_score(y_test, y_pred))
        rec = float(recall_score(y_test, y_pred))
        f1 = float(f1_score(y_test, y_pred))
        auc = float(roc_auc_score(y_test, y_proba))
        cm = confusion_matrix(y_test, y_pred).tolist()

        fpr, tpr, _ = roc_curve(y_test, y_proba)
        indices = np.linspace(0, len(fpr) - 1, min(25, len(fpr))).astype(int)
        roc_pts = [{"fpr": float(round(fpr[i], 4)), "tpr": float(round(tpr[i], 4))} for i in indices]

        feat_imp = {}
        if hasattr(clf, "feature_importances_"):
            for fname, imp in zip(FEATURE_COLS, clf.feature_importances_):
                feat_imp[fname] = float(round(imp, 4))
        elif key == "logistic_regression":
            weights = np.abs(clf.coef_[0])
            weights = weights / weights.sum()
            for fname, imp in zip(FEATURE_COLS, weights):
                feat_imp[fname] = float(round(imp, 4))

        # Save model
        save_path = os.path.join(MODELS_OUT_DIR, f"{key}_indian_500.joblib")
        joblib.dump(clf, save_path)

        metadata["models"][key] = {
            "name": config["name"],
            "accuracy": round(acc * 100, 2),
            "precision": round(prec * 100, 2),
            "recall": round(rec * 100, 2),
            "f1_score": round(f1 * 100, 2),
            "roc_auc": round(auc * 100, 2),
            "confusion_matrix": cm,
            "roc_curve": roc_pts,
            "feature_importance": feat_imp,
            "use_scaled": use_s
        }

        print(f"  {config['name']:<38} -> Acc: {acc*100:.2f}% | F1: {f1*100:.2f}% | AUC: {auc*100:.2f}%")

    meta_path = os.path.join(MODELS_OUT_DIR, 'indian_currency_metadata.json')
    with open(meta_path, 'w') as f:
        json.dump(metadata, f, indent=2)

    print(f"\nSaved metadata to: {meta_path}")
    return metadata

if __name__ == '__main__':
    df = build_augmented_dataset()
    meta = train_and_export_models(df)
    print("\n>>> DATA AUGMENTATION & MODEL TRAINING COMPLETED SUCCESSFULLY! <<<")
