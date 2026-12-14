"""
Process and Train Machine Learning Models on Indian Currency Dataset (REAL 500 & FAKE 500).
Location: 'archive (2)/indian currency'
Extracts 2D DWT Wavelet statistics + Computer Vision features across all 801 notes,
trains 5 ML architectures, and exports curated specimens for the web application.
"""

import os
import glob
import json
import joblib
import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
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
SAMPLES_OUT_DIR = os.path.join(BASE_DIR, 'static', 'samples', 'indian_500_dataset')

os.makedirs(DATA_OUT_DIR, exist_ok=True)
os.makedirs(MODELS_OUT_DIR, exist_ok=True)
os.makedirs(SAMPLES_OUT_DIR, exist_ok=True)

FEATURE_COLS = ['variance', 'skewness', 'kurtosis', 'entropy']

def get_or_extract_dataset():
    csv_path = os.path.join(DATA_OUT_DIR, 'indian_currency_500.csv')
    if os.path.exists(csv_path):
        print(f"Loading existing features from {csv_path}...")
        df = pd.read_csv(csv_path)
        print(f"Loaded {len(df)} banknotes -> Real: {(df['target'] == 0).sum()}, Fake: {(df['target'] == 1).sum()}")
        return df

    extractor = WaveletFeatureExtractor()
    records = []
    
    real_dir = os.path.join(DATASET_DIR, 'REAL 500')
    fake_dir = os.path.join(DATASET_DIR, 'FAKE 500')
    
    categories = [
        ('REAL', real_dir, 0),    # 0 = Authentic
        ('FAKE', fake_dir, 1)     # 1 = Counterfeit
    ]
    
    print("Extracting features from 801 Indian Banknotes...")
    for label_name, folder, target in categories:
        files = sorted(glob.glob(os.path.join(folder, "*.*")))
        print(f"  -> Processing {label_name} ({len(files)} files)...")
        
        for fpath in files:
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
                    
                w_feats = extractor.extract(img)
                
                # Additional print sharpness
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
                
                records.append({
                    "filename": fname,
                    "filepath": fpath,
                    "category": label_name,
                    "target": target,
                    "variance": w_feats["variance"],
                    "skewness": w_feats["skewness"],
                    "kurtosis": w_feats["kurtosis"],
                    "entropy": w_feats["entropy"],
                    "raw_variance": w_feats["raw_variance"],
                    "raw_skewness": w_feats["raw_skewness"],
                    "raw_kurtosis": w_feats["raw_kurtosis"],
                    "shannon_entropy": w_feats["shannon_entropy"],
                    "sharpness": lap_var,
                    "aspect_ratio": round(w / float(h), 3) if h > 0 else 2.0
                })
            except Exception as e:
                print(f"Skipping {fname}: {e}")
                
    df = pd.DataFrame(records)
    df.to_csv(csv_path, index=False)
    print(f"Extracted {len(df)} banknotes -> saved to {csv_path}")
    print(f"  Real authentic: {(df['target'] == 0).sum()} | Fake counterfeit: {(df['target'] == 1).sum()}")
    return df

def train_indian_currency_models(df):
    print("\nTraining 5 Machine Learning Architectures on Indian Currency INR 500 Dataset...")
    X = df[FEATURE_COLS].values
    y = df['target'].values
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Save Indian Currency Scaler
    scaler_path = os.path.join(MODELS_OUT_DIR, 'scaler_indian_500.joblib')
    joblib.dump(scaler, scaler_path)
    
    model_defs = {
        "random_forest": {
            "name": "Random Forest (Indian INR 500)",
            "estimator": RandomForestClassifier(n_estimators=140, max_depth=10, random_state=42),
            "use_scaled": False
        },
        "xgboost": {
            "name": "XGBoost (Indian INR 500)",
            "estimator": XGBClassifier(n_estimators=120, max_depth=5, learning_rate=0.06, random_state=42, eval_metric='logloss'),
            "use_scaled": False
        },
        "svm": {
            "name": "Support Vector Machine (RBF)",
            "estimator": SVC(kernel='rbf', C=2.5, probability=True, random_state=42),
            "use_scaled": True
        },
        "logistic_regression": {
            "name": "Logistic Regression",
            "estimator": LogisticRegression(C=1.5, max_iter=600, random_state=42),
            "use_scaled": True
        },
        "mlp_neural_network": {
            "name": "MLP Neural Network",
            "estimator": MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=800, random_state=42, early_stopping=True),
            "use_scaled": True
        }
    }
    
    metadata = {
        "dataset_name": "Indian Currency Banknote Dataset (REAL 500 & FAKE 500)",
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
                
        # Save model artifact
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
        
        print(f"  {config['name']:<35} -> Acc: {acc*100:.2f}% | F1: {f1*100:.2f}% | AUC: {auc*100:.2f}%")
        
    meta_path = os.path.join(MODELS_OUT_DIR, 'indian_currency_metadata.json')
    with open(meta_path, 'w') as f:
        json.dump(metadata, f, indent=2)
        
    print(f"\nMetadata saved to {meta_path}")
    return metadata

def curate_samples_for_app(df):
    """Select top un-augmented real photos and fake notes and export to static/samples/."""
    print("\nCurating high-resolution sample specimens for web application...")
    
    clean_reals = df[(df['target'] == 0) & (~df['filename'].str.contains('_aug'))]
    clean_fakes = df[(df['target'] == 1) & (~df['filename'].str.contains('_aug'))]
    
    sample_picks = []
    
    # 4 Authentic Real 500 notes
    for i, (_, row) in enumerate(clean_reals.head(4).iterrows(), 1):
        sample_picks.append({
            "src": row["filepath"],
            "target_fname": f"indian_real_500_{i}.jpg",
            "name": f"INR 500 Real Note #{i} (Indian Dataset)",
            "denomination": "500",
            "is_authentic": True,
            "badge": "Genuine 500",
            "desc": f"Genuine Indian 500 Rupee camera specimen from dataset ({row['filename']})."
        })
        
    # 4 Counterfeit Fake 500 notes
    for i, (_, row) in enumerate(clean_fakes.head(4).iterrows(), 1):
        sample_picks.append({
            "src": row["filepath"],
            "target_fname": f"indian_fake_500_{i}.jpg",
            "name": f"INR 500 Fake Note #{i} (Indian Dataset)",
            "denomination": "500",
            "is_authentic": False,
            "badge": "Counterfeit 500",
            "desc": f"Counterfeit Indian 500 Rupee specimen from dataset ({row['filename']})."
        })
        
    curated_list = []
    for s in sample_picks:
        img = cv2.imread(s["src"])
        if img is None:
            continue
        h, w = img.shape[:2]
        if h > w:
            img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
            h, w = img.shape[:2]
            
        if max(h, w) > 1200:
            scale = 1200.0 / max(h, w)
            img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
            
        dest_path = os.path.join(SAMPLES_OUT_DIR, s["target_fname"])
        cv2.imwrite(dest_path, img)
        
        curated_list.append({
            "id": s["target_fname"].replace('.jpg', ''),
            "name": s["name"],
            "denomination": s["denomination"],
            "is_authentic": s["is_authentic"],
            "filename": f"indian_500_dataset/{s['target_fname']}",
            "url": f"/static/samples/indian_500_dataset/{s['target_fname']}",
            "badge": s["badge"],
            "description": s["desc"]
        })
        
    print(f"Exported {len(curated_list)} curated specimens to {SAMPLES_OUT_DIR}")
    
    # Save JSON index
    idx_path = os.path.join(SAMPLES_OUT_DIR, 'samples_index.json')
    with open(idx_path, 'w') as f:
        json.dump(curated_list, f, indent=2)
        
    return curated_list

if __name__ == '__main__':
    df = get_or_extract_dataset()
    meta = train_indian_currency_models(df)
    curate_samples_for_app(df)
    print("\n>>> ALL INDIAN CURRENCY DATASET WORKFLOWS COMPLETED SUCCESSFULLY! <<<")
