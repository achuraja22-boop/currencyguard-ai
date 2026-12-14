"""
Multi-Denomination Training Pipeline for Indian Currency Banknotes.
Dataset: C:\\Users\\ashwi\\Downloads\\archive (1)\\data\\data
Covers ALL 7 Indian Denominations: ₹10, ₹20, ₹50, ₹100, ₹200, ₹500, ₹2000
Total physical banknotes: 7,442 (4,937 Genuine, 2,505 Counterfeit).
Extracts 2D DWT Wavelet Statistics, trains 5 ML Ensemble Architectures,
and generates curated test specimens and metadata for the web application.
"""

import os
import sys
import glob
import json
import time
import shutil
import joblib

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import cv2
import numpy as np
import pandas as pd
from concurrent.futures import ThreadPoolExecutor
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
DATASET_DIR = r"C:\Users\ashwi\Downloads\archive (1)\data\data"
DATA_OUT_DIR = os.path.join(BASE_DIR, 'data')
MODELS_OUT_DIR = os.path.join(BASE_DIR, 'models')
SAMPLES_OUT_DIR = os.path.join(BASE_DIR, 'static', 'samples', 'all_denominations')

os.makedirs(DATA_OUT_DIR, exist_ok=True)
os.makedirs(MODELS_OUT_DIR, exist_ok=True)
os.makedirs(SAMPLES_OUT_DIR, exist_ok=True)

DENOMINATIONS = ['10', '20', '50', '100', '200', '500', '2000']
FEATURE_COLS = ['variance', 'skewness', 'kurtosis', 'entropy']

def process_single_image(args):
    filepath, denom, target = args
    try:
        img = cv2.imread(filepath)
        if img is None:
            return None
        extractor = WaveletFeatureExtractor()
        feat = extractor.extract(img)
        fname = os.path.basename(filepath)
        return {
            'variance': feat['variance'],
            'skewness': feat['skewness'],
            'kurtosis': feat['kurtosis'],
            'entropy': feat['entropy'],
            'raw_variance': feat['raw_variance'],
            'raw_skewness': feat['raw_skewness'],
            'raw_kurtosis': feat['raw_kurtosis'],
            'shannon_entropy': feat['shannon_entropy'],
            'denomination': str(denom),
            'target': target,
            'label': 'Authentic' if target == 0 else 'Counterfeit',
            'filename': fname,
            'filepath': filepath
        }
    except Exception as e:
        return None

def extract_or_load_dataset(force_recompute=False):
    csv_path = os.path.join(DATA_OUT_DIR, 'indian_currency_all_denominations.csv')
    if os.path.exists(csv_path) and not force_recompute:
        print(f"[1/4] Loading cached features from {csv_path}...")
        df = pd.read_csv(csv_path)
        print(f"      Loaded {len(df)} banknotes -> Real: {(df['target'] == 0).sum()}, Fake: {(df['target'] == 1).sum()}")
        return df

    print(f"[1/4] Scanning all 7 denominations across {DATASET_DIR}...")
    tasks = []
    
    for cat, target in [('real', 0), ('fake', 1)]:
        for denom in DENOMINATIONS:
            folder = os.path.join(DATASET_DIR, cat, denom)
            if not os.path.exists(folder):
                continue
            files = [f for f in glob.glob(os.path.join(folder, "*.*")) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            print(f"      -> {cat.upper()} INR {denom:>4s}: {len(files)} notes found")
            for f in files:
                tasks.append((f, denom, target))

    print(f"      Total physical banknotes to extract: {len(tasks)}")
    t0 = time.time()
    records = []
    
    with ThreadPoolExecutor(max_workers=8) as executor:
        for res in executor.map(process_single_image, tasks):
            if res is not None:
                records.append(res)
                
    elapsed = time.time() - t0
    print(f"      Extracted features for {len(records)} banknotes in {elapsed:.1f}s ({len(records)/elapsed:.1f} notes/sec)")
    
    df = pd.DataFrame(records)
    df.to_csv(csv_path, index=False)
    print(f"      Saved consolidated features to {csv_path}")
    return df

def export_curated_specimens():
    """Selects 2 authentic and 2 counterfeit notes per denomination as test specimens."""
    print("[2/4] Curating test specimen specimens for UI testing...")
    curated_list = []
    
    for denom in DENOMINATIONS:
        # Authentic
        real_folder = os.path.join(DATASET_DIR, 'real', denom)
        if os.path.exists(real_folder):
            real_files = sorted(glob.glob(os.path.join(real_folder, "*.*")))
            for idx, src_file in enumerate(real_files[:2]):
                dest_name = f"specimen_inr_{denom}_real_{idx+1}.jpg"
                dest_path = os.path.join(SAMPLES_OUT_DIR, dest_name)
                try:
                    shutil.copy2(src_file, dest_path)
                    curated_list.append({
                        "id": f"{denom}_real_{idx+1}",
                        "name": f"₹{denom} Banknote — Genuine Specimen {idx+1}",
                        "denomination": str(denom),
                        "is_authentic": True,
                        "filename": f"all_denominations/{dest_name}",
                        "url": f"/static/samples/all_denominations/{dest_name}",
                        "badge": "Genuine",
                        "description": f"Official Reserve Bank of India ₹{denom} banknote from dataset (archive 1)."
                    })
                except Exception as e:
                    print(f"      Error copying {src_file}: {e}")

        # Counterfeit
        fake_folder = os.path.join(DATASET_DIR, 'fake', denom)
        if os.path.exists(fake_folder):
            fake_files = sorted(glob.glob(os.path.join(fake_folder, "*.*")))
            for idx, src_file in enumerate(fake_files[:2]):
                dest_name = f"specimen_inr_{denom}_fake_{idx+1}.jpg"
                dest_path = os.path.join(SAMPLES_OUT_DIR, dest_name)
                try:
                    shutil.copy2(src_file, dest_path)
                    curated_list.append({
                        "id": f"{denom}_fake_{idx+1}",
                        "name": f"₹{denom} Banknote — Counterfeit Specimen {idx+1}",
                        "denomination": str(denom),
                        "is_authentic": False,
                        "filename": f"all_denominations/{dest_name}",
                        "url": f"/static/samples/all_denominations/{dest_name}",
                        "badge": "Counterfeit",
                        "description": f"Forged/counterfeit ₹{denom} banknote sample with anomalous wavelet patterns."
                    })
                except Exception as e:
                    print(f"      Error copying {src_file}: {e}")

    samples_json = os.path.join(SAMPLES_OUT_DIR, 'curated_specimens.json')
    with open(samples_json, 'w') as f:
        json.dump(curated_list, f, indent=2)
    print(f"      Exported {len(curated_list)} multi-denomination specimens to {SAMPLES_OUT_DIR}")
    return curated_list

def train_and_evaluate_models(df):
    print("[3/4] Training and evaluating 5 ML Architectures on all 7,442 Indian banknotes...")
    X = df[FEATURE_COLS].values
    y = df['target'].values
    denoms = df['denomination'].values
    
    # Stratified 80/20 train/test split
    X_train, X_test, y_train, y_test, d_train, d_test = train_test_split(
        X, y, denoms, test_size=0.20, random_state=42, stratify=y
    )
    
    print(f"      Training set: {len(y_train)} banknotes (Real: {(y_train == 0).sum()}, Fake: {(y_train == 1).sum()})")
    print(f"      Test holdout: {len(y_test)} banknotes (Real: {(y_test == 0).sum()}, Fake: {(y_test == 1).sum()})")
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    model_configs = {
        "random_forest": {
            "name": "Random Forest Classifier",
            "estimator": RandomForestClassifier(n_estimators=150, max_depth=12, random_state=42),
            "use_scaled": False
        },
        "xgboost": {
            "name": "XGBoost Classifier",
            "estimator": XGBClassifier(n_estimators=120, max_depth=5, learning_rate=0.08, random_state=42, eval_metric='logloss'),
            "use_scaled": False
        },
        "svm": {
            "name": "Support Vector Machine (RBF Kernel)",
            "estimator": SVC(kernel='rbf', C=2.5, probability=True, random_state=42),
            "use_scaled": True
        },
        "mlp_neural_network": {
            "name": "Multi-Layer Perceptron (MLP)",
            "estimator": MLPClassifier(hidden_layer_sizes=(100, 50), max_iter=500, random_state=42, early_stopping=True),
            "use_scaled": True
        },
        "logistic_regression": {
            "name": "Logistic Regression",
            "estimator": LogisticRegression(max_iter=1000, random_state=42),
            "use_scaled": True
        }
    }
    
    results = {
        "dataset_name": "Indian Currency Banknote Dataset (All 7 Denominations: ₹10 - ₹2000)",
        "source": "archive (1) - 7,442 physical banknotes across all RBI denominations",
        "total_samples": int(len(df)),
        "real_count": int((y == 0).sum()),
        "fake_count": int((y == 1).sum()),
        "denominations_breakdown": {
            str(d): {
                "total": int((df['denomination'] == str(d)).sum()),
                "real": int(((df['denomination'] == str(d)) & (df['target'] == 0)).sum()),
                "fake": int(((df['denomination'] == str(d)) & (df['target'] == 1)).sum())
            }
            for d in DENOMINATIONS
        },
        "feature_names": FEATURE_COLS,
        "models": {}
    }
    
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    for key, cfg in model_configs.items():
        name = cfg["name"]
        clf = cfg["estimator"]
        use_scaled = cfg["use_scaled"]
        
        X_tr = X_train_scaled if use_scaled else X_train
        X_te = X_test_scaled if use_scaled else X_test
        
        print(f"      -> Training {name}...")
        clf.fit(X_tr, y_train)
        
        # Test predictions
        y_pred = clf.predict(X_te)
        y_prob = clf.predict_proba(X_te)[:, 1] if hasattr(clf, "predict_proba") else y_pred
        
        acc = float(accuracy_score(y_test, y_pred))
        prec = float(precision_score(y_test, y_pred, zero_division=0))
        rec = float(recall_score(y_test, y_pred, zero_division=0))
        f1 = float(f1_score(y_test, y_pred, zero_division=0))
        try:
            auc = float(roc_auc_score(y_test, y_prob))
        except Exception:
            auc = acc
            
        cv_scores = cross_val_score(clf, X_tr, y_train, cv=cv, scoring='accuracy')
        cm = confusion_matrix(y_test, y_pred).tolist()
        
        # Per-denomination accuracy breakdown on test set
        per_denom_acc = {}
        for d in DENOMINATIONS:
            mask = (d_test == str(d))
            if mask.sum() > 0:
                d_acc = accuracy_score(y_test[mask], y_pred[mask])
                per_denom_acc[str(d)] = round(float(d_acc) * 100, 2)
                
        # ROC points for visualization
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        step = max(1, len(fpr) // 25)
        roc_points = [{"fpr": round(float(f), 4), "tpr": round(float(t), 4)} for f, t in zip(fpr[::step], tpr[::step])]
        
        # Feature importance
        feature_imp = {}
        if hasattr(clf, "feature_importances_"):
            for fname, imp in zip(FEATURE_COLS, clf.feature_importances_):
                feature_imp[fname] = round(float(imp), 4)
        elif key == "logistic_regression":
            weights = np.abs(clf.coef_[0])
            weights = weights / weights.sum()
            for fname, imp in zip(FEATURE_COLS, weights):
                feature_imp[fname] = round(float(imp), 4)
                
        results["models"][key] = {
            "name": name,
            "accuracy": round(acc * 100, 2),
            "precision": round(prec * 100, 2),
            "recall": round(rec * 100, 2),
            "f1_score": round(f1 * 100, 2),
            "roc_auc": round(auc * 100, 2),
            "cv_accuracy_mean": round(float(cv_scores.mean()) * 100, 2),
            "cv_accuracy_std": round(float(cv_scores.std()) * 100, 2),
            "confusion_matrix": cm,
            "roc_curve": roc_points,
            "feature_importance": feature_imp,
            "per_denomination_accuracy": per_denom_acc,
            "use_scaled": use_scaled
        }
        
        print(f"         Accuracy: {acc*100:.2f}% | Precision: {prec*100:.2f}% | Recall: {rec*100:.2f}% | ROC-AUC: {auc*100:.2f}%")
        
        # Save model artifacts (both _indian_500 for backward compatibility and general)
        joblib.dump(clf, os.path.join(MODELS_OUT_DIR, f"{key}_indian_500.joblib"))
        joblib.dump(clf, os.path.join(MODELS_OUT_DIR, f"{key}.pkl"))
        
    joblib.dump(scaler, os.path.join(MODELS_OUT_DIR, "scaler_indian_500.joblib"))
    joblib.dump(scaler, os.path.join(MODELS_OUT_DIR, "scaler.pkl"))
    
    meta_path = os.path.join(MODELS_OUT_DIR, "indian_currency_metadata.json")
    with open(meta_path, 'w') as f:
        json.dump(results, f, indent=2)
        
    # Also update model_metadata.json
    with open(os.path.join(MODELS_OUT_DIR, "model_metadata.json"), 'w') as f:
        json.dump(results, f, indent=2)
        
    print(f"[4/4] Successfully saved all models, scaler, and metadata to {MODELS_OUT_DIR}")
    return results

if __name__ == '__main__':
    print("=====================================================================")
    print("  CurrencyGuard AI - Indian Multi-Denomination Training Pipeline")
    print("  Source: C:\\Users\\ashwi\\Downloads\\archive (1)\\data\\data")
    print("=====================================================================\n")
    df = extract_or_load_dataset(force_recompute=True)
    export_curated_specimens()
    train_and_evaluate_models(df)
    print("\n>>> ALL TRAINING & EXPORT TASKS FINISHED SUCCESSFULLY! <<<")
