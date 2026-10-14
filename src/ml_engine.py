"""
Machine Learning Engine for Banknote Authentication.
Trains, evaluates, and serves predictions for 5 ML architectures:
Random Forest, XGBoost, Support Vector Machine, Logistic Regression, and MLP Neural Network.
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve
)
from xgboost import XGBClassifier

FEATURE_NAMES = ['variance', 'skewness', 'kurtosis', 'entropy']

class BanknoteMLEngine:
    """Handles training, persistence, and inference for banknote ML classifiers."""

    def __init__(self, models_dir=None):
        if models_dir is None:
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            self.models_dir = os.path.join(base_dir, 'models')
        else:
            self.models_dir = models_dir
            
        os.makedirs(self.models_dir, exist_ok=True)
        
        self.scaler = None
        self.models = {}
        self.metadata = {}
        self.is_loaded = False

    def train_and_save(self, data_path, random_state=42):
        """Train all 5 models on the UCI Banknote dataset and save to disk."""
        df = pd.read_csv(data_path, header=None, names=FEATURE_NAMES + ['target'])
        
        X = df[FEATURE_NAMES].values
        y = df['target'].values
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, random_state=random_state, stratify=y
        )
        
        # Fit StandardScaler
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        model_defs = {
            "random_forest": {
                "name": "Random Forest Classifier",
                "estimator": RandomForestClassifier(n_estimators=120, max_depth=10, random_state=random_state),
                "use_scaled": False
            },
            "xgboost": {
                "name": "XGBoost Classifier",
                "estimator": XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.08, random_state=random_state, eval_metric='logloss'),
                "use_scaled": False
            },
            "svm": {
                "name": "Support Vector Machine (RBF Kernel)",
                "estimator": SVC(kernel='rbf', C=2.0, probability=True, random_state=random_state),
                "use_scaled": True
            },
            "logistic_regression": {
                "name": "Logistic Regression",
                "estimator": LogisticRegression(C=1.0, max_iter=500, random_state=random_state),
                "use_scaled": True
            },
            "mlp_neural_network": {
                "name": "Multi-Layer Perceptron (Neural Net)",
                "estimator": MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=600, random_state=random_state, early_stopping=True),
                "use_scaled": True
            }
        }
        
        results_metadata = {
            "dataset_info": {
                "total_samples": int(len(df)),
                "authentic_samples": int((y == 0).sum()),
                "counterfeit_samples": int((y == 1).sum()),
                "features": FEATURE_NAMES
            },
            "models": {}
        }
        
        trained_models = {}
        
        for key, config in model_defs.items():
            clf = config["estimator"]
            use_s = config["use_scaled"]
            
            X_tr = X_train_scaled if use_s else X_train
            X_te = X_test_scaled if use_s else X_test
            
            # Train
            clf.fit(X_tr, y_train)
            
            # Predictions
            y_pred = clf.predict(X_te)
            y_proba = clf.predict_proba(X_te)[:, 1] if hasattr(clf, "predict_proba") else y_pred
            
            # Metrics
            acc = float(accuracy_score(y_test, y_pred))
            prec = float(precision_score(y_test, y_pred))
            rec = float(recall_score(y_test, y_pred))
            f1 = float(f1_score(y_test, y_pred))
            auc = float(roc_auc_score(y_test, y_proba))
            cm = confusion_matrix(y_test, y_pred).tolist()
            
            # ROC curve points (sampled to 25 points for compact JSON)
            fpr, tpr, _ = roc_curve(y_test, y_proba)
            indices = np.linspace(0, len(fpr) - 1, min(25, len(fpr))).astype(int)
            roc_points = [{"fpr": float(round(fpr[i], 4)), "tpr": float(round(tpr[i], 4))} for i in indices]
            
            # Feature importance if available
            feature_imp = {}
            if hasattr(clf, "feature_importances_"):
                for fname, imp in zip(FEATURE_NAMES, clf.feature_importances_):
                    feature_imp[fname] = float(round(imp, 4))
            elif key == "logistic_regression":
                weights = np.abs(clf.coef_[0])
                weights = weights / weights.sum()
                for fname, imp in zip(FEATURE_NAMES, weights):
                    feature_imp[fname] = float(round(imp, 4))
                    
            results_metadata["models"][key] = {
                "name": config["name"],
                "accuracy": round(acc * 100, 2),
                "precision": round(prec * 100, 2),
                "recall": round(rec * 100, 2),
                "f1_score": round(f1 * 100, 2),
                "roc_auc": round(auc * 100, 2),
                "confusion_matrix": cm,
                "roc_curve": roc_points,
                "feature_importance": feature_imp,
                "use_scaled": use_s
            }
            
            # Save model
            model_file = os.path.join(self.models_dir, f"{key}.pkl")
            joblib.dump(clf, model_file)
            trained_models[key] = clf
            
        # Save Scaler
        joblib.dump(scaler, os.path.join(self.models_dir, "scaler.pkl"))
        
        # Save Metadata
        meta_file = os.path.join(self.models_dir, "model_metadata.json")
        with open(meta_file, 'w') as f:
            json.dump(results_metadata, f, indent=2)
            
        self.scaler = scaler
        self.models = trained_models
        self.metadata = results_metadata
        self.is_loaded = True
        
        return results_metadata

    def load_models(self):
        """Load trained models from disk if present."""
        meta_file = os.path.join(self.models_dir, "model_metadata.json")
        scaler_file = os.path.join(self.models_dir, "scaler.pkl")
        
        if not os.path.exists(meta_file) or not os.path.exists(scaler_file):
            return False
            
        with open(meta_file, 'r') as f:
            self.metadata = json.load(f)
            
        self.scaler = joblib.load(scaler_file)
        
        for key in self.metadata["models"].keys():
            m_path = os.path.join(self.models_dir, f"{key}.pkl")
            if os.path.exists(m_path):
                self.models[key] = joblib.load(m_path)
                
        self.is_loaded = (len(self.models) > 0)
        return self.is_loaded

    def predict(self, feature_input):
        """
        Predict authenticity for given continuous features.
        
        Args:
            feature_input: list [variance, skewness, kurtosis, entropy] or dict with keys
            
        Returns:
            dict containing ensemble prediction, consensus percentage, and individual model breakdowns.
        """
        if not self.is_loaded:
            self.load_models()
            
        if not self.is_loaded:
            raise RuntimeError("Models are not loaded or trained yet.")
            
        if isinstance(feature_input, dict):
            vals = [
                float(feature_input.get('variance', 0.0)),
                float(feature_input.get('skewness', 0.0)),
                float(feature_input.get('kurtosis', 0.0)),
                float(feature_input.get('entropy', 0.0))
            ]
        else:
            vals = [float(x) for x in feature_input]
            
        sample = np.array([vals])
        sample_scaled = self.scaler.transform(sample)
        
        predictions = {}
        counterfeit_probs = []
        
        for key, clf in self.models.items():
            meta = self.metadata["models"].get(key, {})
            use_s = meta.get("use_scaled", False)
            inp = sample_scaled if use_s else sample
            
            # Predict
            pred = int(clf.predict(inp)[0])
            if hasattr(clf, "predict_proba"):
                prob = float(clf.predict_proba(inp)[0][1])
            else:
                prob = float(pred)
                
            counterfeit_probs.append(prob)
            
            predictions[key] = {
                "name": meta.get("name", key),
                "prediction": "Counterfeit" if pred == 1 else "Authentic",
                "is_counterfeit": pred == 1,
                "counterfeit_probability": round(prob * 100, 2),
                "authentic_probability": round((1.0 - prob) * 100, 2)
            }
            
        avg_counterfeit_prob = float(np.mean(counterfeit_probs))
        ensemble_pred = 1 if avg_counterfeit_prob >= 0.5 else 0
        
        return {
            "ensemble_verdict": "Counterfeit" if ensemble_pred == 1 else "Authentic",
            "is_counterfeit": ensemble_pred == 1,
            "overall_authenticity_score": round((1.0 - avg_counterfeit_prob) * 100, 2),
            "counterfeit_risk_score": round(avg_counterfeit_prob * 100, 2),
            "features_evaluated": {
                "variance": vals[0],
                "skewness": vals[1],
                "kurtosis": vals[2],
                "entropy": vals[3]
            },
            "models_breakdown": predictions
        }
