"""
Training script for Banknote Authentication ML Models.
Downloads the UCI dataset if missing, trains all models, and saves artifacts.
"""

import os
import urllib.request
import pandas as pd
from src.ml_engine import BanknoteMLEngine

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(base_dir, 'data')
    models_dir = os.path.join(base_dir, 'models')
    
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)
    
    data_path = os.path.join(data_dir, 'uci_banknote_authentication.csv')
    
    if not os.path.exists(data_path):
        print("Downloading UCI Banknote Authentication dataset...")
        url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00267/data_banknote_authentication.txt"
        try:
            urllib.request.urlretrieve(url, data_path)
            print(f"Downloaded dataset to: {data_path}")
        except Exception as e:
            print(f"Error downloading: {e}")
            return
            
    print("Training ML Models...")
    engine = BanknoteMLEngine(models_dir=models_dir)
    metadata = engine.train_and_save(data_path=data_path)
    
    print("\n--- Training Results ---")
    for key, info in metadata["models"].items():
        print(f"Model: {info['name']}")
        print(f"  Accuracy:  {info['accuracy']}%")
        print(f"  Precision: {info['precision']}%")
        print(f"  Recall:    {info['recall']}%")
        print(f"  F1-Score:  {info['f1_score']}%")
        print(f"  ROC-AUC:   {info['roc_auc']}%")
        if info.get('feature_importance'):
            print(f"  Feature Importance: {info['feature_importance']}")
        print()

    print("All models successfully trained and saved to models/ directory.")

if __name__ == "__main__":
    main()
