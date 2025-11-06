####################### fichier test pour load data ####################
import pandas as pd
import numpy as np
import os
from pathlib import Path


DATA_PATH = Path(__file__).parent.parent / "data"
RESULTS_PATH = Path(__file__).parent.parent / "results"

def load_data():
    """=>> charge les données depuis le dossier data"""
    train_data = np.load(DATA_PATH / "train.npz")
    test_data = np.load(DATA_PATH / "test.npz")
    metadata_train = pd.read_csv(DATA_PATH / "metadata_train.csv")
    metadata_test = pd.read_csv(DATA_PATH / "metadata_test.csv")
    
    return train_data, test_data, metadata_train, metadata_test

def save_results(df, filename):
    """Sauvegarde les résultats dans results/"""
    output_path = RESULTS_PATH / filename
    df.to_csv(output_path, index=False)
    print(f"les résultats sont sauvegardés: {output_path}")

# Utilisation
if __name__ == "__main__":
    train, test, meta_train, meta_test = load_data()
    print("Données chargées !")
    
    # exple sauvegarde
    # save_results(mon_dataframe, "submission.csv")