# setup

import os
import zipfile
from pathlib import Path

def download_data():
    """télécharge juste les données depuis Kaggle"""
    print("téléchargement des données...")
    
    try:
        os.system("kaggle competitions download -c inf-8245-fall-2025 -p data")
        
        zip_path = "data/inf-8245-fall-2025.zip"
        if Path(zip_path).exists() :

            print("décompression...")
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall("data")
            
            os.remove(zip_path)
            print("OK données téléchargées et décompressées")
        else:
            print("fichier zip non téléchargé" )
            
    except Exception as e:
        print(f"Erreur: {e}")
        print("\n Solution manuelle:")
        print("kaggle competitions download -c inf-8245-fall-2025")
        print("Puis décompresse le zip dans data")

if __name__ == "__main__":
    download_data()