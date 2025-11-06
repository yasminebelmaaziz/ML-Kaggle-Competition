# setup
import os
import zipfile
import subprocess
from pathlib import Path

def setup_kaggle_api():
    kaggle_dir = Path.home() / '.kaggle'
    kaggle_json = kaggle_dir / 'kaggle.json'
    
    if not kaggle_json.exists():
        print("Configuration API Kaggle requise")
        
        input("appuiyer sur Entrée pour sélectionner le fichier kaggle.json...")
        
        try:
            
            import tkinter as tk
            from tkinter import filedialog
            
            root = tk.Tk()
            root.withdraw()  
            
            file_path = filedialog.askopenfilename(
                title="Sélectionne le fichier kaggle.json",
                filetypes=[("JSON files", "*.json")]
            )
            
            if file_path and Path(file_path).exists():
                
                kaggle_dir.mkdir(exist_ok=True)
                
                # Copie le fichier
                import shutil
                shutil.copy(file_path, str(kaggle_json))
                
                # Sécurise les permissions
                os.chmod(kaggle_json, 0o600)
                
                print(" API Kaggle configurée automatiquement!")
                return True
            else:
                print(" Aucun fichier sélectionné")
                return False
                
        except Exception as e:
            print(f"configuration auto échouée: {e}")
            return False
    
    return True

def download_auto():
    """Téléchargement automatique avec API Kaggle"""
    try:
        print("Téléchargement automatique...")
        result = subprocess.run([
            "kaggle", "competitions", "download", "-c", "inf-8245-fall-2025", "-p", "data/"
        ], capture_output=True, text=True, check=True)
        
        return True
    except subprocess.CalledProcessError as e:
        print(f"Erreur téléchargement auto: {e}")
        return False
    except Exception as e:
        print(f"Erreur: {e}")
        return False

def download_manual_fallback():
    """Instructions pour téléchargement manuel"""
    print("\nTÉLÉCHARGEMENT MANUEL REQUIS:")
    print("1. Ovre: https://kaggle.com/competitions/inf-8245-fall-2025")
    print("2. Clique sur 'Download All'")
    print("3. Décompresse le ZIP dans le dossier 'data/'")
    print("4. Les fichiers doivent être:")
    print("   - data/train.npz")
    print("   - data/test.npz") 
    print("   - data/metadata_train.csv")
    print("   - data/metadata_test.csv")
    
    input("\n📁 Appuie sur Entrée une fois les données placées dans data/...")

def extract_zip():
    """Décompresse le fichier zip si présent"""
    zip_path = Path("data/inf-8245-fall-2025.zip")
    if zip_path.exists():
        print("📦 Décompression...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall("data/")
        zip_path.unlink()
        print("Données décompressées!")
        return True
    return False

def check_data():
    """Vérifie si les données sont présentes"""
    required_files = [
        "data/train.npz",
        "data/test.npz",
        "data/metadata_train.csv",
        "data/metadata_test.csv"
    ]
    
    print("\n Vérification des données...")
    all_good = True
    
    for file_path in required_files:
        if Path(file_path).exists():
            print(f" {file_path}")
        else:
            print(f" {file_path}")
            all_good = False
    
    return all_good

def main():
    print("SETUP INTELLIGENT KAGGLE")
    
    # Crée la structure
    Path("data").mkdir(exist_ok=True)
    Path("code").mkdir(exist_ok=True)
    Path("results").mkdir(exist_ok=True)
    
    # Essaie la config auto d'abord
    if setup_kaggle_api():
        # Essaie téléchargement auto
        if download_auto():
            extract_zip()
        else:
            # Fallback manuel
            download_manual_fallback()
    else:
        # Direct vers manuel
        download_manual_fallback()
    
    # Vérification finale
    if check_data():
        print("\n SETUP TERMINÉ!")
    else:
        print("\nDonnées manquantes.")

if __name__ == "__main__":
    main()