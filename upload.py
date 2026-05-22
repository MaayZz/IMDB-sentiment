import os
import sys
from huggingface_hub import HfApi, create_repo

def upload_model():
    # Récupérer le jeton Hugging Face depuis les variables d'environnement
    token = os.environ.get("HF_TOKEN")
    if not token:
        print("Erreur : La variable d'environnement HF_TOKEN n'est pas définie.")
        sys.exit(1)
        
    repo_id = "MaayZz/imdb-sentiment-nn"
    print(f"Préparation du dépôt Hugging Face : {repo_id}...")
    
    # Initialiser l'API Hugging Face
    api = HfApi()
    
    # Créer le dépôt s'il n'existe pas déjà
    try:
        create_repo(repo_id=repo_id, repo_type="model", token=token, exist_ok=True)
        print(f"Dépôt Hugging Face validé/créé : https://huggingface.co/{repo_id}")
    except Exception as e:
        print(f"Remarque lors de la validation/création du dépôt : {e}")
        
    # Uploader le dossier de modèles contenant les artifacts
    print("Téléversement des artifacts du modèle (dossier 'model/')...")
    try:
        api.upload_folder(
            folder_path="model",
            repo_id=repo_id,
            repo_type="model",
            token=token
        )
        print("Artifacts du modèle téléversés avec succès.")
    except Exception as e:
        print(f"Erreur lors de l'upload des artifacts : {e}")
        sys.exit(1)
        
    # Uploader le README.md (qui servira de Model Card)
    print("Téléversement du fichier README.md (Model Card)...")
    try:
        api.upload_file(
            path_or_fileobj="README.md",
            path_in_repo="README.md",
            repo_id=repo_id,
            repo_type="model",
            token=token
        )
        print("README.md téléversé avec succès.")
    except Exception as e:
        print(f"Erreur lors de l'upload du README.md : {e}")
        sys.exit(1)
        
    print("=== Déploiement sur Hugging Face Hub terminé avec succès ! ===")

if __name__ == "__main__":
    upload_model()
