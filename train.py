import os
import json
import re
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
import joblib

# Configuration et hyperparamètres
MAX_FEATURES = 5000
BATCH_SIZE = 32
EPOCHS = 15
LEARNING_RATE = 0.001
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def clean_text(text):
    # Supprimer les balises HTML
    text = re.sub(r'<[^>]+>', ' ', text)
    # Remplacer les caractères non-alphanumériques par des espaces
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
    # Mettre en minuscules et supprimer les espaces superflus
    return text.lower().strip()

# Définition du réseau de neurones (MLP)
class SentimentMLP(nn.Module):
    def __init__(self, input_dim):
        super(SentimentMLP, self).__init__()
        self.fc1 = nn.Linear(input_dim, 128)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(0.5)
        self.fc2 = nn.Linear(128, 32)
        self.relu2 = nn.ReLU()
        self.fc3 = nn.Linear(32, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        out = self.fc1(x)
        out = self.relu1(out)
        out = self.dropout1(out)
        out = self.fc2(out)
        out = self.relu2(out)
        out = self.fc3(out)
        out = self.sigmoid(out)
        return out

def main():
    print("=== Démarrage de l'entraînement du modèle ===")
    
    # Créer le répertoire de destination du modèle s'il n'existe pas
    os.makedirs("model", exist_ok=True)
    
    # 1. Chargement des données
    data_path = os.path.join("data", "imdb_top_500.csv")
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Le fichier de données est introuvable : {data_path}")
        
    print(f"Chargement des données depuis : {data_path}")
    df = pd.read_csv(data_path)
    
    # Vérification des colonnes
    if 'text' not in df.columns or 'label' not in df.columns:
        raise ValueError("Le CSV doit contenir les colonnes 'text' et 'label'")
        
    print(f"Nombre total de lignes chargées : {len(df)}")
    
    # 2. Prétraitement du texte
    print("Nettoyage du texte...")
    df['cleaned_text'] = df['text'].apply(clean_text)
    
    # 3. Séparation Train / Test
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        df['cleaned_text'], df['label'].values, test_size=0.2, random_state=42, stratify=df['label'].values
    )
    print(f"Taille de l'ensemble d'entraînement : {len(X_train_raw)}")
    print(f"Taille de l'ensemble de test : {len(X_test_raw)}")
    
    # 4. Vectorisation TF-IDF
    print(f"Vectorisation avec TF-IDF (max_features={MAX_FEATURES})...")
    vectorizer = TfidfVectorizer(max_features=MAX_FEATURES)
    X_train_tfidf = vectorizer.fit_transform(X_train_raw).toarray()
    X_test_tfidf = vectorizer.transform(X_test_raw).toarray()
    
    # Sauvegarde du vectoriseur
    vectorizer_path = os.path.join("model", "vectorizer.pkl")
    joblib.dump(vectorizer, vectorizer_path)
    print(f"Vectoriseur sauvegardé dans : {vectorizer_path}")
    
    # 5. Préparation des PyTorch DataLoaders
    X_train_tensor = torch.tensor(X_train_tfidf, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
    X_test_tensor = torch.tensor(X_test_tfidf, dtype=torch.float32)
    y_test_tensor = torch.tensor(y_test, dtype=torch.float32).unsqueeze(1)
    
    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    test_dataset = TensorDataset(X_test_tensor, y_test_tensor)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    
    # 6. Initialisation du modèle, de la loss et de l'optimiseur
    model = SentimentMLP(input_dim=X_train_tfidf.shape[1]).to(DEVICE)
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    # 7. Boucle d'entraînement
    print("Début de l'entraînement du réseau de neurones...")
    train_losses = []
    
    for epoch in range(1, EPOCHS + 1):
        model.train()
        epoch_loss = 0.0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(DEVICE), batch_y.to(DEVICE)
            
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item() * batch_x.size(0)
            
        epoch_loss /= len(train_dataset)
        train_losses.append(epoch_loss)
        print(f"Époque {epoch:02d}/{EPOCHS:02d} | Perte (Loss) : {epoch_loss:.4f}")
        
    print("Entraînement terminé !")
    
    # 8. Évaluation sur l'ensemble de test
    model.eval()
    with torch.no_grad():
        test_inputs = X_test_tensor.to(DEVICE)
        test_labels = y_test_tensor.to(DEVICE)
        predictions = model(test_inputs)
        predicted_classes = (predictions >= 0.5).float()
        
        # Calcul de l'exactitude (Accuracy)
        correct = (predicted_classes == test_labels).sum().item()
        accuracy = correct / len(test_labels)
        
        # Calcul de la perte sur le test
        test_loss = criterion(predictions, test_labels).item()
        
    print(f"=== Évaluation de test ===")
    print(f"Perte de test (Test Loss) : {test_loss:.4f}")
    print(f"Précision de test (Test Accuracy) : {accuracy * 100:.2f}%")
    
    # 9. Sauvegarde du modèle
    model_path = os.path.join("model", "model.pt")
    torch.save(model.state_dict(), model_path)
    print(f"Modèle sauvegardé dans : {model_path}")
    
    # 10. Sauvegarde de la configuration du modèle
    config = {
        "max_features": MAX_FEATURES,
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "learning_rate": LEARNING_RATE,
        "input_dim": X_train_tfidf.shape[1],
        "hidden_layers": [128, 32],
        "output_dim": 1,
        "activation": "ReLU -> ReLU -> Sigmoid"
    }
    config_path = os.path.join("model", "config.json")
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=4)
    print(f"Configuration sauvegardée dans : {config_path}")
        
    # 11. Sauvegarde des métriques
    metrics = {
        "train_loss_history": train_losses,
        "final_train_loss": train_losses[-1],
        "test_loss": test_loss,
        "test_accuracy": accuracy
    }
    metrics_path = os.path.join("model", "metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)
    print(f"Métriques sauvegardées dans : {metrics_path}")

if __name__ == "__main__":
    main()
