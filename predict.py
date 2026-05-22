import os
import sys
import json
import re
import torch
import torch.nn as nn
import joblib

# Définition du même réseau de neurones (MLP) pour pouvoir charger les poids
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

def clean_text(text):
    text = re.sub(r'<[^>]+>', ' ', text)
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
    return text.lower().strip()

def predict(text, model_dir="model"):
    # 1. Charger la configuration
    config_path = os.path.join(model_dir, "config.json")
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration non trouvée à l'emplacement : {config_path}. Veuillez d'abord entraîner le modèle.")
        
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)
        
    # 2. Charger le vectoriseur
    vectorizer_path = os.path.join(model_dir, "vectorizer.pkl")
    if not os.path.exists(vectorizer_path):
        raise FileNotFoundError(f"Vectoriseur non trouvé à l'emplacement : {vectorizer_path}")
    vectorizer = joblib.load(vectorizer_path)
    
    # 3. Charger le modèle
    model_path = os.path.join(model_dir, "model.pt")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Poids du modèle non trouvés à l'emplacement : {model_path}")
        
    model = SentimentMLP(input_dim=config["input_dim"])
    # Charger les poids sur le CPU pour que ce soit portable
    model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
    model.eval()
    
    # 4. Prétraitement et transformation
    cleaned = clean_text(text)
    features = vectorizer.transform([cleaned]).toarray()
    features_tensor = torch.tensor(features, dtype=torch.float32)
    
    # 5. Inférence
    with torch.no_grad():
        probability = model(features_tensor).item()
        
    sentiment = "Positif" if probability >= 0.5 else "Négatif"
    return sentiment, probability

if __name__ == "__main__":
    # Phrase par défaut ou passée en argument
    test_phrase = "This movie was absolutely amazing! I loved every single minute of it."
    if len(sys.argv) > 1:
        test_phrase = " ".join(sys.argv[1:])
        
    print(f"Phrase à évaluer : \"{test_phrase}\"")
    try:
        sentiment, probability = predict(test_phrase)
        print(f"\nRésultat de la prédiction :")
        print(f"  Sentiment  : {sentiment}")
        print(f"  Confiance  : {probability * 100:.2f}% (valeur brute: {probability:.4f})")
    except Exception as e:
        print(f"Erreur lors de l'inférence : {e}")
        print("Avez-vous bien exécuté 'python3 train.py' d'abord ?")
