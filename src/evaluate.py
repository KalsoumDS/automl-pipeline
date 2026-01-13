"""
Script d'évaluation du modèle ANN
"""
import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import mlflow
import os

def load_data():
    """Charger les données prétraitées"""
    data_path = '../data/clean.csv'
    return pd.read_csv(data_path)

def prepare_data(df):
    """Préparer les données pour l'évaluation"""
    X = df.drop('target', axis=1).values
    y = df['target'].values
    
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    return X_train, X_test, y_train, y_test

def load_model():
    """Charger le modèle entraîné"""
    model_path = '../models/model_ann'
    return tf.keras.models.load_model(model_path)

def evaluate_model(model, X_test, y_test):
    """Évaluer le modèle et calculer les métriques"""
    # Prédictions
    y_pred_proba = model.predict(X_test)
    y_pred = (y_pred_proba > 0.5).astype(int).flatten()
    
    # Calcul des métriques
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    
    # Afficher les résultats
    print("=" * 50)
    print("RÉSULTATS D'ÉVALUATION")
    print("=" * 50)
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-Score: {f1:.4f}")
    print("=" * 50)
    
    # Rapport de classification détaillé
    print("\nRapport de classification:")
    print(classification_report(y_test, y_pred))
    
    # Matrice de confusion
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Pas de maladie', 'Maladie'],
                yticklabels=['Pas de maladie', 'Maladie'])
    plt.title('Matrice de Confusion')
    plt.ylabel('Vraie classe')
    plt.xlabel('Classe prédite')
    plt.tight_layout()
    plt.savefig('../results/confusion_matrix.png')
    plt.show()
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'confusion_matrix': cm
    }

def main():
    """Pipeline principal d'évaluation"""
    print("Début de l'évaluation du modèle...")
    
    # Configuration MLflow
    mlflow.set_experiment("Heart_Disease_Classification")
    
    with mlflow.start_run(run_name="evaluation"):
        # Charger les données
        df = load_data()
        X_train, X_test, y_train, y_test = prepare_data(df)
        
        # Charger le modèle
        model = load_model()
        print("Modèle chargé avec succès!")
        
        # Évaluer le modèle
        metrics = evaluate_model(model, X_test, y_test)
        
        # Logger les métriques dans MLflow
        mlflow.log_metrics(metrics)
        
        # Logger la matrice de confusion comme artifact
        if os.path.exists('../results/confusion_matrix.png'):
            mlflow.log_artifact('../results/confusion_matrix.png')
        
        print("Évaluation terminée!")

if __name__ == "__main__":
    main()
