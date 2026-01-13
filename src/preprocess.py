"""
Script de préprocessing pour le dataset de maladies cardiaques
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
import os

def load_data():
    """Charger les données brutes"""
    data_path = '../data/raw.csv'
    return pd.read_csv(data_path)

def handle_missing_values(df):
    """Gérer les valeurs manquantes"""
    # Vérifier les valeurs manquantes
    print("Valeurs manquantes par colonne:")
    print(df.isnull().sum())
    
    # Imputation pour les variables numériques
    numeric_columns = df.select_dtypes(include=[np.number]).columns
    imputer_numeric = SimpleImputer(strategy='median')
    df[numeric_columns] = imputer_numeric.fit_transform(df[numeric_columns])
    
    # Imputation pour les variables catégorielles
    categorical_columns = df.select_dtypes(include=['object']).columns
    if len(categorical_columns) > 0:
        imputer_categorical = SimpleImputer(strategy='most_frequent')
        df[categorical_columns] = imputer_categorical.fit_transform(df[categorical_columns])
    
    return df

def encode_categorical(df):
    """Encoder les variables catégorielles"""
    categorical_columns = df.select_dtypes(include=['object']).columns
    
    for column in categorical_columns:
        le = LabelEncoder()
        df[column] = le.fit_transform(df[column])
    
    return df

def normalize_features(df, target_column='target'):
    """Normaliser les variables numériques"""
    # Séparer features et target
    X = df.drop(columns=[target_column])
    y = df[target_column]
    
    # Normalisation
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Recréer le DataFrame
    X_scaled_df = pd.DataFrame(X_scaled, columns=X.columns)
    
    # Ajouter la target
    X_scaled_df[target_column] = y.values
    
    return X_scaled_df, scaler

def save_clean_data(df, path='../data/clean.csv'):
    """Sauvegarder les données nettoyées"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    print(f"Données nettoyées sauvegardées dans {path}")

def main():
    """Pipeline principal de preprocessing"""
    print("Début du preprocessing...")
    
    # Charger les données
    df = load_data()
    print(f"Dataset chargé: {df.shape}")
    
    # Gérer les valeurs manquantes
    df = handle_missing_values(df)
    
    # Encoder les variables catégorielles
    df = encode_categorical(df)
    
    # Normaliser les features
    df_clean, scaler = normalize_features(df)
    
    # Sauvegarder les données nettoyées
    save_clean_data(df_clean)
    
    # Sauvegarder le scaler
    import joblib
    joblib.dump(scaler, '../models/scaler.pkl')
    
    print("Preprocessing terminé!")

if __name__ == "__main__":
    main()
