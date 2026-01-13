"""
Script d'entraînement du réseau de neurones artificiels (ANN)
"""
import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
import mlflow
import mlflow.tensorflow
import os
import joblib

def load_data():
    """Charger les données prétraitées"""
    data_path = '../data/clean.csv'
    return pd.read_csv(data_path)

def prepare_data(df):
    """Préparer les données pour l'entraînement"""
    # Séparer features et target
    X = df.drop('target', axis=1).values
    y = df['target'].values
    
    # Split train/test
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    return X_train, X_test, y_train, y_test

def create_ann_model(input_shape, hidden_units=[64, 32, 16], dropout_rate=0.3):
    """Créer le modèle ANN"""
    model = Sequential()
    
    # Couche d'entrée
    model.add(Dense(hidden_units[0], input_shape=(input_shape,), activation='relu'))
    model.add(Dropout(dropout_rate))
    
    # Couches cachées
    for units in hidden_units[1:]:
        model.add(Dense(units, activation='relu'))
        model.add(Dropout(dropout_rate))
    
    # Couche de sortie pour classification binaire
    model.add(Dense(1, activation='sigmoid'))
    
    return model

def main():
    """Pipeline principal d'entraînement"""
    print("Début de l'entraînement du modèle ANN...")
    
    # Configuration MLflow
    mlflow.set_experiment("Heart_Disease_Classification")
    
    # Hyperparamètres
    hyperparams = {
        'hidden_units': [64, 32, 16],
        'dropout_rate': 0.3,
        'learning_rate': 0.001,
        'batch_size': 32,
        'epochs': 100,
        'optimizer': 'adam'
    }
    
    with mlflow.start_run():
        # Logger les hyperparamètres
        mlflow.log_params(hyperparams)
        
        # Charger et préparer les données
        df = load_data()
        X_train, X_test, y_train, y_test = prepare_data(df)
        
        # Créer le modèle
        model = create_ann_model(input_shape=X_train.shape[1], 
                                hidden_units=hyperparams['hidden_units'],
                                dropout_rate=hyperparams['dropout_rate'])
        
        # Compiler le modèle
        model.compile(optimizer=Adam(learning_rate=hyperparams['learning_rate']),
                     loss='binary_crossentropy',
                     metrics=['accuracy'])
        
        # Callbacks
        early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
        
        # Entraînement
        history = model.fit(X_train, y_train,
                           batch_size=hyperparams['batch_size'],
                           epochs=hyperparams['epochs'],
                           validation_data=(X_test, y_test),
                           callbacks=[early_stopping],
                           verbose=1)
        
        # Évaluation
        loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
        print(f"Accuracy sur test: {accuracy:.4f}")
        
        # Logger les métriques
        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("loss", loss)
        
        # Sauvegarder le modèle
        os.makedirs('../models', exist_ok=True)
        model.save('../models/model_ann')
        
        # Logger le modèle dans MLflow
        mlflow.tensorflow.log_model(model, "model")
        
        print("Modèle entraîné et sauvegardé!")

if __name__ == "__main__":
    main()
