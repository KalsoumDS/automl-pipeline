# Examen Pratique MLOps - Classification Binaire des Maladies Cardiaques

## 📋 Contexte

Pipeline MLOps complet pour la détection de maladies cardiaques avec :
- Versionnement des données avec DVC
- Automatisation du pipeline ML
- Réseau de neurones artificiels (ANN)
- Suivi des expériences avec MLflow
- Reproductibilité complète

## 🏗️ Structure du Projet

```
mlops-exam/
│── data/
│   ├── raw.csv (dataset heart.csv)
│   └── clean.csv (données prétraitées)
│── src/
│   ├── preprocess.py (prétraitement)
│   ├── train.py (entraînement ANN)
│   └── evaluate.py (évaluation)
│── models/
│   ├── model_ann/ (modèle entraîné)
│   └── scaler.pkl (scaler de normalisation)
│── results/
│   └── confusion_matrix.png
│── requirements.txt
│── dvc.yaml
│── .gitignore
└── README.md
```

## 🚀 Installation

```bash
# Cloner le repo
git clone <url>
cd mlops-exam

# Installer les dépendances
pip install -r requirements.txt

# Initialiser DVC
dvc init

# Initialiser Git
git init
```

## 🔄 Pipeline DVC

Le pipeline DVC comporte 3 étapes :

1. **preprocess** : Nettoyage et prétraitement des données
2. **train** : Entraînement du réseau de neurones
3. **evaluate** : Évaluation du modèle

### Exécution du pipeline

```bash
# Exécuter tout le pipeline
dvc repro

# Exécuter une étape spécifique
dvc repro preprocess
dvc repro train
dvc repro evaluate
```

## 🧠 Modèle ANN

Architecture du réseau de neurones :
- **Couche d'entrée** : 13 features
- **Couches cachées** : 64 → 32 → 16 neurones (ReLU)
- **Dropout** : 0.3 pour régularisation
- **Couche de sortie** : 1 neurone (Sigmoid)

## 📊 Métriques d'Évaluation

- Accuracy
- Precision
- Recall
- F1-Score
- Matrice de confusion

## 📈 MLflow

Suivi des expériences avec MLflow :
- Hyperparamètres
- Métriques d'évaluation
- Modèle entraîné
- Artifacts (graphiques)

```bash
# Lancer MLflow UI
mlflow ui
```

## 🔧 Reproductibilité

### Versionnement des données avec DVC

```bash
# Ajouter le dataset sous suivi DVC
dvc add data/raw.csv

# Mettre à jour la version
dvc push
dvc pull
```

### Tracking Git + DVC

Chaque run MLflow est associé au commit Git correspondant pour une traçabilité complète.

## 📝 Partie 6 - Reproductibilité

Lors de la modification du dataset :
1. Modifier `data/raw.csv`
2. Mettre à jour DVC : `dvc add data/raw.csv`
3. Commit Git : `git add . && git commit -m "Update dataset"`
4. Relancer : `dvc repro`

**Étapes relancées automatiquement par DVC** :
- `preprocess` (dépend de `data/raw.csv`)
- `train` (dépend de `data/clean.csv`)
- `evaluate` (dépend de `data/clean.csv` et `models/model_ann`)

## 🎯 Auteur

- **Nom** : Oumou Kaltoum Sall
- **Rôle** : Data Scientist & MLOps Engineer

## 📅 Date

- **Examen** : Janvier 2025
