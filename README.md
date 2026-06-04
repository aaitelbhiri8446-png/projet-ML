# 🧠 Projet Machine Learning — Breast Cancer Wisconsin

> Comparaison de 16 algorithmes de Machine Learning pour la classification de tumeurs mammaires (bénignes vs malignes).

---

## 📋 Description

Ce projet applique et compare tous les principaux algorithmes de Machine Learning sur le dataset **Breast Cancer Wisconsin** (disponible dans scikit-learn). L'objectif est d'identifier le modèle le plus performant pour prédire si une tumeur est **maligne** ou **bénigne**.

---

## 📁 Structure du projet

```
projet-ML/
│
├── ml_projet_complet.py        # Script principal
├── README.md                   # Ce fichier
├── rapport_machine_learning.docx  # Rapport écrit
│
└── outputs/                    # Figures générées automatiquement
    ├── fig1_comparaison_performances.png
    ├── fig2_matrices_confusion.png
    ├── fig3_courbes_roc.png
    ├── fig4_feature_importance.png
    ├── fig5_pca_clustering.png
    └── fig6_cross_validation.png
```

---

## 📊 Dataset

| Caractéristique | Valeur |
|---|---|
| Source | `sklearn.datasets.load_breast_cancer()` |
| Échantillons | 569 |
| Features | 30 |
| Classes | Maligne (212) / Bénigne (357) |
| Valeurs manquantes | Aucune |

---

## 🤖 Algorithmes implémentés

### Supervisés (13 algorithmes)

| Catégorie | Algorithme |
|---|---|
| Linéaires | Logistic Regression, LDA, QDA |
| SVM | SVM Linear, SVM RBF |
| Voisinage | KNN (k=5) |
| Probabiliste | Naive Bayes |
| Arbres | Decision Tree |
| Ensemble | Random Forest, Extra Trees, Gradient Boosting, AdaBoost |
| Réseau de neurones | MLP Neural Network |

### Non Supervisés (3 algorithmes)

| Algorithme | Description |
|---|---|
| PCA | Réduction de dimension (2 composantes) |
| K-Means | Clustering en 2 groupes |
| DBSCAN | Clustering basé sur la densité |

---

## 🏆 Résultats

| Rang | Modèle | Accuracy | F1-Score | CV 5-fold |
|---|---|---|---|---|
| 🥇 1 | Logistic Regression | **98.25%** | **98.25%** | 98.02% |
| 🥈 2 | SVM (RBF) | **98.25%** | **98.25%** | 97.14% |
| 🥉 3 | SVM (Linear) | 97.37% | 97.37% | 96.70% |
| 4 | QDA | 96.49% | 96.47% | 96.92% |
| 5 | LDA | 95.61% | 95.58% | 96.48% |
| ... | ... | ... | ... | ... |
| 13 | Decision Tree | 91.23% | 91.30% | 90.99% |

---

## 📈 Visualisations

| Figure | Description |
|---|---|
| Fig 1 | Comparaison Accuracy & F1-Score |
| Fig 2 | Matrices de confusion (Top 4) |
| Fig 3 | Courbes ROC (tous les modèles) |
| Fig 4 | Feature Importance (Random Forest) |
| Fig 5 | PCA + K-Means + DBSCAN |
| Fig 6 | Cross-Validation 5-Fold (boxplots) |

---

## ⚙️ Installation et exécution

### 1. Cloner le repo
```bash
git clone https://github.com/VOTRE_USERNAME/projet-ML.git
cd projet-ML
```

### 2. Installer les dépendances
```bash
pip install numpy pandas matplotlib seaborn scikit-learn
```

### 3. Exécuter le script
```bash
python ml_projet_complet.py
```

Les figures seront générées automatiquement dans le dossier `outputs/`.

---

## 🔑 Points clés

- **Meilleur modèle** : Logistic Regression & SVM (RBF) avec **98.25% d'accuracy**
- **Prétraitement** : StandardScaler + train/test split stratifié (80/20)
- **Évaluation** : Accuracy, F1-Score, Cross-Validation 5-fold, AUC-ROC
- **Les modèles linéaires** surpassent les méthodes complexes car les données sont quasi-linéairement séparables

---

## 🛠️ Technologies utilisées

![Python](https://img.shields.io/badge/Python-3.8+-blue?logo=python)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.0+-orange?logo=scikit-learn)
![Pandas](https://img.shields.io/badge/Pandas-1.3+-green?logo=pandas)
![Matplotlib](https://img.shields.io/badge/Matplotlib-3.4+-red)

---

## 📄 Rapport

Le rapport complet (7 pages) est disponible dans le fichier `rapport_machine_learning.docx`.
