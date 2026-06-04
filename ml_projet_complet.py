# ============================================================
#  PROJET MACHINE LEARNING - Comparaison de tous les algorithmes
#  Dataset : Breast Cancer Wisconsin (scikit-learn)
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
import os
os.makedirs("outputs", exist_ok=True)
warnings.filterwarnings('ignore')

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, roc_curve, auc, f1_score)

# ── Algorithmes supervisés ──────────────────────────────────
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (RandomForestClassifier, GradientBoostingClassifier,
                               AdaBoostClassifier, ExtraTreesClassifier)
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis

# ── Algorithmes non supervisés ──────────────────────────────
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

# ============================================================
# 1. CHARGEMENT ET EXPLORATION DES DONNÉES
# ============================================================
print("=" * 60)
print("  CHARGEMENT DU DATASET : BREAST CANCER WISCONSIN")
print("=" * 60)

data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target, name='target')

print(f"\n📊 Dimensions          : {X.shape[0]} échantillons × {X.shape[1]} features")
print(f"🎯 Classes             : {list(data.target_names)}")
print(f"⚖️  Distribution        : Bénigne={sum(y==1)} | Maligne={sum(y==0)}")
print(f"❓ Valeurs manquantes  : {X.isnull().sum().sum()}")
print(f"\n{X.describe().round(2)}")

# ============================================================
# 2. PRÉTRAITEMENT
# ============================================================
print("\n" + "=" * 60)
print("  PRÉTRAITEMENT")
print("=" * 60)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

print(f"\n✅ Train : {X_train_sc.shape[0]} | Test : {X_test_sc.shape[0]}")
print("✅ Normalisation StandardScaler appliquée")

# ============================================================
# 3. DÉFINITION DES MODÈLES
# ============================================================
models = {
    # Linéaires
    "Logistic Regression"      : LogisticRegression(max_iter=1000, random_state=42),
    "LDA"                      : LinearDiscriminantAnalysis(),
    "QDA"                      : QuadraticDiscriminantAnalysis(reg_param=0.1),
    # SVM
    "SVM (Linear)"             : SVC(kernel='linear', probability=True, random_state=42),
    "SVM (RBF)"                : SVC(kernel='rbf',    probability=True, random_state=42),
    # Voisinage
    "KNN (k=5)"                : KNeighborsClassifier(n_neighbors=5),
    # Probabiliste
    "Naive Bayes"              : GaussianNB(),
    # Arbres
    "Decision Tree"            : DecisionTreeClassifier(random_state=42),
    "Random Forest"            : RandomForestClassifier(n_estimators=100, random_state=42),
    "Extra Trees"              : ExtraTreesClassifier(n_estimators=100, random_state=42),
    "Gradient Boosting"        : GradientBoostingClassifier(n_estimators=100, random_state=42),
    "AdaBoost"                 : AdaBoostClassifier(n_estimators=100, random_state=42),
    # Réseau de neurones
    "MLP Neural Network"       : MLPClassifier(hidden_layer_sizes=(100,50), max_iter=500,
                                                random_state=42),
}

# ============================================================
# 4. ENTRAÎNEMENT ET ÉVALUATION
# ============================================================
print("\n" + "=" * 60)
print("  ENTRAÎNEMENT ET ÉVALUATION DES MODÈLES")
print("=" * 60)

results = []

for name, model in models.items():
    # Entraînement
    model.fit(X_train_sc, y_train)
    y_pred = model.predict(X_test_sc)

    # Métriques
    acc  = accuracy_score(y_test, y_pred)
    f1   = f1_score(y_test, y_pred, average='weighted')
    cv   = cross_val_score(model, X_train_sc, y_train, cv=5, scoring='accuracy').mean()

    results.append({'Modèle': name, 'Accuracy': acc, 'F1-Score': f1, 'CV (5-fold)': cv})
    print(f"  {name:<28} | Acc={acc:.4f} | F1={f1:.4f} | CV={cv:.4f}")

# Tableau de résultats
results_df = pd.DataFrame(results).sort_values('Accuracy', ascending=False).reset_index(drop=True)
print("\n📋 CLASSEMENT FINAL :")
print(results_df.to_string(index=False))

# ============================================================
# 5. VISUALISATIONS
# ============================================================
plt.style.use('seaborn-v0_8-whitegrid')
colors_palette = sns.color_palette("husl", len(models))

# ── Figure 1 : Comparaison des performances ─────────────────
fig, axes = plt.subplots(1, 2, figsize=(16, 7))
fig.suptitle("Comparaison des Algorithmes de Machine Learning\nDataset : Breast Cancer Wisconsin",
             fontsize=14, fontweight='bold')

# Accuracy
bars = axes[0].barh(results_df['Modèle'], results_df['Accuracy'],
                    color=colors_palette, edgecolor='white', linewidth=0.5)
axes[0].set_xlabel('Accuracy')
axes[0].set_title('Accuracy sur le jeu de test')
axes[0].set_xlim(0.85, 1.01)
for bar, val in zip(bars, results_df['Accuracy']):
    axes[0].text(val + 0.001, bar.get_y() + bar.get_height()/2,
                 f'{val:.4f}', va='center', fontsize=8)

# F1-Score
bars2 = axes[1].barh(results_df['Modèle'], results_df['F1-Score'],
                     color=colors_palette, edgecolor='white', linewidth=0.5)
axes[1].set_xlabel('F1-Score')
axes[1].set_title('F1-Score (weighted)')
axes[1].set_xlim(0.85, 1.01)
for bar, val in zip(bars2, results_df['F1-Score']):
    axes[1].text(val + 0.001, bar.get_y() + bar.get_height()/2,
                 f'{val:.4f}', va='center', fontsize=8)

plt.tight_layout()
plt.savefig('./outputs/fig1_comparaison_performances.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n✅ Figure 1 sauvegardée : Comparaison des performances")

# ── Figure 2 : Matrices de confusion (top 4) ────────────────
top4 = results_df['Modèle'].head(4).tolist()
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
fig.suptitle("Matrices de Confusion – Top 4 Modèles", fontsize=14, fontweight='bold')

for ax, name in zip(axes.flatten(), top4):
    model = models[name]
    cm = confusion_matrix(y_test, model.predict(X_test_sc))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=data.target_names, yticklabels=data.target_names)
    acc = accuracy_score(y_test, model.predict(X_test_sc))
    ax.set_title(f"{name}\n(Acc={acc:.4f})", fontsize=10)
    ax.set_ylabel('Réel')
    ax.set_xlabel('Prédit')

plt.tight_layout()
plt.savefig('./outputs/fig2_matrices_confusion.png', dpi=150, bbox_inches='tight')
plt.close()
print("✅ Figure 2 sauvegardée : Matrices de confusion")

# ── Figure 3 : Courbes ROC ───────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 8))
ax.plot([0,1],[0,1],'k--', linewidth=1, label='Aléatoire (AUC=0.50)')

for i, (name, model) in enumerate(models.items()):
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test_sc)[:,1]
    else:
        y_prob = model.decision_function(X_test_sc)
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)
    ax.plot(fpr, tpr, color=colors_palette[i], lw=1.5,
            label=f"{name} (AUC={roc_auc:.3f})")

ax.set_xlabel('Taux de Faux Positifs', fontsize=12)
ax.set_ylabel('Taux de Vrais Positifs', fontsize=12)
ax.set_title('Courbes ROC – Tous les modèles', fontsize=14, fontweight='bold')
ax.legend(loc='lower right', fontsize=7.5)
plt.tight_layout()
plt.savefig('./outputs/fig3_courbes_roc.png', dpi=150, bbox_inches='tight')
plt.close()
print("✅ Figure 3 sauvegardée : Courbes ROC")

# ── Figure 4 : Importance des features (Random Forest) ──────
rf_model = models["Random Forest"]
importances = pd.Series(rf_model.feature_importances_, index=data.feature_names)
importances = importances.sort_values(ascending=True).tail(15)

fig, ax = plt.subplots(figsize=(10, 6))
importances.plot(kind='barh', ax=ax, color='steelblue', edgecolor='white')
ax.set_title("Importance des Features – Random Forest\n(Top 15)", fontsize=13, fontweight='bold')
ax.set_xlabel("Importance")
plt.tight_layout()
plt.savefig('./outputs/fig4_feature_importance.png', dpi=150, bbox_inches='tight')
plt.close()
print("✅ Figure 4 sauvegardée : Feature Importance")

# ── Figure 5 : PCA + Clustering ─────────────────────────────
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(scaler.fit_transform(X))

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("Analyse Non Supervisée – PCA + Clustering", fontsize=13, fontweight='bold')

# PCA colorié par vraie classe
for cls, name_cls, col in zip([0,1], data.target_names, ['#e74c3c','#2ecc71']):
    mask = y == cls
    axes[0].scatter(X_pca[mask,0], X_pca[mask,1], c=col, label=name_cls,
                    alpha=0.6, s=30, edgecolors='white', linewidth=0.3)
axes[0].set_title(f"PCA – Vraies classes\n(Var expliquée: {pca.explained_variance_ratio_.sum():.2%})")
axes[0].set_xlabel("PC1"); axes[0].set_ylabel("PC2")
axes[0].legend()

# K-Means
kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
labels_km = kmeans.fit_predict(X_pca)
scatter = axes[1].scatter(X_pca[:,0], X_pca[:,1], c=labels_km,
                          cmap='RdYlGn', alpha=0.6, s=30, edgecolors='white', linewidth=0.3)
axes[1].scatter(kmeans.cluster_centers_[:,0], kmeans.cluster_centers_[:,1],
                marker='X', s=150, c='black', zorder=5, label='Centroids')
axes[1].set_title("K-Means (k=2)")
axes[1].set_xlabel("PC1"); axes[1].legend()

# DBSCAN
dbscan = DBSCAN(eps=1.2, min_samples=5)
labels_db = dbscan.fit_predict(X_pca)
n_clusters_db = len(set(labels_db)) - (1 if -1 in labels_db else 0)
axes[2].scatter(X_pca[:,0], X_pca[:,1], c=labels_db,
                cmap='tab10', alpha=0.6, s=30, edgecolors='white', linewidth=0.3)
axes[2].set_title(f"DBSCAN ({n_clusters_db} clusters détectés)")
axes[2].set_xlabel("PC1")

plt.tight_layout()
plt.savefig('./outputs/fig5_pca_clustering.png', dpi=150, bbox_inches='tight')
plt.close()
print("✅ Figure 5 sauvegardée : PCA + Clustering")

# ── Figure 6 : Cross-Validation comparison ──────────────────
fig, ax = plt.subplots(figsize=(12, 6))
cv_scores_all = {}
for name, model in models.items():
    scores = cross_val_score(model, X_train_sc, y_train, cv=5, scoring='accuracy')
    cv_scores_all[name] = scores

cv_df = pd.DataFrame(cv_scores_all)
cv_df.boxplot(ax=ax, rot=45, patch_artist=True)
ax.set_title("Cross-Validation 5-Fold – Distribution des Accuracies", fontsize=13, fontweight='bold')
ax.set_ylabel("Accuracy")
ax.set_ylim(0.88, 1.01)
plt.tight_layout()
plt.savefig('./outputs/fig6_cross_validation.png', dpi=150, bbox_inches='tight')
plt.close()
print("✅ Figure 6 sauvegardée : Cross-Validation")

# ============================================================
# 6. RAPPORT FINAL
# ============================================================
best = results_df.iloc[0]
print("\n" + "=" * 60)
print("  RAPPORT FINAL")
print("=" * 60)
print(f"\n🏆 Meilleur modèle    : {best['Modèle']}")
print(f"   Accuracy           : {best['Accuracy']:.4f}")
print(f"   F1-Score           : {best['F1-Score']:.4f}")
print(f"   CV Score (5-fold)  : {best['CV (5-fold)']:.4f}")
print(f"\n📝 Rapport détaillé du meilleur modèle :")
print(classification_report(y_test, models[best['Modèle']].predict(X_test_sc),
                             target_names=data.target_names))
print("\n✅ Projet terminé ! Toutes les figures ont été sauvegardées.")
print("=" * 60)
