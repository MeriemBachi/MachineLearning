# Projet Machine Learning — Classification de Tweets Scientifiques

Projet de classification de tweets scientifiques en plusieurs tâches, réalisé avec `scikit-learn` et `xgboost`.  
Les données proviennent du dataset **SciTweets** (`scitweets_cleaned_v1.tsv`).

---

## Structure du projet

```
MachineLearning/
├── scitweets/                          # Module de prétraitement des tweets
│   └── tweet_preprocessing.py
├── 1-test_preprocessing.py             # Tests du pipeline de nettoyage
├── 2-export_scitweets_cleaned.py       # Export des tweets nettoyés → .tsv
├── 3-classification.py                 # Tâche 1 : SCI vs NON-SCI
├── 4.1-equilibrage(upsampling).py      # Tâche 2 : CLAIM/REF vs CONTEXT (upsampling)
├── 4.2-equilibrage(downsampling).py    # Tâche 2 : CLAIM/REF vs CONTEXT (downsampling)
├── 5-Classification-Claim_Ref_Context.ipynb  # Tâche 3 : multi-classes
├── 6-analyse_erreurs.py                # Tâche 4 : analyse des erreurs
├── scitweets_cleaned_v1.tsv            # Données nettoyées (générées par l'étape 2)
└── scitweets_export.tsv                # Export brut
```

---

## Description des tâches

### Tâche 1 — Classification SCI vs NON-SCI (`3-classification.py`)
Classifie chaque tweet comme **scientifique** (1) ou **non scientifique** (0).  
Compare quatre modèles avec un tableau récapitulatif trié par F1-score :

| Modèle        | Notes                          |
|---------------|-------------------------------|
| Naïve Bayes   | Baseline rapide                |
| Decision Tree | Interprétable                  |
| Random Forest | Robuste, 100 arbres            |
| SVM linéaire  | Meilleur résultat sur texte TF-IDF |

Vectorisation : TF-IDF (`max_features=2000`), split 80/20 (`random_state=42`).

---

### Tâche 2 — CLAIM/REF vs CONTEXT avec équilibrage
Sur les tweets scientifiques uniquement, distingue le contenu informatif (CLAIM ou REF) du simple contexte.

- **`4.1` — Upsampling + SVM linéaire** : sur-échantillonnage de la classe minoritaire.
- **`4.2` — Downsampling + Naïve Bayes** : sous-échantillonnage de la classe majoritaire.

Vectorisation : TF-IDF (`max_features=1500` / `500`), split 80/20.

---

### Tâche 3 — Classification multi-classes (`5-Classification-Claim_Ref_Context.ipynb`)
Sur les tweets scientifiques, affecte l'un des trois labels :

| Label   | Signification                              |
|---------|--------------------------------------------|
| CLAIM   | Affirmation scientifique directe           |
| REF     | Référence à une source scientifique        |
| CONTEXT | Contexte scientifique sans affirmation     |

Modèles comparés (via `GridSearchCV`, F1-macro) :

| Modèle               | F1-macro (validation) |
|----------------------|-----------------------|
| Régression logistique | **0.5914**           |
| SVM linéaire         | 0.5802                |
| Random Forest        | 0.4688                |
| XGBoost              | 0.4532                |

Vectorisation : TF-IDF estimé par loi de Heaps (`max_features=667`), split stratifié 80/20.

---

### Tâche 4 — Analyse des erreurs (`6-analyse_erreurs.py`)
Centralise les prédictions du meilleur modèle de chaque tâche, isole les tweets mal classés et explique les causes d'erreur.

Causes communes identifiées :
- Tweets très courts → signal TF-IDF insuffisant
- Vocabulaire ambigu partagé entre CLAIM et REF
- Déséquilibre des classes (CONTEXT = 33 exemples seulement en Tâche 3)
- Langage informel ou métaphorique masquant le contenu scientifique

---

## Installation

```bash
pip install pandas scikit-learn xgboost
```

## Exécution

```bash
# Prétraitement et export
python 1-test_preprocessing.py
python 2-export_scitweets_cleaned.py

# Tâches de classification
python 3-classification.py
python 4.1-equilibrage\(upsampling\).py
python 4.2-equilibrage\(downsampling\).py

# Analyse des erreurs
python 6-analyse_erreurs.py

# Tâche 3 : ouvrir dans Jupyter
jupyter notebook 5-Classification-Claim_Ref_Context.ipynb
```

---

## Résultats clés

- **Tâche 1** : le SVM linéaire est le meilleur modèle pour SCI vs NON-SCI.
- **Tâche 2** : l'upsampling (SVM) surpasse le downsampling (NB) sur les données déséquilibrées.
- **Tâche 3** : la régression logistique atteint un F1-macro de **0.59** et une accuracy de **76 %**.
- **Difficulté principale** : la confusion entre CLAIM et REF, liée à la brièveté des tweets (médiane : 10 mots).
