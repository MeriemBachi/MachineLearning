"""
=============================================================================
Tâche 3 : Classification multi-classes (CLAIM vs REF vs CONTEXT)
Étudiant 3 - L'Expert Multi-classes
=============================================================================
Objectif : Différencier 3 catégories parmi les tweets scientifiques :
           - CLAIM (affirmation)
           - REF (référence)
           - CONTEXT (contexte)

Dépendances : Attend le fichier de l'Étudiant 1 (scitweets_cleaned_v1.tsv)
=============================================================================
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

def main():
    print("=" * 60)
    print("TÂCHE 3 : CLAIM vs REF vs CONTEXT")
    print("=" * 60)

    # -------------------------------------------------------------------------
    # 1. CHARGEMENT (fichier de l'Étudiant 1)
    # -------------------------------------------------------------------------
    df = pd.read_csv("scitweets_cleaned_v1.tsv", sep="\t", encoding="utf-8")
    df = df.dropna(subset=['text_clean_advanced'])
    
    # -------------------------------------------------------------------------
    # 2. FILTRAGE : tweets scientifiques uniquement
    # -------------------------------------------------------------------------
    df_sci = df[df['science_related'] == 1].copy()
    print(f"Tweets scientifiques : {len(df_sci)}")
    
    # -------------------------------------------------------------------------
    # 3. CRÉATION DE LA CIBLE MULTI-CLASSES
    # -------------------------------------------------------------------------
    def creer_label(row):
        if row['scientific_claim'] == 1.0:
            return 1  # CLAIM
        elif row['scientific_reference'] == 1.0:
            return 2  # REF
        else:
            return 0  # CONTEXT
    
    df_sci['label'] = df_sci.apply(creer_label, axis=1)
    
    print("\nRépartition des classes :")
    print(df_sci['label'].value_counts().sort_index())
    
    # -------------------------------------------------------------------------
    # 4. VECTORISATION TF-IDF
    # -------------------------------------------------------------------------
    vectorizer = TfidfVectorizer(max_features=2000)
    X = vectorizer.fit_transform(df_sci['text_clean_advanced'])
    y = df_sci['label']
    
    # -------------------------------------------------------------------------
    # 5. SÉPARATION TRAIN/TEST (80/20)
    # -------------------------------------------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # -------------------------------------------------------------------------
    # 6. GRIDSEARCHCV POUR TROUVER LES MEILLEURS HYPERPARAMÈTRES
    # -------------------------------------------------------------------------
    print("\nRecherche des meilleurs hyperparamètres (GridSearchCV)...")
    
    # Grille des paramètres à tester
    param_grid = {
        'n_estimators': [100, 200, 300],      # nombre d'arbres
        'max_depth': [10, 20, None],          # profondeur maximale
        'min_samples_split': [2, 5, 10],      # échantillons min pour diviser
        'min_samples_leaf': [1, 2, 4]         # échantillons min dans une feuille
    }
    
    # Modèle Random Forest
    rf = RandomForestClassifier(random_state=42, n_jobs=-1)
    
    # GridSearchCV avec validation croisée 5-fold
    grid = GridSearchCV(
        estimator=rf,
        param_grid=param_grid,
        cv=5,                    # 5 plis de validation croisée
        scoring='f1_macro',      # optimisation sur F1-macro
        n_jobs=-1,
        verbose=1
    )
    
    grid.fit(X_train, y_train)
    
    # -------------------------------------------------------------------------
    # 7. MEILLEUR MODÈLE TROUVÉ
    # -------------------------------------------------------------------------
    print("\n🏆 Meilleurs paramètres trouvés :")
    for param, value in grid.best_params_.items():
        print(f"   {param}: {value}")
    
    print(f"\nMeilleur score F1-macro (validation) : {grid.best_score_:.4f}")
    
    meilleur_modele = grid.best_estimator_
    
    # -------------------------------------------------------------------------
    # 8. ÉVALUATION SUR LE JEU DE TEST
    # -------------------------------------------------------------------------
    y_pred = meilleur_modele.predict(X_test)
    
    print("\n--- MATRICE DE CONFUSION ---")
    print("(0=CONTEXT, 1=CLAIM, 2=REF)")
    print(confusion_matrix(y_test, y_pred))
    
    print("\n--- RAPPORT DE CLASSIFICATION ---")
    print(classification_report(y_test, y_pred, 
                                target_names=['CONTEXT', 'CLAIM', 'REF']))
    
    # -------------------------------------------------------------------------
    # 9. FEATURES IMPORTANCE (Bonus)
    # -------------------------------------------------------------------------
    print("\n--- TOP 10 FEATURES DISCRIMINANTES ---")
    feature_names = vectorizer.get_feature_names_out()
    importances = meilleur_modele.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    for i in range(min(10, len(indices))):
        idx = indices[i]
        print(f"{i+1}. '{feature_names[idx]}' : {importances[idx]:.4f}")
    
    # -------------------------------------------------------------------------
    # 10. SYNTHÈSE FINALE
    # -------------------------------------------------------------------------
    from sklearn.metrics import accuracy_score, f1_score
    
    print("\n" + "=" * 60)
    print("SYNTHÈSE TÂCHE 3")
    print("=" * 60)
    print(f"Accuracy  : {accuracy_score(y_test, y_pred):.4f}")
    print(f"F1-macro  : {f1_score(y_test, y_pred, average='macro'):.4f}")
    print(f"F1-weighted: {f1_score(y_test, y_pred, average='weighted'):.4f}")
    
    # Sauvegarde des prédictions pour le groupe
    results = pd.DataFrame({'y_true': y_test, 'y_pred': y_pred})
    results.to_csv("predictions_tache3.csv", index=False)
    print("\n✅ Prédictions sauvegardées dans 'predictions_tache3.csv'")

if __name__ == "__main__":
    main()