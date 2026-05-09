"""
=============================================================================
Script ML Tâche 1 : Classification SCI vs NON-SCI
=============================================================================
Ce script correspond aux étapes 4 et 5 de l'Étudiant 1.
Il prend le texte nettoyé, le transforme en nombres (TF-IDF), et entraîne 
un modèle pour prédire si un tweet est scientifique (1) ou non (0).

Comment l'exécuter :
--------------------
python tache1_classification.py
=============================================================================
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score

def main():
    print("🚀 DÉMARRAGE DE LA TÂCHE 1 (SCI vs NON-SCI)")

    # 1. Chargement des données nettoyées (le fichier généré à l'étape précédente)
    fichier_propre = "scitweets_cleaned_v1.tsv"
    print(f"\n⏳ Chargement du fichier '{fichier_propre}'...")
    
    try:
        df = pd.read_csv(fichier_propre, sep="\t", encoding="utf-8")
    except Exception as e:
        print(f"❌ Erreur de lecture : {e}")
        return

    # On s'assure qu'il n'y a pas de lignes vides générées par le nettoyage
    df = df.dropna(subset=['text_clean_advanced', 'science_related'])

    # -------------------------------------------------------------------
    # ÉTAPE 4 : Vectorisation TF-IDF
    # -------------------------------------------------------------------
    print("\n🔢 ÉTAPE 4 : Création de la matrice TF-IDF...")
    X_texte = df['text_clean_advanced']
    y_labels = df['science_related'] # La cible : 1 (SCI) ou 0 (NON-SCI)

    # On transforme le texte en vecteurs mathématiques (limité à 2000 mots pour la mémoire)
    vectorizer = TfidfVectorizer(max_features=2000)
    X_vecteurs = vectorizer.fit_transform(X_texte)

    print(f"✅ Matrice TF-IDF créée ! Taille du vocabulaire : {X_vecteurs.shape[1]} mots.")

    # Séparation 80% Entraînement / 20% Test
    X_train, X_test, y_train, y_test = train_test_split(X_vecteurs, y_labels, test_size=0.2, random_state=42)

    # -------------------------------------------------------------------
    # ÉTAPE 5 : Entraînement et Évaluation de plusieurs modèles
    # -------------------------------------------------------------------
    modeles = {
        "Naïve Bayes":     MultinomialNB(),
        "Decision Tree":   DecisionTreeClassifier(random_state=42),
        "Random Forest":   RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        "SVM":             SVC(kernel="linear", random_state=42),
    }

    resultats = []

    for nom, modele in modeles.items():
        print(f"\n{'='*60}")
        print(f"🧠 Modèle : {nom}")
        print('='*60)

        modele.fit(X_train, y_train)
        predictions = modele.predict(X_test)

        acc  = accuracy_score(y_test, predictions)
        f1   = f1_score(y_test, predictions, average="weighted")

        print("\n--- MATRICE DE CONFUSION ---")
        print(confusion_matrix(y_test, predictions))
        print("\n--- RAPPORT DE CLASSIFICATION (Précision, Rappel, F1) ---")
        print(classification_report(y_test, predictions))

        resultats.append({"Modèle": nom, "Accuracy": round(acc, 4), "F1-score (weighted)": round(f1, 4)})

    # -------------------------------------------------------------------
    # TABLEAU RÉCAPITULATIF
    # -------------------------------------------------------------------
    print(f"\n{'='*60}")
    print("📊 TABLEAU RÉCAPITULATIF DES MODÈLES")
    print('='*60)
    df_resultats = pd.DataFrame(resultats).sort_values("F1-score (weighted)", ascending=False)
    df_resultats.index = range(1, len(df_resultats) + 1)
    print(df_resultats.to_string())
    print(f"\n✅ Meilleur modèle : {df_resultats.iloc[0]['Modèle']} "
          f"(F1={df_resultats.iloc[0]['F1-score (weighted)']})")

if __name__ == "__main__":
    main()