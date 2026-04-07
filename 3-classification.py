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
from sklearn.metrics import classification_report, confusion_matrix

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
    # ÉTAPE 5 : Entraînement et Évaluation du Modèle
    # -------------------------------------------------------------------
    print("\n🧠 ÉTAPE 5 : Entraînement du modèle (Naïve Bayes)...")
    
    # On utilise MultinomialNB (très efficace sur le texte TF-IDF)
    modele = MultinomialNB()
    
    # Variante possible vue en TP1 : Arbre de décision
    # modele = DecisionTreeClassifier(random_state=42)

    modele.fit(X_train, y_train)

    print("✅ Modèle entraîné ! Évaluation sur les 20% de données de test :")
    
    # Prédictions sur le test set
    predictions = modele.predict(X_test)

    # Affichage des résultats exigés par les professeurs
    print("\n--- MATRICE DE CONFUSION ---")
    print(confusion_matrix(y_test, predictions))

    print("\n--- RAPPORT DE CLASSIFICATION (Précision, Rappel, F1) ---")
    print(classification_report(y_test, predictions))

if __name__ == "__main__":
    main()