"""
=============================================================================
Script ML Tâche 2 : CLAIM/REF vs CONTEXT (L'Étudiant 2)
=============================================================================
Mission : 
1. Ne garder que les tweets scientifiques (science_related == 1).
2. Séparer le "dur" (CLAIM/REF -> 1) du "bavardage" (CONTEXT -> 0).
3. ÉQUILIBRER les données d'entraînement avec sklearn (Upsampling).
4. Entraîner et évaluer un modèle (ex: SVM linéaire).

Exécution : python 4-equilibrage_tache2.py
=============================================================================
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.utils import resample
from sklearn.metrics import classification_report, confusion_matrix

def main():
    print("🚀 DÉMARRAGE DE LA TÂCHE 2 (CLAIM/REF vs CONTEXT)")

    # 1. Chargement des données de l'Étudiant 1
    df = pd.read_csv("scitweets_cleaned_v1.tsv", sep="\t", encoding="utf-8")
    df = df.dropna(subset=['text_clean_advanced'])

    # 2. Filtrage : On ne garde QUE la science pour la Tâche 2
    df_sci = df[df['science_related'] == 1].copy()
    print(f"\n📊 Nombre de tweets scientifiques conservés : {len(df_sci)}")

    # 3. Création de la cible (Label) pour la Tâche 2
    # Si c'est un CLAIM (1.0) ou une REF (1.0), on le met dans la classe 1, sinon c'est du CONTEXT (0)
    def creer_label_tache2(row):
        if row['scientific_claim'] == 1.0 or row['scientific_reference'] == 1.0:
            return 1
        return 0

    df_sci['label_tache2'] = df_sci.apply(creer_label_tache2, axis=1)

    print("\n--- Déséquilibre AVANT équilibrage ---")
    print(df_sci['label_tache2'].value_counts())

    # 4. Vectorisation TF-IDF
    vectorizer = TfidfVectorizer(max_features=1500)
    X = vectorizer.fit_transform(df_sci['text_clean_advanced'])
    y = df_sci['label_tache2']

    # 5. Séparation Train / Test (80% / 20%)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # -------------------------------------------------------------------
    # ⚙️ TON EXPERTISE : L'ÉQUILIBRAGE (UPSAMPLING)
    # On équilibre UNIQUEMENT les données d'entraînement (X_train, y_train)
    # -------------------------------------------------------------------
    print("\n⚖️ Application de l'Upsampling sur les données d'entraînement...")
    
    # On remet X_train et y_train ensemble temporairement pour les mélanger
    train_data = pd.DataFrame(X_train.toarray())
    train_data['label'] = y_train.values

    # On sépare la classe majoritaire et minoritaire
    classe_0 = train_data[train_data['label'] == 0] # CONTEXT
    classe_1 = train_data[train_data['label'] == 1] # CLAIM / REF

    # On détermine qui est le plus grand pour s'aligner dessus
    if len(classe_0) > len(classe_1):
        majoritaire, minoritaire = classe_0, classe_1
    else:
        majoritaire, minoritaire = classe_1, classe_0

    # On "gonfle" la classe minoritaire pour qu'elle ait la même taille que la majoritaire
    minoritaire_upsampled = resample(minoritaire, 
                                     replace=True, 
                                     n_samples=len(majoritaire), 
                                     random_state=42)

    # On recolle le tout
    train_data_equilibre = pd.concat([majoritaire, minoritaire_upsampled])

    # On resépare le X et le y équilibrés
    X_train_bal = train_data_equilibre.drop('label', axis=1).values
    y_train_bal = train_data_equilibre['label'].values

    print("--- Répartition APRÈS équilibrage (Données d'entraînement) ---")
    print(pd.Series(y_train_bal).value_counts())

    # -------------------------------------------------------------------
    # 6. Entraînement et Évaluation
    # -------------------------------------------------------------------
    print("\n🧠 Entraînement du modèle SVM sur les données équilibrées...")
    # Le SVM Linéaire est souvent très fort pour la classification de texte complexe
    modele = SVC(kernel='linear', random_state=42)
    modele.fit(X_train_bal, y_train_bal)

    # Prédictions sur le set de test (qui lui, est resté naturel et déséquilibré !)
    predictions = modele.predict(X_test.toarray())

    print("\n✅ RÉSULTATS DE TA TÂCHE 2 :")
    print("\n--- MATRICE DE CONFUSION ---")
    print(confusion_matrix(y_test, predictions))

    print("\n--- RAPPORT DE CLASSIFICATION (Précision, Rappel, F1) ---")
    print(classification_report(y_test, predictions))

if __name__ == "__main__":
    main()