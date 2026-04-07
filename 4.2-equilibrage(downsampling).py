import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB  # On change pour Naïve Bayes
from sklearn.utils import resample
from sklearn.metrics import classification_report, confusion_matrix

def main():
    print("🚀 DÉMARRAGE DE LA TÂCHE 2 (CLAIM/REF vs CONTEXT) - DOWNSAMPLING")

    df = pd.read_csv("scitweets_cleaned_v1.tsv", sep="\t", encoding="utf-8")
    df = df.dropna(subset=['text_clean_advanced'])

    df_sci = df[df['science_related'] == 1].copy()

    def creer_label_tache2(row):
        if row['scientific_claim'] == 1.0 or row['scientific_reference'] == 1.0:
            return 1
        return 0

    df_sci['label_tache2'] = df_sci.apply(creer_label_tache2, axis=1)

    # TF-IDF (On réduit le vocabulaire pour éviter de noyer le modèle)
    vectorizer = TfidfVectorizer(max_features=500) 
    X = vectorizer.fit_transform(df_sci['text_clean_advanced'])
    y = df_sci['label_tache2']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # -------------------------------------------------------------------
    # ⚙️ L'ÉQUILIBRAGE : DOWNSAMPLING (Sous-échantillonnage)
    # -------------------------------------------------------------------
    print("\n⚖️ Application du DOWNSAMPLING sur les données d'entraînement...")
    
    train_data = pd.DataFrame(X_train.toarray())
    train_data['label'] = y_train.values

    classe_0 = train_data[train_data['label'] == 0] # CONTEXT (Minoritaire)
    classe_1 = train_data[train_data['label'] == 1] # CLAIM / REF (Majoritaire)

    # On RÉDUIT la classe majoritaire (1) pour s'aligner sur la minoritaire (0)
    majoritaire_downsampled = resample(classe_1, 
                                     replace=False, # Sans remplacement cette fois !
                                     n_samples=len(classe_0), 
                                     random_state=42)

    train_data_equilibre = pd.concat([classe_0, majoritaire_downsampled])

    X_train_bal = train_data_equilibre.drop('label', axis=1).values
    y_train_bal = train_data_equilibre['label'].values

    print("--- Répartition APRÈS équilibrage (Données d'entraînement) ---")
    print(pd.Series(y_train_bal).value_counts())

    # -------------------------------------------------------------------
    # Entraînement et Évaluation
    # -------------------------------------------------------------------
    print("\n🧠 Entraînement du modèle (Naïve Bayes) sur les données réduites...")
    modele = MultinomialNB()
    modele.fit(X_train_bal, y_train_bal)

    predictions = modele.predict(X_test.toarray())

    print("\n✅ RÉSULTATS DE TA TÂCHE 2 :")
    print("\n--- MATRICE DE CONFUSION ---")
    print(confusion_matrix(y_test, predictions))

    print("\n--- RAPPORT DE CLASSIFICATION (Précision, Rappel, F1) ---")
    print(classification_report(y_test, predictions))

if __name__ == "__main__":
    main()