"""
=============================================================================
Script ML Tâche 4 : Analyse des erreurs de classification
=============================================================================
Centralise les prédictions des 3 tâches, isole les tweets mal classés
et explique pourquoi le modèle s'est trompé.

Tâche 1 : SCI vs NON-SCI          → SVM linéaire (meilleur modèle T1)
Tâche 2 : CLAIM/REF vs CONTEXT    → SVM linéaire + upsampling
Tâche 3 : CLAIM / REF / CONTEXT   → Régression logistique (meilleur F1-macro)

Exécution : python 6-analyse_erreurs.py
=============================================================================
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.utils import resample
from sklearn.metrics import classification_report


# ──────────────────────────────────────────────────────────────────────────────
# Chargement unique des données
# ──────────────────────────────────────────────────────────────────────────────
def charger_donnees():
    df = pd.read_csv("scitweets_cleaned_v1.tsv", sep="\t", encoding="utf-8")
    df = df.dropna(subset=['text_clean_advanced', 'science_related'])
    return df


def afficher_erreurs(titre, df_erreurs, n=6):
    print(f"\n{'─'*70}")
    print(f"  {titre} — {n} tweets mal classés")
    print(f"{'─'*70}")
    for i, (_, row) in enumerate(df_erreurs.head(n).iterrows(), 1):
        print(f"\n  [{i}] Tweet original :")
        print(f"      « {row['text'][:120]}{'…' if len(row['text']) > 120 else ''} »")
        print(f"      Réel : {row['label_reel']}  |  Prédit : {row['label_predit']}")
        print(f"      Explication : {row['explication']}")


# ──────────────────────────────────────────────────────────────────────────────
# TÂCHE 1 : SCI vs NON-SCI
# ──────────────────────────────────────────────────────────────────────────────
def analyser_tache1(df):
    print("\n" + "="*70)
    print("  TÂCHE 1 — SCI vs NON-SCI  (SVM linéaire)")
    print("="*70)

    vec = TfidfVectorizer(max_features=2000)
    X = vec.fit_transform(df['text_clean_advanced'])
    y = df['science_related']

    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X, y, df.index, test_size=0.2, random_state=42
    )

    modele = SVC(kernel='linear', random_state=42)
    modele.fit(X_train, y_train)
    predictions = modele.predict(X_test)

    print("\nRapport de classification :")
    print(classification_report(y_test, predictions, target_names=['NON-SCI', 'SCI']))

    masque_erreurs = predictions != y_test.values
    df_test = df.loc[idx_test].copy()
    df_test['label_reel']   = y_test.values
    df_test['label_predit'] = predictions
    df_erreurs = df_test[masque_erreurs].copy()

    def expliquer_t1(row):
        if row['label_reel'] == 0 and row['label_predit'] == 1:
            return ("Faux positif : le tweet contient du vocabulaire médical/scientifique "
                    "sans être réellement scientifique (mots courants hors contexte).")
        return ("Faux négatif : le tweet scientifique utilise un langage courant ou "
                "informel qui masque son contenu scientifique au modèle TF-IDF.")

    df_erreurs['label_reel']    = df_erreurs['label_reel'].map({0: 'NON-SCI', 1: 'SCI'})
    df_erreurs['label_predit']  = df_erreurs['label_predit'].map({0: 'NON-SCI', 1: 'SCI'})
    df_erreurs['explication']   = df_erreurs.apply(expliquer_t1, axis=1)

    afficher_erreurs("TÂCHE 1", df_erreurs)
    return len(df_erreurs)


# ──────────────────────────────────────────────────────────────────────────────
# TÂCHE 2 : CLAIM/REF vs CONTEXT  (upsampling + SVM)
# ──────────────────────────────────────────────────────────────────────────────
def analyser_tache2(df):
    print("\n" + "="*70)
    print("  TÂCHE 2 — CLAIM/REF vs CONTEXT  (SVM + upsampling)")
    print("="*70)

    df_sci = df[df['science_related'] == 1].copy()

    def creer_label(row):
        return 1 if (row['scientific_claim'] == 1.0 or row['scientific_reference'] == 1.0) else 0

    df_sci['label_tache2'] = df_sci.apply(creer_label, axis=1)

    vec = TfidfVectorizer(max_features=1500)
    X = vec.fit_transform(df_sci['text_clean_advanced'])
    y = df_sci['label_tache2']

    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X, y, df_sci.index, test_size=0.2, random_state=42
    )

    # Upsampling (identique à 4.1)
    train_data = pd.DataFrame(X_train.toarray())
    train_data['label'] = y_train.values
    c0 = train_data[train_data['label'] == 0]
    c1 = train_data[train_data['label'] == 1]
    maj, min_ = (c1, c0) if len(c1) >= len(c0) else (c0, c1)
    min_up = resample(min_, replace=True, n_samples=len(maj), random_state=42)
    equilibre = pd.concat([maj, min_up])
    X_train_bal = equilibre.drop('label', axis=1).values
    y_train_bal = equilibre['label'].values

    modele = SVC(kernel='linear', random_state=42)
    modele.fit(X_train_bal, y_train_bal)
    predictions = modele.predict(X_test.toarray())

    print("\nRapport de classification :")
    print(classification_report(y_test, predictions, target_names=['CONTEXT', 'CLAIM/REF']))

    masque_erreurs = predictions != y_test.values
    df_test = df_sci.loc[idx_test].copy()
    df_test['label_reel']   = y_test.values
    df_test['label_predit'] = predictions
    df_erreurs = df_test[masque_erreurs].copy()

    def expliquer_t2(row):
        if row['label_reel'] == 0 and row['label_predit'] == 1:
            return ("Faux positif : tweet de contexte scientifique contenant des "
                    "formulations assertives proches d'une affirmation (CLAIM).")
        return ("Faux négatif : CLAIM/REF exprimé de façon implicite ou avec peu "
                "de mots discriminants après nettoyage du texte.")

    df_erreurs['label_reel']   = df_erreurs['label_reel'].map({0: 'CONTEXT', 1: 'CLAIM/REF'})
    df_erreurs['label_predit'] = df_erreurs['label_predit'].map({0: 'CONTEXT', 1: 'CLAIM/REF'})
    df_erreurs['explication']  = df_erreurs.apply(expliquer_t2, axis=1)

    afficher_erreurs("TÂCHE 2", df_erreurs)
    return len(df_erreurs)


# ──────────────────────────────────────────────────────────────────────────────
# TÂCHE 3 : Multi-classes CLAIM / REF / CONTEXT  (Régression logistique)
# ──────────────────────────────────────────────────────────────────────────────
def analyser_tache3(df):
    print("\n" + "="*70)
    print("  TÂCHE 3 — CLAIM / REF / CONTEXT  (Régression logistique)")
    print("="*70)

    df_sci = df[df['science_related'] == 1].copy()
    df_sci = df_sci.dropna(subset=['text_clean_advanced'])

    def creer_label(row):
        if row['scientific_claim'] == 1.0:
            return 1   # CLAIM
        elif row['scientific_reference'] == 1.0:
            return 2   # REF
        return 0       # CONTEXT

    df_sci['label'] = df_sci.apply(creer_label, axis=1)

    vec = TfidfVectorizer(max_features=667)
    X = vec.fit_transform(df_sci['text_clean_advanced'])
    y = df_sci['label']

    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X, y, df_sci.index, test_size=0.2, random_state=42, stratify=y
    )

    modele = LogisticRegression(C=0.5, max_iter=1000, random_state=42,
                                 class_weight='balanced', n_jobs=-1)
    modele.fit(X_train, y_train)
    predictions = modele.predict(X_test)

    print("\nRapport de classification :")
    print(classification_report(y_test, predictions,
                                 target_names=['CONTEXT', 'CLAIM', 'REF']))

    masque_erreurs = predictions != y_test.values
    df_test = df_sci.loc[idx_test].copy()
    df_test['label_reel']   = y_test.values
    df_test['label_predit'] = predictions
    df_erreurs = df_test[masque_erreurs].copy()

    noms = {0: 'CONTEXT', 1: 'CLAIM', 2: 'REF'}

    def expliquer_t3(row):
        r, p = row['label_reel'], row['label_predit']
        if r == 1 and p == 2:
            return ("CLAIM confondu avec REF : la frontière sémantique est floue "
                    "entre une affirmation et une citation dans un tweet court.")
        if r == 2 and p == 1:
            return ("REF confondu avec CLAIM : la référence est formulée comme "
                    "une assertion directe, sans marqueur de citation explicite.")
        if r == 0:
            return ("CONTEXT mal classé : le tweet de contexte contient des mots "
                    "discriminants habituellement liés à un CLAIM ou une REF.")
        return ("CLAIM/REF confondu avec CONTEXT : tweet trop court ou trop "
                "générique pour être distingué du contexte scientifique.")

    df_erreurs['label_reel']   = df_erreurs['label_reel'].map(noms)
    df_erreurs['label_predit'] = df_erreurs['label_predit'].map(noms)
    df_erreurs['explication']  = df_erreurs.apply(expliquer_t3, axis=1)

    afficher_erreurs("TÂCHE 3", df_erreurs)
    return len(df_erreurs)


# ──────────────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────────────
def main():
    print("🔍 TÂCHE 4 — ANALYSE DES ERREURS DE CLASSIFICATION")

    df = charger_donnees()
    print(f"   Données chargées : {len(df)} tweets")

    n1 = analyser_tache1(df)
    n2 = analyser_tache2(df)
    n3 = analyser_tache3(df)

    print("\n" + "="*70)
    print("  RÉSUMÉ GLOBAL")
    print("="*70)
    print(f"  Tâche 1 — erreurs totales : {n1}")
    print(f"  Tâche 2 — erreurs totales : {n2}")
    print(f"  Tâche 3 — erreurs totales : {n3}")
    print("\n  Causes communes identifiées :")
    print("  • Tweets courts → peu de signal lexical pour TF-IDF")
    print("  • Vocabulaire ambigu partagé entre classes (ex. CLAIM ↔ REF)")
    print("  • Déséquilibre des classes, surtout CONTEXT (33 exemples en T3)")
    print("  • Langage informel ou métaphorique masquant le contenu scientifique")


if __name__ == "__main__":
    main()
