"""
=============================================================================
Script de PRODUCTION : Nettoyage et Exportation du dataset (Format TSV)
=============================================================================

Ce script charge le dataset brut complet, applique la tuyauterie de 
nettoyage NLP, et exporte un fichier TSV (séparateur tabulation) prêt à l'emploi.
Toutes les colonnes de labels originales sont conservées.

Comment l'exécuter (depuis le terminal) :
-----------------------------------------
1. Usage standard :
   python export_scitweets_cleaned.py --input "scitweets_export.tsv"

2. Personnaliser le nom du fichier de sortie :
   python export_scitweets_cleaned.py --input "scitweets_export.tsv" --output "dataset_propre.tsv"
=============================================================================
"""

import argparse
import pandas as pd
from pathlib import Path

# Importation du module de nettoyage de l'Étudiant 1
from scitweets.tweet_preprocessing import apply_cleaning_configs

def main():
    # 1. Configuration des arguments en ligne de commande
    parser = argparse.ArgumentParser(description="Nettoie le corpus SciTweets et exporte un TSV complet.")
    parser.add_argument("--input", required=True, help="Chemin vers le fichier brut (.tsv ou .csv)")
    # Changement ici : le fichier par défaut est un .tsv
    parser.add_argument("--output", default="scitweets_cleaned_v1.tsv", help="Nom du fichier de sortie (.tsv)")
    parser.add_argument("--text-col", default="text", help="Nom de la colonne contenant le texte (défaut: text)")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    # 2. Vérification de l'existence du fichier
    if not input_path.is_file():
        print(f"❌ Erreur : Le fichier '{input_path}' est introuvable.")
        return

    print(f"⏳ 1. Chargement des données brutes depuis '{input_path}'...")
    
    # 3. Lecture du fichier (détection automatique TSV/CSV)
    sep_entree = "\t" if input_path.suffix.lower() == ".tsv" else ","
    try:
        df = pd.read_csv(input_path, sep=sep_entree, encoding="utf-8")
    except Exception as e:
        print(f"❌ Erreur de lecture : {e}")
        return

    if args.text_col not in df.columns:
        print(f"❌ Erreur : La colonne texte '{args.text_col}' n'existe pas dans ce fichier.")
        return

    # 4. Définition des niveaux de nettoyage
    configs = {
        "text_clean_social": ["social"],
        "text_clean_standard": ["standard"],
        "text_clean_advanced": ["standard", "lemma_stop"],
        "text_clean_with_emojis": ["emoji", "standard"],
    }

    print("⏳ 2. Application du nettoyage NLP en cours (Veuillez patienter)...")
    
    # 5. Nettoyage massif
    df_cleaned = apply_cleaning_configs(
        df,
        text_col=args.text_col,
        configs=configs,
        lemma_backend="nltk",
        stop_lang="english",
        keep_stopwords=("not", "no", "how")
    )

    print(f"⏳ 3. Sauvegarde du résultat dans '{output_path}' avec séparateur TABULATION...")
    
    # 6. Sauvegarde en TSV (séparateur tabulation ajouté ici : sep="\t")
    df_cleaned.to_csv(output_path, sep="\t", index=False, encoding="utf-8-sig")

    print(f"✅ SUCCÈS ! {len(df_cleaned)} lignes traitées.")
    print("🚀 Le fichier .tsv est prêt pour l'ensemble du groupe.")

if __name__ == "__main__":
    main()