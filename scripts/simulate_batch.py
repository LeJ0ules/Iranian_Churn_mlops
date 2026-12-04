"""simulate_batch.py - Fabrique un « nouveau lot » de clients pour la démonstration du monitoring.

  --mode normal : les mêmes clients, mélangés (aucune dérive attendue)
  --mode derive : baisse d'usage simulée, la durée d'appel (Seconds of Use) chute de 40 %
                  pour tous les clients ; l'écart dépasse largement le seuil de 0,2 écart-type.
Le fichier produit garde le format brut d'origine (mêmes noms de colonnes, sans index) :
il passe donc par prepare_data.py comme un vrai fichier reçu.
"""
import argparse

import pandas as pd

DRIFT_COLUMN = "Seconds of Use"
DRIFT_FACTOR = 0.6


def find_column(columns: pd.Index, name: str) -> str:
    """Retrouve une colonne sans retaper ses espaces (certains noms en contiennent deux)."""
    matches = [c for c in columns if " ".join(c.split()) == name]
    if len(matches) != 1:
        raise ValueError(f"Colonne {name!r} introuvable ou ambiguë : {matches}")
    return matches[0]


def make_batch(raw: pd.DataFrame, mode: str) -> pd.DataFrame:
    lot = raw.sample(frac=1, random_state=7).reset_index(drop=True)
    if mode == "derive":
        col = find_column(lot.columns, DRIFT_COLUMN)
        lot[col] = (lot[col] * DRIFT_FACTOR).round().astype(raw[col].dtype)
    return lot


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", default="data/customer_churn.csv")
    parser.add_argument("--mode", default="derive", choices=["normal", "derive"])
    parser.add_argument("--out", default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    out = args.out or f"data/lot_{args.mode}.csv"
    raw = pd.read_csv(args.raw)
    lot = make_batch(raw, args.mode)
    lot.to_csv(out, index=False)
    col = find_column(lot.columns, DRIFT_COLUMN)
    print(f"{len(lot)} clients, {DRIFT_COLUMN} moyen = {lot[col].mean():.0f} "
          f"(origine {raw[col].mean():.0f}), taux de churn = {lot['Churn'].mean():.1%} -> {out}")


if __name__ == "__main__":
    main()
