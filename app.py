"""Bonus 2 : prédictions avec le champion MLflow d'Iranian Churn."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "customer_churn.csv"
TARGET = "Churn"
MODEL_NAME = "churn-model"
ALIAS = "champion"


def resolve_champion(client):
    """Résout l'alias avec la même API Registry que register_if_better.py."""
    registered = client.get_registered_model(MODEL_NAME)
    version = registered.aliases.get(ALIAS)
    if version is None:
        raise ValueError("Aucun alias champion dans le Registry.")
    return str(version)


def load_demo_data(path=DATA):
    df = pd.read_csv(path)
    if df.empty or TARGET not in df.columns:
        raise ValueError("CSV vide ou colonne Churn absente.")
    if df.isna().any().any() or not set(df[TARGET].unique()) <= {0, 1}:
        raise ValueError("Données manquantes ou cible invalide.")
    return df


def predict_rows(model, rows):
    # Même schéma que train.py : ordre et noms d'origine, sans cible, float64.
    X = rows.drop(columns=[TARGET]).astype("float64")
    predictions = model.predict(X)
    result = pd.DataFrame({
        "Churn réel": rows[TARGET].astype(int).to_numpy(),
        "Churn prédit": predictions,
    }, index=rows.index)
    result["Prédiction"] = result["Churn prédit"].map({0: "Reste", 1: "Départ"})
    result.index.name = "Ligne CSV (index)"
    return X, result


def main():
    import os

    import mlflow
    import streamlit as st
    from dotenv import load_dotenv
    from mlflow.tracking import MlflowClient

    st.set_page_config(page_title="Iranian Churn – Champion", page_icon="📊", layout="wide")
    st.title("Iranian Churn – Prédiction du churn")
    st.caption("Bonus 2 · Modèle MLflow enregistré sur DagsHub")
    load_dotenv(ROOT / ".env")

    if not os.getenv("MLFLOW_TRACKING_URI"):
        st.error("Renseigne MLFLOW_TRACKING_URI dans le fichier .env du projet.")
        st.stop()

    # Chaque réexécution résout l'alias à nouveau. Le chargement par version
    # garantit que le modèle utilisé correspond à la version affichée.
    st.button("Actualiser le champion")
    try:
        version = resolve_champion(MlflowClient())
    except Exception as exc:
        st.error(f"Impossible de résoudre le champion ({type(exc).__name__}). "
                 "Vérifie la connexion DagsHub, les identifiants et l'alias champion.")
        st.stop()

    c1, c2, c3 = st.columns(3)
    c1.metric("Modèle", MODEL_NAME)
    c2.metric("Alias", ALIAS)
    c3.metric("Version", version)
    model_uri = f"models:/{MODEL_NAME}/{version}"
    st.caption(f"Modèle chargé depuis le Registry : {model_uri}")

    try:
        data = load_demo_data()
    except Exception as exc:
        st.error(f"CSV local indisponible ou invalide ({type(exc).__name__}). "
                 "Vérifie data/customer_churn.csv.")
        st.stop()

    n = st.number_input("Nombre de clients à prédire", min_value=1,
                        max_value=min(30, len(data)), value=min(10, len(data)), step=1)
    rows = data.sample(n=int(n), random_state=42)

    try:
        with st.spinner("Chargement du champion et prédictions…"):
            model = mlflow.pyfunc.load_model(model_uri)
            X, results = predict_rows(model, rows)
    except Exception as exc:
        st.error(f"Chargement ou prédiction impossible ({type(exc).__name__}). "
                 "Vérifie les accès aux artefacts MLflow et les versions des dépendances.")
        st.stop()

    st.subheader("Résultats des prédictions")
    st.metric("Clients prédits à risque", f"{int((results['Churn prédit'] == 1).sum())} / {len(results)}")
    st.dataframe(results, use_container_width=True)
    with st.expander("Variables envoyées au modèle"):
        st.dataframe(X, use_container_width=True)
    st.info("0 = client conservé ; 1 = client parti. Ces lignes proviennent du jeu historique : "
            "ce tableau démontre l'inférence, pas une évaluation indépendante du modèle.")


if __name__ == "__main__":
    main()
