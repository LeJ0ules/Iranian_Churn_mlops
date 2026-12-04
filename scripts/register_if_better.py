"""register_if_better.py - Champion / challenger : on ne remplace le modèle en service que s'il fait mieux.

Airflow indique le run du challenger. Sans identifiant, la CLI utilise le dernier run
terminé de l'expérience. Le champion est évalué sur le même jeu de test.
"""
import argparse
import math
import shutil

import mlflow
import pandas as pd
from dotenv import load_dotenv
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from sklearn.metrics import recall_score
from sklearn.model_selection import train_test_split

TARGET = "Churn"
EXPERIMENT = "churn"
MODEL_NAME = "churn-model"
METRIC = "recall"

load_dotenv()


def register_if_better(data_path, ref_path, test_size=0.3, *, run_id=None):
    client = MlflowClient()
    experiment = client.get_experiment_by_name(EXPERIMENT)
    if experiment is None:
        raise ValueError(f"Expérience MLflow introuvable : {EXPERIMENT}")

    if run_id is None:
        runs = client.search_runs(
            [experiment.experiment_id],
            filter_string="attributes.status = 'FINISHED'",
            order_by=["attributes.start_time DESC"],
            max_results=1,
        )
        if not runs:
            raise ValueError(f"Aucun run terminé dans l'expérience {EXPERIMENT}")
        challenger = runs[0]
    else:
        challenger = client.get_run(run_id)

    if challenger.info.experiment_id != experiment.experiment_id:
        raise ValueError(f"Le run {challenger.info.run_id} n'appartient pas à {EXPERIMENT}")
    if challenger.info.status != "FINISHED":
        raise ValueError(f"Le run {challenger.info.run_id} n'est pas terminé")

    challenger_score = challenger.data.metrics.get(METRIC)
    model_uri = challenger.data.tags.get("model_uri")
    if challenger_score is None or not math.isfinite(challenger_score) or not model_uri:
        raise ValueError(f"Le run {challenger.info.run_id} doit fournir {METRIC} et model_uri")

    logged_test_size = challenger.data.params.get("test_size")
    if run_id is not None and logged_test_size is None:
        raise ValueError(f"Le run {challenger.info.run_id} ne fournit pas test_size")
    if logged_test_size is not None:
        test_size = float(logged_test_size)
    if not 0 < test_size < 1:
        raise ValueError(f"test_size invalide pour le run {challenger.info.run_id}")

    print(f"Challenger : run {challenger.info.run_id} ({METRIC} = {challenger_score:.6f})")

    # L'absence du modèle ou de son alias permet d'initialiser le champion.
    try:
        registered_model = client.get_registered_model(MODEL_NAME)
    except MlflowException as exc:
        if exc.error_code != "RESOURCE_DOES_NOT_EXIST":
            raise
        registered_model = None
    champion_version = registered_model.aliases.get("champion") if registered_model else None

    if champion_version is None:
        print("Aucun champion : le challenger devient le premier champion.")
        better = True
    else:
        df = pd.read_csv(data_path, index_col=0)
        X = df.drop(columns=[TARGET]).astype("float64")
        y = df[TARGET]
        _, X_test, _, y_test = train_test_split(X, y, test_size=test_size,
                                                random_state=42, stratify=y)
        model = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}/{champion_version}")
        champion_score = recall_score(y_test, model.predict(X_test))
        print(f"Champion : version {champion_version} ({METRIC} = {champion_score:.6f} sur les mêmes données)")
        better = challenger_score > champion_score

    # 3. Décision
    if better:
        version = mlflow.register_model(model_uri, MODEL_NAME)
        client.set_registered_model_alias(MODEL_NAME, "champion", version.version)
        print(f"Nouveau champion : {MODEL_NAME} version {version.version}")
    else:
        print("Le champion reste en service.")

    # 4. Ces données deviennent la référence pour le prochain contrôle de dérive
    if ref_path is not None:
        shutil.copy(data_path, ref_path)
    return better


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/churn_clean.csv")
    parser.add_argument("--ref", default="data/reference.csv")
    parser.add_argument("--run-id", help="Identifiant exact du run challenger")
    parser.add_argument("--no-ref", action="store_true", help="Ne pas écrire la référence de dérive")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    register_if_better(args.data, None if args.no_ref else args.ref, run_id=args.run_id)
