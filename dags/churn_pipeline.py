"""Orchestration Iranian Churn : préparer -> contrôler la dérive -> entraîner -> enregistrer si meilleur.

Le modèle est choisi au déclenchement (bonus 3). S'il n'y a pas de dérive par rapport aux
données du dernier entraînement, train et register_if_better sont sautés (bonus 1).
"""

import re
import sys

from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import Param, dag, task

BASE = "/opt/airflow"
sys.path.insert(0, f"{BASE}/scripts")  # pour importer check_drift depuis la tâche Python
CLEAN = "data/churn_clean.csv"
REFERENCE = "data/reference.csv"  # données du dernier entraînement, écrites par register_if_better


def extract_run_id(output):
    match = re.fullmatch(r"Run : ([0-9a-f]{32})", output.strip())
    if match is None:
        raise ValueError("Identifiant du run MLflow absent de la sortie de train.py")
    return match.group(1)


@dag(
    schedule=None,
    catchup=False,
    max_active_runs=1,
    tags=["mlops", "churn", "niveau-1"],
    params={
        "raw_file": Param(
            "data/customer_churn.csv",
            type="string",
            minLength=1,
            description="Chemin du CSV Iranian Churn dans le conteneur Airflow.",
        ),
        "model": Param(
            "rf",
            type="string",
            enum=["logreg", "rf"],
            description="Algorithme : logreg (régression logistique) ou rf (Random Forest).",
        ),
        "drift_threshold": Param(
            0.2,
            type="number",
            minimum=0,
            description="Seuil de dérive (en écarts-types) au-delà duquel on réentraîne.",
        ),
    },
)
def churn_pipeline():
    prepare = BashOperator(
        task_id="prepare_data",
        bash_command=f'python -u scripts/prepare_data.py --raw "$RAW_FILE" --out {CLEAN}',
        env={"RAW_FILE": "{{ params.raw_file }}"},
        append_env=True,
        cwd=BASE,
        do_xcom_push=False,
        skip_on_exit_code=None,
    )

    # Monitoring : renvoie False s'il n'y a pas de dérive -> les tâches suivantes sont sautées
    @task.short_circuit
    def check_drift(params=None):
        from check_drift import check_drift as compute

        return compute(f"{BASE}/{CLEAN}", f"{BASE}/{REFERENCE}", float(params["drift_threshold"]))

    train = BashOperator(
        task_id="train",
        bash_command=(
            f"python -u scripts/train.py --data {CLEAN} "
            '--model "$MODEL" --class_weight balanced --test_size 0.3 --n_estimators 100 --max_depth 8'
        ),
        env={"MODEL": "{{ params.model }}"},
        append_env=True,
        cwd=BASE,
        output_processor=extract_run_id,
        do_xcom_push=True,
        skip_on_exit_code=None,
    )

    register = BashOperator(
        task_id="register_if_better",
        bash_command=(
            f"python -u scripts/register_if_better.py --data {CLEAN} "
            f'--run-id "$CHALLENGER_RUN_ID" --ref {REFERENCE}'
        ),
        env={"CHALLENGER_RUN_ID": "{{ ti.xcom_pull(task_ids='train') }}"},
        append_env=True,
        cwd=BASE,
        do_xcom_push=False,
        skip_on_exit_code=None,
    )

    prepare >> check_drift() >> train >> register


churn_pipeline()
