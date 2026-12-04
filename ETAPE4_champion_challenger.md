# Étape 4 – Champion / challenger

**Objectif de l'énoncé** : le DAG `churn_pipeline` tourne de bout en bout et enregistre un champion ; une relance montre que le pipeline ne remplace pas un modèle par un modèle équivalent.

Lancements réalisés le 04/12/2026 sur la machine pilote (Matisse MARCHAND), avec `raw_file=data/customer_churn.csv` et le DAG du commit `537042b` (réglage retenu : Random Forest, `class_weight=balanced`, `n_estimators=100`, `max_depth=8`, `test_size=0.3`).

## Résultats des deux lancements

| Lancement Airflow | Run MLflow du challenger | Recall challenger | Recall champion (v1) | Décision |
|---|---|---:|---:|---|
| `manual__2026-12-04T15:14:44` (16:14) | `f2f82ae9a46045e48009bf5bc96a8d7b` | 0,959459 | 0,959459 | Le champion reste en service |
| `manual__2026-12-04T15:17:26` (16:17) | `3d580305b9704294a3d29635f0c74f44` | 0,959459 | 0,959459 | Le champion reste en service |

Les trois tâches (`prepare_data`, `train`, `register_if_better`) sont vertes dans les deux exécutions.

## Pourquoi le 2ᵉ lancement ne crée pas de nouvelle version

1. `train` entraîne le modèle et renvoie son `run_id` ; Airflow le transmet par XCom à `register_if_better`, qui compare donc exactement ce run et pas « le dernier run » de l'expérience.
2. `register_if_better` recharge le champion (`churn-model`, alias `champion`, version 1) et l'évalue sur le **même jeu de test** que le challenger (même fichier, même `test_size`, `random_state=42`, découpage stratifié).
3. La règle de promotion est stricte : `challenger > champion`. Le réglage, les données et la graine étant identiques, le challenger obtient exactement le même recall (0,959459). La condition est fausse : aucune version n'est enregistrée et l'alias reste sur la version 1.

Remplacer un modèle par un modèle équivalent n'apporterait rien et brouillerait la traçabilité du registre : le pipeline ne promeut que s'il y a un gain réel sur la métrique retenue (recall).

La version 1 de `churn-model` a été enregistrée le 04/12/2026 à 14:25, avant ces lancements : c'est pourquoi le premier lancement, lui non plus, ne la remplace pas.

## Captures

### Airflow – Graph du DAG après une exécution
![Graph du DAG](captures/01_airflow_graph.png)

### Airflow – Log de `register_if_better`, lancement 1 (16:14)
Extrait du log Airflow (heures en UTC) :

```
[2026-12-04 15:16:10] INFO - Challenger : run f2f82ae9a46045e48009bf5bc96a8d7b (recall = 0.959459)
[2026-12-04 15:16:19] INFO - Champion : version 1 (recall = 0.959459 sur les mêmes données)
[2026-12-04 15:16:19] INFO - Le champion reste en service.
[2026-12-04 15:16:20] INFO - Command exited with return code 0
```

### Airflow – Log de `register_if_better`, lancement 2 (16:17)
![Log du lancement 2](captures/03_airflow_log_2.png)

### Airflow – Formulaire Déclencher avec les paramètres
![Formulaire Déclencher](captures/04_airflow_trigger.png)

### MLflow – Expérience `churn` et ses runs
![Expérience churn](captures/05_mlflow_experiment.png)

### MLflow – Comparaison des 2 réglages (logreg-none / rf-balanced)
![Comparaison](captures/06_mlflow_compare.png)

Recall : 0,419 (logreg-none) contre 0,959 (rf-balanced). Le recall est la métrique retenue : un client parti non détecté (faux négatif) est une occasion de fidélisation perdue.

### MLflow – `churn-model` avec l'alias `champion`
![Champion](captures/07_mlflow_champion.png)
