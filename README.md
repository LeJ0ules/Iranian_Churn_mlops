# Iranian Churn MLOps

**Vidéo** — https://drive.google.com/file/d/1fB-wdH8_RXLAS5xP-10WCsI6cBm11S-p/view?usp=sharing<br>
[Code GitHub](https://github.com/LeJ0ules/Iranian_Churn_mlops) · [MLflow sur DagsHub](https://dagshub.com/LeJ0ules/Iranian_Churn_mlops.mlflow)

## Membres et rôles

| Membre | Responsabilités | Contribution |
|---|---|---|
| Julio LEMOS GIL | Étapes 1 et 2 | Il a mis en place le socle du projet, adapté les scripts à Iranian Churn et comparé les réglages des modèles dans MLflow. |
| Abdoullah MUJEEBUR RAHAMAN | Étape 3 et README | Il a adapté et testé le DAG Airflow à trois tâches, puis documenté le pipeline et ses résultats dans le README. |
| Matisse MARCHAND | Étape 4, slide et gestion | Il a fait tourner le pipeline sur sa machine, lancé deux fois le DAG et documenté le mécanisme champion/challenger avec ses captures ([étape 4](ETAPE4_champion_challenger.md)) ; il prépare la slide de contribution et le rendu. |
| Dimitri LEROUX | Bonus et vidéo | Il prend en charge les bonus éventuels et la préparation de la vidéo de présentation. |

Cette répartition reste à confirmer collectivement.

## Objectifs et données

**Métier** — Repérer les clients susceptibles de quitter l’opérateur pour cibler les actions de fidélisation.<br>
**Technique** — Orchestrer un entraînement reproductible et promouvoir un modèle seulement s’il améliore le rappel du champion.

Le [jeu officiel Iranian Churn d’UCI](https://doi.org/10.24432/C5JW3Z) contient **3 150 clients et 14 colonnes**. La cible `Churn` compte **495 cas positifs (15,71 %)**.

```mermaid
flowchart LR
    P[prepare_data] --> T[train] --> R[register_if_better]
```

Airflow enchaîne les tâches. MLflow trace les paramètres, les métriques et les modèles. DagsHub héberge l’expérience `churn` et le registre partagé.

## Résultats

| Modèle | Recall | Précision | F1 | Accuracy | AUC |
|---|---:|---:|---:|---:|---:|
| Random Forest équilibré | 95,95 % | 66,98 % | 78,89 % | 91,96 % | 98,00 % |
| Régression logistique équilibrée | 87,84 % | 48,87 % | 62,80 % | 83,70 % | 92,83 % |
| Régression logistique non pondérée | 41,89 % | 76,54 % | 54,15 % | 88,89 % | 92,65 % |

Le rappel mesure la part des départs détectés. Il privilégie la réduction des faux négatifs, qui représentent des occasions de fidélisation manquées. La précision renseigne sur les contacts inutiles.

**Réglage de démonstration** — Random Forest, `class_weight=balanced`, `n_estimators=100`, `max_depth=8`, `test_size=0.3` stratifié et `random_state=42`. Sa confirmation définitive revient au groupe.

Les deux exécutions réelles ont terminé avec les trois tâches en succès. Airflow transmet le `run_id` exact via XCom. Chaque challenger a obtenu le même rappel que le champion préexistant. L’alias `champion` de `churn-model` est donc resté sur la **version 1**, sans création de version. Détail des deux lancements et explication : [ETAPE4_champion_challenger.md](ETAPE4_champion_challenger.md).

## Reproduire sur la machine pilote

Copier `.env.example` vers `.env` et renseigner localement les variables MLflow du groupe. Télécharger le [CSV UCI officiel](https://archive.ics.uci.edu/dataset/563/iranian%2Bchurn%2Bdataset), puis le placer sous `data/customer_churn.csv`.

```powershell
docker compose config --quiet
docker compose build airflow-worker
docker compose up --no-build airflow-init
docker compose up -d --no-build
```

Ouvrir [Airflow](http://localhost:8080/dags/churn_pipeline), activer le DAG si nécessaire et le déclencher avec `raw_file=data/customer_churn.csv`. Coordonner les lancements avec l’équipe car ils écrivent dans MLflow.

## Bonus 2 et 3

- **Streamlit** : `python -m streamlit run app.py` (installer `requirements-streamlit.txt`). L'application résout l'alias `champion` de `churn-model`, affiche sa version et prédit sur un échantillon du CSV local.
- **Airflow** : le formulaire Déclencher propose `model` (`rf` par défaut, `logreg` en alternative). Le run sélectionné est transmis par XCom et comparé selon le recall, sans modifier la règle de promotion.
- Validation sur la machine pilote et captures des deux bonus à réaliser.

## Difficultés et limites

Le DAG crédit a été adapté aux chemins et aux trois tâches du churn. La sélection du dernier run pouvait récupérer le modèle d’un autre entraînement. XCom relie la comparaison au run exact. Les **121 lignes du test identiques à des lignes d’entraînement** peuvent rendre les performances optimistes.

## Captures

**Airflow** — [Graphe](captures/01_airflow_graph.png) · [Journal du run 1](ETAPE4_champion_challenger.md#airflow--log-de-register_if_better-lancement-1-1614) · [Journal du run 2](captures/03_airflow_log_2.png) · [Formulaire](captures/04_airflow_trigger.png)<br>
**MLflow** — [Expérience churn](captures/05_mlflow_experiment.png) · [Comparaison](captures/06_mlflow_compare.png) · [Champion](captures/07_mlflow_champion.png)
