"""Tests hors ligne : pas d'écriture sur DagsHub et pas de serveur Airflow."""
import ast
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd

from app import ALIAS, MODEL_NAME, load_demo_data, predict_rows, resolve_champion


class BonusTests(unittest.TestCase):
    def test_resolve_champion(self):
        client = Mock()
        client.get_registered_model.return_value = SimpleNamespace(aliases={ALIAS: "3"})
        self.assertEqual(resolve_champion(client), "3")
        client.get_registered_model.assert_called_once_with(MODEL_NAME)
        client.get_registered_model.return_value = SimpleNamespace(aliases={})
        with self.assertRaises(ValueError):
            resolve_champion(client)

    def test_data_and_predictions(self):
        df = pd.DataFrame({"Call  Failure": [2, 4], "Customer Value": [10, 20], "Churn": [0, 1]})
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "raw.csv"
            df.to_csv(path, index=False)
            rows = load_demo_data(path)
        model = Mock()
        model.predict.return_value = [0, 1]
        X, result = predict_rows(model, rows)
        self.assertEqual(list(X.columns), ["Call  Failure", "Customer Value"])
        self.assertTrue(all(str(dtype) == "float64" for dtype in X.dtypes))
        self.assertEqual(result["Prédiction"].tolist(), ["Reste", "Départ"])
        model.predict.assert_called_once()

    def test_dag_parameter_static(self):
        dag_path = Path(__file__).resolve().parents[1] / "dags" / "churn_pipeline.py"
        source = dag_path.read_text(encoding="utf-8")
        ast.parse(source)
        self.assertIn('enum=["logreg", "rf"]', source)
        self.assertIn('env={"MODEL": "{{ params.model }}"}', source)
        self.assertIn('--model "$MODEL"', source)
        self.assertIn("ti.xcom_pull(task_ids='train')", source)
        self.assertIn("prepare >> check_drift() >> train >> register", source)


if __name__ == "__main__":
    unittest.main()
