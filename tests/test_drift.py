"""Tests hors ligne du bonus 1 (monitoring) : MLflow est simulé, rien n'est écrit sur DagsHub."""
import ast
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import check_drift
import simulate_batch

RAW = pd.DataFrame({
    "Call  Failure": [0, 2, 4, 6, 8, 10],
    "Seconds of Use": [1000, 2000, 3000, 4000, 5000, 6000],
    "Churn": [0, 0, 1, 0, 1, 0],
})


class DriftTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.dir = Path(self.folder.name)

    def tearDown(self):
        self.folder.cleanup()

    def clean(self, df, name):
        """Même format que prepare_data.py : CSV avec index."""
        path = self.dir / name
        df.to_csv(path)
        return str(path)

    def test_sans_reference_on_entraine_sans_mlflow(self):
        with patch.object(check_drift, "mlflow") as mlflow:
            self.assertTrue(check_drift.check_drift(self.clean(RAW, "new.csv"),
                                                    str(self.dir / "absente.csv"), 0.2))
        mlflow.start_run.assert_not_called()

    def test_meme_lot_pas_de_derive(self):
        ref = self.clean(RAW, "ref.csv")
        new = self.clean(simulate_batch.make_batch(RAW, "normal"), "new.csv")
        with patch.object(check_drift, "mlflow", MagicMock()) as mlflow:
            self.assertFalse(check_drift.check_drift(new, ref, 0.2))
        mlflow.set_experiment.assert_called_once_with("churn-monitoring")
        mlflow.set_tag.assert_any_call("decision", "rien à faire")
        logged = mlflow.log_metrics.call_args.args[0]
        self.assertIn("drift_Call_Failure", logged)  # double espace remplacé
        mlflow.log_metric.assert_any_call("churn_rate", RAW["Churn"].mean())

    def test_lot_derive_reentrainement(self):
        ref = self.clean(RAW, "ref.csv")
        lot = simulate_batch.make_batch(RAW, "derive")
        self.assertEqual(lot["Seconds of Use"].sum(), round(RAW["Seconds of Use"].sum() * 0.6))
        self.assertEqual(lot["Call  Failure"].sum(), RAW["Call  Failure"].sum())
        new = self.clean(lot, "new.csv")
        with patch.object(check_drift, "mlflow", MagicMock()) as mlflow:
            self.assertTrue(check_drift.check_drift(new, ref, 0.2))
        mlflow.set_tag.assert_any_call("variable_max", "Seconds of Use")
        mlflow.set_tag.assert_any_call("decision", "réentraîner")

    def test_find_column_tolere_les_doubles_espaces(self):
        self.assertEqual(simulate_batch.find_column(pd.Index(["Call  Failure"]), "Call Failure"),
                         "Call  Failure")
        with self.assertRaises(ValueError):
            simulate_batch.find_column(pd.Index(["Age"]), "Seconds of Use")

    def test_dag_contient_le_controle_de_derive(self):
        source = (ROOT / "dags" / "churn_pipeline.py").read_text(encoding="utf-8")
        ast.parse(source)
        self.assertIn("@task.short_circuit", source)
        self.assertIn('"drift_threshold": Param(', source)
        self.assertNotIn("--no-ref", source)
        self.assertIn('"model": Param(', source)  # bonus 3 conservé


if __name__ == "__main__":
    unittest.main()
