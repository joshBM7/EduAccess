import json
import mlflow
import pandas as pd
from eduaccess.data import CAT, NUM
from eduaccess.train import EXPERIMENT, MODEL_NAME


def test_runs_are_tracked(workspace):
    mlflow.set_tracking_uri(workspace["uri"])
    exp = mlflow.get_experiment_by_name(EXPERIMENT)
    runs = mlflow.search_runs([exp.experiment_id])
    assert len(runs) == 4                                   # 1 run parent + 3 modèles candidats
    parent = runs[runs["tags.mlflow.runName"] == "training"].iloc[0]
    assert parent["metrics.test_f1"] > 0 and parent["params.train.cv"] == "5"
    assert parent["tags.dvc_data_md5"] == "non-versionnée"  # lien MLflow <-> DVC


def test_registry_champion_loadable(workspace):
    mlflow.set_tracking_uri(workspace["uri"])
    model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@champion")
    row = pd.DataFrame([{**{c: 0 for c in NUM}, **{c: "x" for c in CAT}}])
    assert 0 <= model.predict_proba(row)[0, 1] <= 1


def test_dvc_metrics_file(workspace):
    scores = json.loads((workspace["models"] / "scores.json").read_text())
    assert {"cv_f1", "f1", "recall", "roc_auc"} <= set(scores)
