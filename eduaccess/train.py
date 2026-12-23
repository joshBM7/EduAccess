"""Entraîne et compare des classifieurs, journalise tout dans MLflow, enregistre le modèle retenu."""
import json, os
from pathlib import Path
import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import yaml
from mlflow.models import infer_signature
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from .config import load_params
from .data import CAT, NUM, TARGET, build_dataset

EXPERIMENT = "EduAccess"
MODEL_NAME = "eduaccess-risk-model"
DEFAULT_URI = "sqlite:///mlflow.db"


def make_preprocessor():
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), NUM),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), CAT)])


def candidates(t):
    return {
        "baseline": DummyClassifier(strategy="most_frequent"),
        "logistic_regression": LogisticRegression(max_iter=t["lr_max_iter"], class_weight="balanced"),
        "random_forest": RandomForestClassifier(n_estimators=t["rf_n_estimators"],
                                                min_samples_leaf=t["rf_min_samples_leaf"],
                                                class_weight="balanced", random_state=t["seed"], n_jobs=-1),
    }


def dvc_data_md5(raw_dir="data/raw"):
    """Empreinte DVC des données brutes (fichier data/raw.dvc) : relie chaque run MLflow à une version des données."""
    f = Path(str(raw_dir).rstrip("/") + ".dvc")
    if f.exists():
        try:
            return yaml.safe_load(f.read_text())["outs"][0]["md5"]
        except Exception:
            return "inconnue"
    return "non-versionnée"


def fit_and_log(df, params, model_dir="models", tracking_uri=None):
    t, d = params["train"], params["data"]
    mlflow.set_tracking_uri(tracking_uri or os.getenv("MLFLOW_TRACKING_URI", DEFAULT_URI))
    mlflow.set_experiment(EXPERIMENT)
    X, y = df[NUM + CAT], df[TARGET]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=t["test_size"], stratify=y, random_state=t["seed"])

    with mlflow.start_run(run_name="training") as run:
        mlflow.log_params({f"data.{k}": v for k, v in d.items() if k in ("early_days",)})
        mlflow.log_params({f"train.{k}": v for k, v in t.items()})
        mlflow.set_tags({"dvc_data_md5": dvc_data_md5(d["raw_dir"]), "n_rows": str(len(df))})

        comparison = {}
        for name, clf in candidates(t).items():                  # 1 run enfant par modèle candidat
            with mlflow.start_run(run_name=name, nested=True):
                pipe = Pipeline([("prep", make_preprocessor()), ("clf", clf)])
                score = float(cross_val_score(pipe, Xtr, ytr, cv=t["cv"], scoring="f1").mean())
                mlflow.log_param("model", name)
                mlflow.log_metric("cv_f1", score)
                comparison[name] = round(score, 4)
        best = max((k for k in comparison if k != "baseline"), key=comparison.get)

        model = Pipeline([("prep", make_preprocessor()), ("clf", candidates(t)[best])]).fit(Xtr, ytr)
        pred, proba = model.predict(Xte), model.predict_proba(Xte)[:, 1]
        test = {"accuracy": round(float((pred == yte).mean()), 4),
                "precision": round(float(precision_score(yte, pred)), 4),
                "recall": round(float(recall_score(yte, pred)), 4),
                "f1": round(float(f1_score(yte, pred)), 4),
                "roc_auc": round(float(roc_auc_score(yte, proba)), 4)}
        metrics = {
            "selected_model": best, "cv_f1": comparison, "test": test,
            "confusion_matrix": confusion_matrix(yte, pred).tolist(),
            "n_train": int(len(Xtr)), "n_test": int(len(Xte)), "at_risk_rate": round(float(y.mean()), 4),
            "result_counts": df["final_result"].value_counts().to_dict(),
            "num_medians": {c: round(float(df[c].median()), 1) for c in NUM},
            "categories": {c: sorted(df[c].dropna().unique().tolist()) for c in CAT},
            "mlflow_run_id": run.info.run_id}

        mlflow.log_param("selected_model", best)
        mlflow.log_metrics({f"test_{k}": v for k, v in test.items()})
        mlflow.log_dict(metrics, "metrics.json")
        info = mlflow.sklearn.log_model(model, name="model", registered_model_name=MODEL_NAME,
                                        serialization_format="cloudpickle",
                                        signature=infer_signature(Xtr, model.predict_proba(Xtr)),
                                        input_example=Xtr.head(3))
        client = mlflow.MlflowClient()                           # alias « champion » -> dernière version
        versions = client.search_model_versions(f"name='{MODEL_NAME}'")
        latest = max(int(v.version) for v in versions)
        client.set_registered_model_alias(MODEL_NAME, "champion", str(latest))
        metrics["registered_version"] = latest

    out = Path(model_dir); out.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out / "model.joblib")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
    (out / "scores.json").write_text(json.dumps({"cv_f1": comparison, **test}, indent=2))   # métriques DVC
    return metrics


def train(data_dir, model_dir="models", params=None, tracking_uri=None):
    """Raccourci : construit le dataset depuis les CSV bruts puis entraîne (tests, corrigé du TP)."""
    params = load_params() if params is None else params
    params = {**params, "data": {**params["data"], "raw_dir": str(data_dir)}}   # le tag DVC suit les données réellement utilisées
    df = build_dataset(data_dir, early_days=params["data"]["early_days"])
    return fit_and_log(df, params, model_dir, tracking_uri)


if __name__ == "__main__":                                       # étape DVC « train »
    params = load_params()
    df = pd.read_csv(params["data"]["processed"])
    m = fit_and_log(df, params)
    print(json.dumps({k: m[k] for k in ("selected_model", "cv_f1", "test", "registered_version")}, indent=2))
