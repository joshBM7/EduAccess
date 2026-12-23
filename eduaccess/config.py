"""Lecture de params.yaml (source unique des hyperparamètres, suivie par DVC et loguée dans MLflow)."""
from pathlib import Path
import yaml

DEFAULTS = {
    "data": {"raw_dir": "data/raw", "processed": "data/processed/dataset.csv",
             "early_days": 90, "synthetic_n": 4000},
    "train": {"test_size": 0.2, "cv": 5, "seed": 42, "lr_max_iter": 1000,
              "rf_n_estimators": 200, "rf_min_samples_leaf": 5},
}


def load_params(path="params.yaml"):
    p = {k: dict(v) for k, v in DEFAULTS.items()}
    f = Path(path)
    if f.exists():
        for section, values in (yaml.safe_load(f.read_text()) or {}).items():
            p.setdefault(section, {}).update(values)
    return p
