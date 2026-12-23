"""Étape DVC « prepare » : data/raw (CSV OULAD) -> data/processed/dataset.csv (1 ligne = 1 étudiant)."""
import sys
from pathlib import Path
from .config import load_params
from .data import build_dataset

if __name__ == "__main__":
    p = load_params()["data"]
    if not (Path(p["raw_dir"]) / "studentInfo.csv").exists():
        sys.exit(f"{p['raw_dir']}/studentInfo.csv introuvable : placez OULAD dans {p['raw_dir']} "
                 "ou lancez `python -m eduaccess.generate`.")
    df = build_dataset(p["raw_dir"], early_days=p["early_days"])
    Path(p["processed"]).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(p["processed"], index=False)
    print(f"{len(df)} lignes écrites dans {p['processed']}")
