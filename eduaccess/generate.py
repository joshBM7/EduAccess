"""Génère des données synthétiques au schéma OULAD dans data/raw (si vous n'avez pas le vrai OULAD)."""
from .config import load_params
from .data import make_synthetic

if __name__ == "__main__":
    p = load_params()["data"]
    make_synthetic(p["raw_dir"], n=p["synthetic_n"])
    print(f"Données synthétiques écrites dans {p['raw_dir']} -> versionnez-les : dvc add {p['raw_dir']}")
