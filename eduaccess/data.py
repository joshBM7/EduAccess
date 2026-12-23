"""Chargement, nettoyage et construction des features (schéma OULAD).

Fonctionne avec le vrai OULAD (https://analyse.kmi.open.ac.uk/open-dataset) :
fichiers studentInfo.csv, studentVle.csv, studentAssessment.csv, assessments.csv.
`make_synthetic` génère des fichiers de MÊME schéma pour les tests et la démo hors-ligne.
"""
from pathlib import Path
import numpy as np
import pandas as pd

KEY = ["code_module", "code_presentation", "id_student"]
NUM = ["num_of_prev_attempts", "studied_credits", "total_clicks",
       "active_days", "avg_score", "n_assessments"]
CAT = ["gender", "region", "highest_education", "imd_band", "age_band", "disability"]
TARGET = "at_risk"          # 1 = Fail ou Withdrawn, 0 = Pass ou Distinction
EARLY_DAYS = 90             # détection "précoce" : on n'utilise que les 90 premiers jours


def make_synthetic(out_dir, n=4000, seed=42):
    """Écrit 4 CSV au schéma OULAD avec un signal réaliste (engagement -> réussite)."""
    rng = np.random.default_rng(seed)
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    ids = np.arange(100000, 100000 + n)
    eng = rng.normal(size=n)                                  # engagement latent
    prev = rng.choice([0, 1, 2, 3], n, p=[.78, .15, .05, .02])
    credits = rng.choice([30, 60, 90, 120], n, p=[.1, .6, .2, .1])
    p = 1 / (1 + np.exp(-(-0.4 - 1.3 * eng + 0.5 * prev + 0.004 * (credits - 60))))
    risk = rng.random(n) < p
    final = np.where(risk, rng.choice(["Fail", "Withdrawn"], n, p=[.45, .55]),
                     rng.choice(["Pass", "Distinction"], n, p=[.82, .18]))
    info = pd.DataFrame({
        "code_module": rng.choice(["AAA", "BBB", "CCC", "DDD"], n),
        "code_presentation": rng.choice(["2013J", "2014B", "2014J"], n),
        "id_student": ids,
        "gender": rng.choice(["M", "F"], n),
        "region": rng.choice(["London Region", "Scotland", "South Region", "North Region", "Wales"], n),
        "highest_education": rng.choice(["A Level or Equivalent", "Lower Than A Level", "HE Qualification",
                                         "Post Graduate Qualification"], n, p=[.45, .35, .17, .03]),
        "imd_band": rng.choice(["0-10%", "10-20", "20-30%", "30-40%", "40-50%", "50-60%", "60-70%",
                                "70-80%", "80-90%", "90-100%", None], n),
        "age_band": rng.choice(["0-35", "35-55", "55<="], n, p=[.7, .29, .01]),
        "num_of_prev_attempts": prev, "studied_credits": credits,
        "disability": rng.choice(["N", "Y"], n, p=[.9, .1]),
        "final_result": final})
    # studentVle : quelques lignes de clics par étudiant
    days = np.clip(rng.poisson(np.exp(2.2 + 0.5 * eng)), 1, 40)
    rows = np.repeat(np.arange(n), days)
    vle = pd.DataFrame({
        "code_module": info.code_module.values[rows],
        "code_presentation": info.code_presentation.values[rows],
        "id_student": ids[rows], "id_site": rng.integers(1, 500, len(rows)),
        "date": rng.integers(-5, 250, len(rows)),
        "sum_click": rng.poisson(np.exp(1.3 + 0.3 * eng[rows])) + 1})
    # assessments + studentAssessment
    ass = pd.DataFrame({"code_module": ["AAA", "BBB", "CCC", "DDD"] * 3 * 3,
                        "code_presentation": np.repeat(["2013J", "2014B", "2014J"], 12),
                        "id_assessment": np.arange(1, 37), "assessment_type": "TMA",
                        "date": np.tile([30, 60, 90, 150], 9), "weight": 10})
    sa = []
    for i, r in info.iterrows():
        pool = ass[(ass.code_module == r.code_module) & (ass.code_presentation == r.code_presentation)]
        k = rng.integers(0, len(pool) + 1)
        if eng[i] < -1: k = min(k, 1)
        for _, a in pool.head(k).iterrows():
            sa.append((a.id_assessment, r.id_student, a.date + rng.integers(-3, 10), 0,
                       float(np.clip(rng.normal(65 + 12 * eng[i], 12), 0, 100))))
    sa = pd.DataFrame(sa, columns=["id_assessment", "id_student", "date_submitted", "is_banked", "score"])
    info.to_csv(out / "studentInfo.csv", index=False); vle.to_csv(out / "studentVle.csv", index=False)
    ass.to_csv(out / "assessments.csv", index=False); sa.to_csv(out / "studentAssessment.csv", index=False)
    return out


def build_dataset(data_dir, early_days=EARLY_DAYS):
    """Retourne un DataFrame 1 ligne = 1 étudiant inscrit à un module (features + cible)."""
    d = Path(data_dir)
    info = pd.read_csv(d / "studentInfo.csv").drop_duplicates(KEY)
    vle = pd.read_csv(d / "studentVle.csv", usecols=KEY + ["date", "sum_click"])
    ass = pd.read_csv(d / "assessments.csv", usecols=["code_module", "code_presentation", "id_assessment"])
    sa = pd.read_csv(d / "studentAssessment.csv", usecols=["id_assessment", "id_student", "date_submitted", "score"])
    vle = vle[vle["date"] <= early_days]                       # pas de fuite de données du futur
    clicks = vle.groupby(KEY).agg(total_clicks=("sum_click", "sum"), active_days=("date", "nunique")).reset_index()
    sa = sa[sa["date_submitted"] <= early_days].merge(ass, on="id_assessment")
    scores = sa.groupby(KEY).agg(avg_score=("score", "mean"), n_assessments=("score", "size")).reset_index()
    df = info.merge(clicks, on=KEY, how="left").merge(scores, on=KEY, how="left")
    for c in ["total_clicks", "active_days", "n_assessments"]:
        df[c] = df[c].fillna(0)                                # aucune activité = 0, pas "inconnu"
    df[TARGET] = df["final_result"].isin(["Fail", "Withdrawn"]).astype(int)
    df = df[df["final_result"].notna()]
    return df[KEY + NUM + CAT + ["final_result", TARGET]].reset_index(drop=True)
