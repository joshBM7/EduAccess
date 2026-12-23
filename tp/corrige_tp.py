"""Corrigé exécutable du TP EduAccess : `python tp/corrige_tp.py` (depuis la racine du projet)."""
import sys, tempfile
sys.path.insert(0, ".")
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from fastapi.testclient import TestClient
from eduaccess.data import CAT, NUM, TARGET, build_dataset, make_synthetic
from eduaccess.train import make_preprocessor, train

d = tempfile.mkdtemp()
make_synthetic(d, n=3000)

print("== Étape 1 ==")
df = build_dataset(d)
print(f"Q1. {len(df)} étudiants, taux at_risk = {df[TARGET].mean():.1%}")
print("Q2. NaN par colonne :\n", df[NUM + CAT].isna().sum()[lambda s: s > 0].to_string())
print("    -> Pas de clic = 0 clic (information réelle) ; une note absente = pas d'évaluation rendue : "
      "valeur inconnue, donc imputée par la médiane dans le Pipeline (apprise sur le train seulement).")

print("\n== Étape 2 ==")
e30, e250 = (build_dataset(d, early_days=x)["total_clicks"].sum() for x in (30, 250))
print(f"Q3. Clics cumulés : {e30:.0f} (30 j) vs {e250:.0f} (250 j).")
print("    -> Utiliser toute la période reviendrait à observer le futur : le modèle serait inutilisable pour intervenir à temps.")

print("\n== Étape 3 ==")
X, y = df[NUM + CAT], df[TARGET]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
models = {"baseline": DummyClassifier(strategy="most_frequent"),
          "logreg": LogisticRegression(max_iter=1000, class_weight="balanced"),
          "rf": RandomForestClassifier(n_estimators=200, min_samples_leaf=5, class_weight="balanced",
                                       random_state=42, n_jobs=-1)}
cv = {k: cross_val_score(Pipeline([("p", make_preprocessor()), ("c", m)]), Xtr, ytr, cv=5, scoring="f1").mean()
      for k, m in models.items()}
print("Q4/Q5. F1 CV :", {k: round(v, 3) for k, v in cv.items()})
print("    -> On choisit sur la validation croisée : le test set reste un juge impartial, utilisé une seule fois.")
print("    -> Le baseline prédit toujours la classe majoritaire (« réussite ») : son F1 sur la classe « à risque » vaut 0, c'est le plancher que tout modèle doit battre.")
best = max(("logreg", "rf"), key=cv.get)

print("\n== Étape 4 ==")
pipe = Pipeline([("p", make_preprocessor()), ("c", models[best])]).fit(Xtr, ytr)
pred = pipe.predict(Xte)
print("Modèle :", best); print(classification_report(yte, pred, target_names=["réussite", "à risque"]))
print("Confusion :\n", confusion_matrix(yte, pred), "| AUC =", round(roc_auc_score(yte, pipe.predict_proba(Xte)[:, 1]), 3))
print("Q6. Manquer un étudiant en difficulté (faux négatif) coûte le plus : on privilégie le RAPPEL (et le F1), "
      "quitte à accepter quelques fausses alertes, car un humain valide ensuite.")

print("\n== Étape 5 ==")
import os
uri = f"sqlite:///{d}/mlflow.db"
m = train(d, d + "/models", tracking_uri=uri); os.environ["MODEL_DIR"] = d + "/models"
from eduaccess.api import app
c = TestClient(app)
print("POST /predict ->", c.post("/predict", json={"total_clicks": 10, "active_days": 2}).json()["at_risk_probability"])
print("Q7. avg_score=250 ->", c.post("/predict", json={"avg_score": 250}).status_code,
      "(422 : validation Pydantic via Field(le=100))")

print("\n== Étape 6 ==")
print("Q8. tests/test_pipeline.py::test_no_future_leakage vérifie l'absence de fuite (clics à 30 j < clics à 250 j).")

print("\n== Étape 7 (DVC) ==")
print("Q9.  prepare : deps data/raw + code, param data.early_days, out data/processed/dataset.csv ;")
print("     train : deps dataset.csv + train.py, params train.*, outs model.joblib + metrics.json, metrics scores.json.")
print("Q10. 2e `dvc repro` : « Stage didn't change, skipping » — DVC compare les empreintes (md5) des deps/params/cmd (dvc.lock).")
print("Q11. Modifier rf_n_estimators (section train) relance seulement `train` ; `prepare` est ignoré car data.early_days n'a pas changé.")

print("\n== Étape 8 (MLflow) ==")
import mlflow, mlflow.sklearn
from eduaccess.train import EXPERIMENT, MODEL_NAME
mlflow.set_tracking_uri(uri)
runs = mlflow.search_runs([mlflow.get_experiment_by_name(EXPERIMENT).experiment_id])
print(f"Q12. {len(runs)} runs : 1 parent « training » (params, tag, métriques test, modèle, metrics.json) + 3 enfants (baseline, logreg, rf : cv_f1).")
print("Q13. Tag dvc_data_md5 :", runs['tags.dvc_data_md5'].dropna().unique()[0],"(ici données hors DVC ; dans le projet : md5 de data/raw.dvc = version exacte des données)")
champion = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@champion")
print("Q14. Modèle chargé depuis le registre (alias champion) :", type(champion.named_steps['clf']).__name__,
      "— versions, alias, rollback et traçabilité vers le run d'origine, sans copier de fichier.")

print("\n== Étape 9 (Docker) ==")
print("Q15. ./models est monté en lecture seule : l'API ne fait que lire le modèle produit par le pipeline (principe de moindre privilège).")
print("     Le profil `tools` exclut le service `pipeline` du `docker compose up` : il ne tourne que sur demande (docker compose run --rm pipeline).")
print("Bonus : un conteneur fige l'OS, Python et les dépendances -> même résultat sur toute machine.")
