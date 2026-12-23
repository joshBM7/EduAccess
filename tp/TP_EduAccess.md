# TP guidé — Du modèle à l'application : EduAccess
Module : Développement et déploiement d'applications intelligentes · Durée : 3 h 30

## Objectifs
À la fin du TP, vous saurez : (1) préparer des données éducatives sans fuite de données, (2) comparer deux classifieurs avec une validation croisée, (3) choisir une métrique adaptée à un problème déséquilibré/sensible, (4) exposer un modèle via une API FastAPI, (5) le tester avec pytest, (6) versionner données et pipeline avec DVC, (7) suivre les expériences et le registre de modèles avec MLflow, (8) conteneuriser l'ensemble avec Docker.

## Prérequis
Python 3.10+, bases de Pandas/Scikit-learn, `pip install -r requirements-dev.txt`, Git, Docker (pour l'étape 9).
Données : OULAD (https://analyse.kmi.open.ac.uk/open-dataset) dans `data/oulad/` — ou, sans connexion, données synthétiques de même schéma générées par `make_synthetic`.

## Étape 1 — Charger et explorer (20 min)
1. Générez les données : `from eduaccess.data import make_synthetic; make_synthetic("data/tp", n=3000)`.
2. Construisez la table : `df = build_dataset("data/tp")`.
3. **Q1.** Quelle est la taille du dataset et le taux d'étudiants « à risque » (`at_risk`) ?
4. **Q2.** Quelles colonnes contiennent des valeurs manquantes ? Pourquoi `total_clicks` manquant est remplacé par 0, mais `avg_score` manquant est laissé à l'imputation ?

## Étape 2 — Éviter la fuite de données (15 min)
1. Comparez `build_dataset(d, early_days=30)` et `build_dataset(d, early_days=250)`.
2. **Q3.** Que se passe-t-il pour `total_clicks` ? Pourquoi utiliser les 90 premiers jours seulement pour une détection *précoce* ?

## Étape 3 — Entraîner et comparer deux modèles (35 min)
1. Construisez un `Pipeline` (prétraitement + classifieur) pour `LogisticRegression` et `RandomForestClassifier`, avec `class_weight="balanced"`.
2. Évaluez chacun par `cross_val_score(..., cv=5, scoring="f1")` sur le jeu d'entraînement **uniquement**.
3. **Q4.** Quel modèle retenez-vous ? Pourquoi ne pas choisir sur le jeu de test ?
4. Comparez aussi à un `DummyClassifier`. **Q5.** Que vaut son F1 et que nous apprend-il ?

## Étape 4 — Évaluer (20 min)
1. Entraînez le modèle retenu sur tout le train, prédisez sur le test.
2. Calculez accuracy, precision, recall, F1, ROC-AUC et la matrice de confusion.
3. **Q6.** Dans ce contexte, quelle erreur est la plus coûteuse : manquer un étudiant en difficulté ou en signaler un à tort ? Quelle métrique privilégier ?

## Étape 5 — Exposer via une API (25 min)
1. Lancez `python -m eduaccess.generate` puis `dvc repro` (étape 7), puis `uvicorn eduaccess.api:app --reload`.
2. Ouvrez http://localhost:8000/docs et testez `POST /predict`.
3. **Q7.** Que renvoie l'API si `avg_score = 250` ? Quel mécanisme de FastAPI le garantit ?

## Étape 6 — Tester et déployer (25 min)
1. Lancez `pytest -q`. **Q8.** Quel test vérifie l'absence de fuite de données ?
2. Lancez l'interface : `streamlit run app/streamlit_app.py`.

## Étape 7 — Versionner données et pipeline avec DVC (25 min)
1. `git init && dvc init`, puis `python -m eduaccess.generate` et `dvc add data/raw`.
2. Ouvrez `dvc.yaml` et `params.yaml`. **Q9.** Quelles sont les dépendances, sorties et paramètres de chaque étape ?
3. Lancez `dvc repro`, puis relancez-le. **Q10.** Que se passe-t-il la 2e fois, et pourquoi ?
4. Changez `rf_n_estimators` dans `params.yaml`, relancez `dvc repro` puis `dvc metrics diff`. **Q11.** Quelle étape est relancée ? Laquelle est ignorée ?

## Étape 8 — Suivre les expériences avec MLflow (25 min)
1. `mlflow ui --backend-store-uri sqlite:///mlflow.db`, ouvrez http://localhost:5000, expérience « EduAccess ».
2. **Q12.** Combien de runs un `dvc repro` crée-t-il ? Que contiennent le run parent et les runs enfants ?
3. Comparez deux exécutions (changement de paramètre). **Q13.** Quel tag relie un run à la version exacte des données ?
4. Onglet *Models* : repérez `eduaccess-risk-model` et l'alias `champion`. Lancez l'API avec `MODEL_URI=models:/eduaccess-risk-model@champion`. **Q14.** Quel avantage par rapport à un fichier `model.joblib` ?

## Étape 9 — Conteneuriser avec Docker (20 min)
1. `docker compose up -d --build mlflow`, puis `docker compose run --rm pipeline` (exécute `dvc repro` dans un conteneur).
2. `docker compose up --build api ui` et ouvrez les ports 8000 et 8501.
3. **Q15.** Pourquoi le service `api` monte-t-il `./models` en lecture seule ? Quel est le rôle du profil `tools` ?

## Rendu
Réponses aux questions Q1–Q15 + capture de l'interface MLflow (runs comparés) + capture de l'interface Streamlit avec une prédiction + sortie de `dvc metrics diff`.
