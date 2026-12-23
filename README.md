# EduAccess — détection précoce des difficultés d'apprentissage
Application intelligente (ML + API + interface) basée sur OULAD, avec **DVC** (données + pipeline), **MLflow** (expériences + registre) et **Docker** (déploiement).
**Outil d'aide à l'analyse, pas un système de décision automatique.**

## Architecture
```
data/raw (CSV OULAD, versionné DVC) ──dvc repro──► prepare ─► data/processed/dataset.csv ─► train ─► models/ (+ MLflow)
                                                                                                   │
MLflow (runs, métriques, registre « champion ») ◄───────────────────────────────────────────────────┤
                                                                                   FastAPI :8000 ◄──┘──► Streamlit :8501
```
| Brique | Rôle |
|---|---|
| `dvc.yaml` + `params.yaml` | pipeline reproductible `prepare → train`, paramètres versionnés, métriques (`models/scores.json`) |
| `eduaccess/train.py` | compare Baseline / Rég. logistique / Random Forest ; 1 run MLflow parent + 3 enfants ; modèle enregistré, alias `champion` |
| `eduaccess/api.py` | FastAPI `/health`, `/metrics`, `/predict` ; modèle local ou `MODEL_URI` (registre MLflow) |
| `app/streamlit_app.py` | indicateurs + test d'une prédiction |
| `docker-compose.yml` | services `mlflow`, `api`, `ui` + `pipeline` (profil `tools`) |

## Démarrage rapide (local)
```bash
pip install -r requirements-dev.txt
git init && dvc init                              # une seule fois
python -m eduaccess.generate                      # données synthétiques (ou copiez OULAD dans data/raw/)
dvc add data/raw && git add data/raw.dvc data/.gitignore
dvc repro                                         # prepare -> train (journalisé dans MLflow)
dvc metrics show                                  # F1, recall, AUC...
mlflow ui --backend-store-uri sqlite:///mlflow.db # http://localhost:5000
uvicorn eduaccess.api:app --port 8000             # http://localhost:8000/docs
streamlit run app/streamlit_app.py                # http://localhost:8501
pytest -q                                         # 10 tests
```
Expérimenter : modifier `params.yaml` (ex. `rf_n_estimators: 400`) puis `dvc repro` ; comparer avec `dvc params diff` / `dvc metrics diff` et dans l'UI MLflow.

## Docker
```bash
docker compose up -d --build mlflow               # serveur MLflow  :5000
docker compose run --rm pipeline                  # dvc repro dans un conteneur -> runs dans MLflow
docker compose up --build api ui                  # API :8000 + UI :8501
```
Pour servir le modèle depuis le registre : décommenter `MODEL_URI` dans `docker-compose.yml`.

## Données réelles (OULAD)
https://analyse.kmi.open.ac.uk/open-dataset : placez `studentInfo.csv`, `studentVle.csv`, `studentAssessment.csv`, `assessments.csv` dans `data/raw/`, puis `dvc add data/raw` et `dvc repro`.
Stockage distant (optionnel) : `dvc remote add -d storage <chemin|s3://…>` puis `dvc push`.

## Choix méthodologiques
- `at_risk = 1` si `final_result ∈ {Fail, Withdrawn}` ; seules les 90 premiers jours servent (pas de fuite du futur).
- Imputation / encodage dans le `Pipeline` ; sélection par F1 en validation croisée ; test set utilisé une seule fois.
- Traçabilité : chaque run MLflow porte le tag `dvc_data_md5` (version exacte des données) et les paramètres de `params.yaml`.
- Limites : biais possibles liés aux variables démographiques ; usage indicatif uniquement.

## TP
`tp/TP_EduAccess.md` (énoncé) et `tp/corrige_tp.py` (corrigé exécutable).
