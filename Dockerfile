FROM python:3.11-slim AS base
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# --- Étape « pipeline » : exécute `dvc repro` (prepare -> train) et journalise dans MLflow
FROM base AS pipeline
RUN pip install --no-cache-dir "dvc>=3.50"
COPY . .
CMD ["dvc", "repro"]

# --- Étape « serve » : API FastAPI + interface Streamlit (même image, commandes différentes)
FROM base AS serve
COPY eduaccess ./eduaccess
COPY app ./app
COPY models ./models
EXPOSE 8000 8501
CMD ["uvicorn", "eduaccess.api:app", "--host", "0.0.0.0", "--port", "8000"]
