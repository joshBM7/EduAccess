"""Interface EduAccess : indicateurs du modèle + test d'une prédiction (via l'API)."""
import os
import pandas as pd
import requests
import streamlit as st

API = os.getenv("API_URL", "http://localhost:8000")
st.set_page_config(page_title="EduAccess", page_icon="🎓", layout="wide")
st.title("🎓 EduAccess — détection précoce des difficultés d'apprentissage")
st.caption("Outil d'aide à l'analyse : il ne remplace pas le jugement de l'équipe pédagogique.")

try:
    response = requests.get(f"{API}/metrics", timeout=5)
except requests.exceptions.RequestException:
    st.error(f"API injoignable sur {API}. Lancez : `uvicorn eduaccess.api:app --port 8000`")
    st.stop()

if not response.ok:
    try:
        body = response.json()
    except ValueError:
        body = {}
    detail = body.get("detail", response.text) if isinstance(body, dict) else response.text
    st.error(f"Métriques indisponibles : {detail}. Lancez `docker compose run --rm pipeline`.")
    st.stop()

try:
    metrics = response.json()
except ValueError:
    st.error("L'API a renvoyé une réponse invalide pour les métriques.")
    st.stop()

if not isinstance(metrics, dict) or "test" not in metrics:
    st.error("Les métriques d'entraînement sont absentes ou incomplètes. Relancez `docker compose run --rm pipeline`.")
    st.stop()

tab1, tab2 = st.tabs(["📊 Indicateurs", "🔍 Tester une prédiction"])

with tab1:
    t = metrics["test"]
    c = st.columns(5)
    for col, k in zip(c, ["accuracy", "precision", "recall", "f1", "roc_auc"]):
        col.metric(k.upper(), t[k])
    st.write(f"Modèle retenu : **{metrics['selected_model']}** — taux d'étudiants à risque : "
             f"**{metrics['at_risk_rate']:.0%}**")
    left, right = st.columns(2)
    left.subheader("Comparaison des modèles (F1, validation croisée)")
    left.bar_chart(pd.Series(metrics["cv_f1"]))
    right.subheader("Résultats finaux des étudiants")
    right.bar_chart(pd.Series(metrics["result_counts"]))
    cm = pd.DataFrame(metrics["confusion_matrix"], index=["Réel : réussite", "Réel : à risque"],
                      columns=["Prédit : réussite", "Prédit : à risque"])
    st.subheader("Matrice de confusion (jeu de test)")
    st.dataframe(cm)

with tab2:
    cats, med = metrics["categories"], metrics["num_medians"]
    with st.form("form"):
        a, b, c = st.columns(3)
        prev = a.number_input("Tentatives précédentes", 0, 10, 0)
        credits = a.number_input("Crédits étudiés", 0, 700, int(med["studied_credits"]), step=30)
        clicks = a.number_input("Clics totaux (90 premiers jours)", 0, 100000, int(med["total_clicks"]))
        days = b.number_input("Jours actifs", 0, 365, int(med["active_days"]))
        score = b.number_input("Note moyenne (0 = aucune)", 0.0, 100.0, 60.0)
        n_ass = b.number_input("Évaluations rendues", 0, 30, int(med["n_assessments"]))
        gender = c.selectbox("Genre", cats["gender"])
        age = c.selectbox("Tranche d'âge", cats["age_band"])
        edu = c.selectbox("Niveau d'études", cats["highest_education"])
        region = a.selectbox("Région", cats["region"])
        imd = b.selectbox("IMD", cats["imd_band"])
        dis = c.selectbox("Handicap", cats["disability"])
        ok = st.form_submit_button("Prédire")
    if ok:
        payload = {"num_of_prev_attempts": prev, "studied_credits": credits, "total_clicks": clicks,
                   "active_days": days, "avg_score": score if n_ass > 0 else None, "n_assessments": n_ass,
                   "gender": gender, "region": region, "highest_education": edu, "imd_band": imd,
                   "age_band": age, "disability": dis}
        r = requests.post(f"{API}/predict", json=payload, timeout=10)
        if r.ok:
            res = r.json()
            st.metric("Probabilité de difficulté", f"{res['at_risk_probability']:.0%}",
                      help="Niveau de risque : " + res["risk_level"])
            st.progress(res["at_risk_probability"])
            st.info(f"Niveau de risque : **{res['risk_level']}**. {res['disclaimer']}")
        else:
            st.error(r.text)
