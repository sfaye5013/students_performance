"""
Application Streamlit — Prédiction de la performance d'un étudiant

Lancement en local :  streamlit run app.py
"""

import numpy as np
import pandas as pd
import joblib as jb
import streamlit as st


# Configuration de la page
st.set_page_config(
    page_title="Prédiction de la performance d'un étudiant",
    page_icon="🎓",
    layout="centered",
)

DESCRIPTION = (
    "Ce modèle de machine learning permet de prédire l'indice de performance "
    "(Performance Index) d'un étudiant en partant de ses heures d'étude, de "
    "ses notes précédentes, de sa pratique d'activités extrascolaires, de ses "
    "heures de sommeil et du nombre de sujets d'examen pratiqués."
)


# Chargement des artefacts (mis en cache : chargés une seule fois)

MODELS_DIR = "models"


@st.cache_resource
def load_artifacts():
    encoder = jb.load(f"{MODELS_DIR}/encoder.joblib")    # encodeur (Extracurricular Activities)
    uniques = jb.load(f"{MODELS_DIR}/uniques.joblib")     # valeurs uniques (Yes/No)
    scaler = jb.load(f"{MODELS_DIR}/scaler.joblib")       # normaliseur
    model = jb.load(f"{MODELS_DIR}/model.joblib")         # modèle entraîné
    return encoder, uniques, scaler, model


encoder, uniques, scaler, model = load_artifacts()


# Fonction de prédiction simple

def Pred_func(hours_studied, previous_scores, extracurricular, sleep_hours, papers_practiced):
    extracurricular_enc = encoder.transform([extracurricular])[0]

    x_new = np.array(
        [hours_studied, previous_scores, extracurricular_enc, sleep_hours, papers_practiced]
    )
    x_new = x_new.reshape(1, -1)  # conversion en un tableau 2D
    x_new = scaler.transform(x_new)

    y_pred = model.predict(x_new)
    return float(y_pred[0])


# Fonction de prédiction multiple

def Pred_func_csv(file):
    df = pd.read_csv(file)
    predictions = []
    for row in df.iloc[:, :].values:
        y_pred = Pred_func(row[0], row[1], row[2], row[3], row[4])
        predictions.append(y_pred)
    df["Performance Index Prédit"] = predictions
    return df


# Interface

st.title("🎓 Prédiction de la performance d'un étudiant")

onglet1, onglet2 = st.tabs(["Prédiction simple", "Prédiction multiple"])

# ----------------------------- Onglet 1 -------------------------------
with onglet1:
    st.subheader("Prédire la performance d'un étudiant avec une entrée")
    st.write(DESCRIPTION)

    with st.form("formulaire_simple"):
        col1, col2 = st.columns(2)
        with col1:
            hours_studied = st.number_input("Heures d'étude", value=0, min_value=0, max_value=24, step=1)
            previous_scores = st.number_input("Notes précédentes", value=0, min_value=0, max_value=100, step=1)
            extracurricular = st.selectbox("Activités extrascolaires", options=list(uniques))
        with col2:
            sleep_hours = st.number_input("Heures de sommeil", value=0, min_value=0, max_value=24, step=1)
            papers_practiced = st.number_input("Sujets d'examen pratiqués", value=0, min_value=0, max_value=20, step=1)

        soumettre = st.form_submit_button("Prédire", type="primary")

    if soumettre:
        try:
            resultat = Pred_func(hours_studied, previous_scores, extracurricular, sleep_hours, papers_practiced)
            st.success(f"**Indice de performance prédit :** {resultat:.2f}")
        except Exception as e:
            st.error(f"Erreur lors de la prédiction : {e}")

# ----------------------------- Onglet 2 -------------------------------
with onglet2:
    st.subheader("Prédire la performance de plusieurs étudiants")
    st.write(DESCRIPTION)
    st.caption(
        "Le fichier CSV doit contenir, dans cet ordre, les colonnes : "
        "Hours Studied, Previous Scores, Extracurricular Activities, Sleep Hours, "
        "Sample Question Papers Practiced."
    )

    fichier = st.file_uploader("Importer un fichier CSV", type=["csv"])

    if fichier is not None:
        try:
            with st.spinner("Prédictions en cours…"):
                df_resultat = Pred_func_csv(fichier)

            st.success(f"{len(df_resultat)} prédiction(s) effectuée(s).")
            st.dataframe(df_resultat, use_container_width=True)

            st.download_button(
                label="⬇️ Télécharger le fichier CSV",
                data=df_resultat.to_csv(index=False).encode("utf-8"),
                file_name="predictions.csv",
                mime="text/csv",
                type="primary",
            )
        except Exception as e:
            st.error(f"Erreur lors du traitement du fichier : {e}")
