"""
Application Streamlit — Prédiction de la performance d'un étudiant

Lancement en local :  streamlit run app.py
"""

import base64

import numpy as np
import pandas as pd
import joblib as jb
import streamlit as st

from crypt import Crypt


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


# Chiffrement homomorphe (CKKS / TenSEAL) : une paire de clés par session
# utilisateur, conservée le temps de la session Streamlit.

def get_crypt() -> Crypt:
    if "crypt" not in st.session_state:
        st.session_state["crypt"] = Crypt()
    return st.session_state["crypt"]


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


# Fonction de prédiction sur données chiffrées (CKKS)
#
# 1. Les valeurs saisies sont chiffrées côté client (Crypt.encrypt).
# 2. Le "modèle" (model_predict_chiffre) calcule directement sur le vecteur
#    chiffré — normalisation puis produit scalaire avec les coefficients du
#    modèle linéaire — sans jamais voir les valeurs en clair, et renvoie un
#    résultat lui-même chiffré.
# 3. Le résultat chiffré est déchiffré côté client (Crypt.decrypt).
#
# N'est possible que pour un modèle linéaire (attributs coef_/intercept_,
# ex. Lasso/Ridge/régression linéaire) : un Decision Tree, non linéaire, ne
# peut pas être évalué de cette façon sur des données chiffrées.

def model_predict_chiffre(enc_x):
    if not hasattr(model, "coef_") or not hasattr(model, "intercept_"):
        raise ValueError(
            "Le chiffrement homomorphe n'est disponible que pour un modèle "
            f"linéaire (coef_/intercept_) ; le modèle chargé ({type(model).__name__}) "
            "n'y est pas éligible."
        )

    centre = scaler.center_.tolist()
    inv_echelle = (1.0 / scaler.scale_).tolist()

    enc_normalise = (enc_x - centre) * inv_echelle  # normalisation sur le chiffré
    enc_pred = enc_normalise.dot(model.coef_.tolist()) + float(model.intercept_)
    return enc_pred


def Pred_func_chiffre(crypt, hours_studied, previous_scores, extracurricular, sleep_hours, papers_practiced):
    extracurricular_enc = encoder.transform([extracurricular])[0]
    x_new = [
        float(hours_studied),
        float(previous_scores),
        float(extracurricular_enc),
        float(sleep_hours),
        float(papers_practiced),
    ]

    enc_x = crypt.encrypt(x_new)          # chiffrement (client)
    enc_pred = model_predict_chiffre(enc_x)  # calcul sur le chiffré (modèle)
    y_pred = crypt.decrypt(enc_pred)      # déchiffrement (client)
    return float(y_pred[0]), enc_x


def chiffrer_valeurs_en_octets(crypt, hours_studied, previous_scores, extracurricular, sleep_hours, papers_practiced) -> bytes:
    """Chiffre les valeurs saisies et retourne les octets du vecteur chiffré (à transmettre)."""
    extracurricular_enc = encoder.transform([extracurricular])[0]
    x_new = [
        float(hours_studied),
        float(previous_scores),
        float(extracurricular_enc),
        float(sleep_hours),
        float(papers_practiced),
    ]
    enc_x = crypt.encrypt(x_new)
    return crypt.to_bytes(enc_x)


def predire_sur_octets_chiffres(crypt, donnees_entree: bytes) -> bytes:
    """
    Reconstruit le vecteur chiffré reçu en entrée, calcule la prédiction
    dessus (sans jamais le déchiffrer) et retourne les octets du résultat,
    lui-même chiffré.
    """
    enc_x = crypt.from_bytes(donnees_entree)
    enc_pred = model_predict_chiffre(enc_x)
    return crypt.to_bytes(enc_pred)


def dechiffrer_octets(crypt, donnees_resultat: bytes) -> float:
    """Reconstruit le résultat chiffré reçu et le déchiffre avec la clé secrète du client."""
    enc_pred = crypt.from_bytes(donnees_resultat)
    y_pred = crypt.decrypt(enc_pred)
    return float(y_pred[0])


def afficher_donnees_chiffrees(enc_x, titre="Données chiffrées envoyées au modèle"):
    """Affiche la représentation base64 du vecteur CKKS réellement transmis au modèle."""
    donnees = enc_x.serialize()
    b64 = base64.b64encode(donnees).decode("ascii")
    apercu = b64 if len(b64) <= 800 else b64[:800] + "…"

    with st.expander(f"🔒 {titre} ({len(donnees):,} octets)"):
        st.code(apercu, language=None)
        st.caption(
            "Représentation base64 du vecteur chiffré (CKKS) réellement transmis "
            "au modèle : les valeurs d'origine n'y sont pas lisibles, et le modèle "
            "ne dispose pas de la clé secrète nécessaire pour les retrouver."
        )


# Fonction de prédiction multiple

def Pred_func_csv(file, chiffre=False):
    df = pd.read_csv(file)
    crypt = get_crypt() if chiffre else None
    predictions = []
    enc_x_exemple = None
    for row in df.iloc[:, :].values:
        if chiffre:
            y_pred, enc_x = Pred_func_chiffre(crypt, row[0], row[1], row[2], row[3], row[4])
            if enc_x_exemple is None:
                enc_x_exemple = enc_x
        else:
            y_pred = Pred_func(row[0], row[1], row[2], row[3], row[4])
        predictions.append(y_pred)
    df["Performance Index Prédit"] = predictions
    return df, enc_x_exemple


# Interface

st.title("🎓 Prédiction de la performance d'un étudiant")

onglet1, onglet2, onglet3, onglet4, onglet5 = st.tabs(
    [
        "Prédiction simple",
        "Prédiction multiple",
        "🔒 Chiffrer",
        "🧮 Prédire (sur chiffré)",
        "🔓 Déchiffrer",
    ]
)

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

        chiffrer = st.checkbox(
            "🔒 Chiffrer les données (homomorphe, CKKS/TenSEAL)",
            help=(
                "Les valeurs saisies sont chiffrées avant d'être envoyées au modèle. "
                "Celui-ci calcule la prédiction directement sur les données chiffrées, "
                "sans jamais voir les valeurs en clair ; seul le résultat chiffré est "
                "renvoyé puis déchiffré localement."
            ),
        )

        soumettre = st.form_submit_button("Prédire", type="primary")

    if soumettre:
        try:
            if chiffrer:
                crypt = get_crypt()
                resultat, enc_x = Pred_func_chiffre(
                    crypt, hours_studied, previous_scores, extracurricular, sleep_hours, papers_practiced
                )
                st.success(f"**Indice de performance prédit (calculé sur données chiffrées) :** {resultat:.2f}")
                afficher_donnees_chiffrees(enc_x)
            else:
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
    chiffrer_csv = st.checkbox(
        "🔒 Chiffrer les données (homomorphe, CKKS/TenSEAL)",
        key="chiffrer_csv",
        help=(
            "Chaque ligne est chiffrée avant d'être envoyée au modèle, qui calcule "
            "la prédiction sur les données chiffrées puis renvoie un résultat chiffré, "
            "déchiffré localement."
        ),
    )

    if fichier is not None:
        try:
            with st.spinner("Prédictions en cours…"):
                df_resultat, enc_x_exemple = Pred_func_csv(fichier, chiffre=chiffrer_csv)

            st.success(f"{len(df_resultat)} prédiction(s) effectuée(s).")
            st.dataframe(df_resultat, use_container_width=True)

            if chiffrer_csv and enc_x_exemple is not None:
                afficher_donnees_chiffrees(
                    enc_x_exemple, titre="Exemple de données chiffrées envoyées au modèle (1ère ligne)"
                )

            st.download_button(
                label="⬇️ Télécharger le fichier CSV",
                data=df_resultat.to_csv(index=False).encode("utf-8"),
                file_name="predictions.csv",
                mime="text/csv",
                type="primary",
            )
        except Exception as e:
            st.error(f"Erreur lors du traitement du fichier : {e}")

# ----------------------------- Onglet 3 : Chiffrer ---------------------
with onglet3:
    st.subheader("1️⃣ Chiffrer des données (côté client)")
    st.write(
        "Saisissez les caractéristiques d'un étudiant : elles sont chiffrées "
        "localement (CKKS/TenSEAL, clé secrète conservée dans votre session) "
        "et ne sont jamais envoyées en clair. Copiez ou téléchargez le "
        "résultat chiffré puis utilisez-le dans l'onglet **🧮 Prédire (sur chiffré)**."
    )

    with st.form("formulaire_chiffrer"):
        col1, col2 = st.columns(2)
        with col1:
            c_hours_studied = st.number_input(
                "Heures d'étude", value=0, min_value=0, max_value=24, step=1, key="c_hours"
            )
            c_previous_scores = st.number_input(
                "Notes précédentes", value=0, min_value=0, max_value=100, step=1, key="c_scores"
            )
            c_extracurricular = st.selectbox(
                "Activités extrascolaires", options=list(uniques), key="c_extra"
            )
        with col2:
            c_sleep_hours = st.number_input(
                "Heures de sommeil", value=0, min_value=0, max_value=24, step=1, key="c_sleep"
            )
            c_papers_practiced = st.number_input(
                "Sujets d'examen pratiqués", value=0, min_value=0, max_value=20, step=1, key="c_papers"
            )

        chiffrer_submit = st.form_submit_button("🔒 Chiffrer", type="primary")

    if chiffrer_submit:
        try:
            crypt = get_crypt()
            donnees = chiffrer_valeurs_en_octets(
                crypt, c_hours_studied, c_previous_scores, c_extracurricular, c_sleep_hours, c_papers_practiced
            )
            st.session_state["b64_entree_chiffree"] = base64.b64encode(donnees).decode("ascii")
            st.success(f"Données chiffrées avec succès ({len(donnees):,} octets).")
        except Exception as e:
            st.error(f"Erreur lors du chiffrement : {e}")

    if "b64_entree_chiffree" in st.session_state:
        st.text_area(
            "Données chiffrées (base64)",
            value=st.session_state["b64_entree_chiffree"],
            height=150,
            key="zone_b64_entree",
        )
        st.download_button(
            "⬇️ Télécharger les données chiffrées (.txt)",
            data=st.session_state["b64_entree_chiffree"].encode("ascii"),
            file_name="donnees_chiffrees.txt",
            mime="text/plain",
        )

# ----------------------------- Onglet 4 : Prédire sur chiffré ----------
with onglet4:
    st.subheader("2️⃣ Prédire directement sur des données chiffrées")
    st.write(
        "Collez ici des données déjà chiffrées (base64) — pré-remplies "
        "automatiquement depuis l'onglet **🔒 Chiffrer**, ou importées depuis "
        "un fichier. Le modèle calcule la prédiction directement sur le "
        "chiffré, sans jamais voir les valeurs en clair, et renvoie un "
        "résultat lui-même chiffré."
    )

    b64_entree = st.text_area(
        "Données chiffrées en entrée (base64)",
        value=st.session_state.get("b64_entree_chiffree", ""),
        height=150,
        key="zone_predire_entree",
    )
    fichier_entree_chiffree = st.file_uploader(
        "… ou importer un fichier de données chiffrées (.txt)", type=["txt"], key="upload_predire"
    )
    if fichier_entree_chiffree is not None:
        b64_entree = fichier_entree_chiffree.read().decode("ascii").strip()

    if st.button("🧮 Prédire sur le chiffré", type="primary"):
        try:
            crypt = get_crypt()
            donnees_entree = base64.b64decode(b64_entree.strip())
            donnees_sortie = predire_sur_octets_chiffres(crypt, donnees_entree)
            st.session_state["b64_resultat_chiffre"] = base64.b64encode(donnees_sortie).decode("ascii")
            st.success(f"Prédiction calculée sur le chiffré ({len(donnees_sortie):,} octets en sortie).")
        except Exception as e:
            st.error(f"Erreur lors de la prédiction sur le chiffré : {e}")

    if "b64_resultat_chiffre" in st.session_state:
        st.text_area(
            "Résultat chiffré (base64)",
            value=st.session_state["b64_resultat_chiffre"],
            height=150,
            key="zone_b64_resultat",
        )
        st.download_button(
            "⬇️ Télécharger le résultat chiffré (.txt)",
            data=st.session_state["b64_resultat_chiffre"].encode("ascii"),
            file_name="resultat_chiffre.txt",
            mime="text/plain",
        )

# ----------------------------- Onglet 5 : Déchiffrer --------------------
with onglet5:
    st.subheader("3️⃣ Déchiffrer le résultat")
    st.write(
        "Collez ici le résultat chiffré (base64) — pré-rempli automatiquement "
        "depuis l'onglet **🧮 Prédire (sur chiffré)**, ou importé depuis un "
        "fichier — pour obtenir l'indice de performance prédit en clair, à "
        "l'aide de la clé secrète conservée dans votre session."
    )

    b64_resultat = st.text_area(
        "Résultat chiffré à déchiffrer (base64)",
        value=st.session_state.get("b64_resultat_chiffre", ""),
        height=150,
        key="zone_dechiffrer_entree",
    )
    fichier_resultat_chiffre = st.file_uploader(
        "… ou importer un fichier de résultat chiffré (.txt)", type=["txt"], key="upload_dechiffrer"
    )
    if fichier_resultat_chiffre is not None:
        b64_resultat = fichier_resultat_chiffre.read().decode("ascii").strip()

    if st.button("🔓 Déchiffrer", type="primary"):
        try:
            crypt = get_crypt()
            donnees_resultat = base64.b64decode(b64_resultat.strip())
            valeur = dechiffrer_octets(crypt, donnees_resultat)
            st.success(f"**Indice de performance prédit (déchiffré) :** {valeur:.2f}")
        except Exception as e:
            st.error(f"Erreur lors du déchiffrement : {e}")
