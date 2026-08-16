# 🎓 Prédiction de la performance d'un étudiant

Application **Streamlit** qui prédit l'**indice de performance**
(`Performance Index`) d'un étudiant à partir de ses heures d'étude, de ses
notes précédentes, de sa pratique d'activités extrascolaires, de ses heures
de sommeil et du nombre de sujets d'examen pratiqués. Le modèle retenu
(meilleur R² en validation parmi Régression Linéaire Multiple, Ridge, Lasso
et Decision Tree) est sauvegardé dans `models/`.

## Structure du projet

```
.
├── app.py                  # Application Streamlit (interface + inférence)
<<<<<<< HEAD
=======
├── crypt.py                # Classe Crypt : chiffrement homomorphe (CKKS/TenSEAL)
├── train.py                # Entraînement des modèles + export des artefacts
>>>>>>> b9f45cc (crypto)
├── requirements.txt        # Dépendances Python
├── data/
│   └── Student_Performance.csv   # Jeu de données brut utilisé pour l'entraînement
├── models/
│   ├── model.joblib         # Meilleur modèle entraîné (utilisé par app.py)
│   ├── model_name.joblib    # Nom du modèle retenu (linear/ridge/lasso/tree)
│   ├── scaler.joblib        # RobustScaler ajusté sur les variables numériques
│   ├── encoder.joblib       # LabelEncoder (Extracurricular Activities)
│   └── uniques.joblib       # Valeurs uniques (Yes/No, pour le menu déroulant)
└── notebooks/
    └── Reg_Multiple_Linear_Ridge_Lasso_Decision_Tree.ipynb  # Exploration, préparation et comparaison des modèles
```

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate  # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

## (Ré-)entraîner le modèle

```bash
python train.py
```

Encode la variable catégorielle `Extracurricular Activities`, normalise les
variables numériques (`RobustScaler`), compare Régression Linéaire Multiple /
Ridge / Lasso / Decision Tree via `GridSearchCV`, sélectionne le meilleur sur
les données de validation, puis exporte les artefacts dans `models/`.

## Lancer l'application

```bash
streamlit run app.py
```

L'application propose deux modes :

- **Prédiction simple** : renseigner les caractéristiques d'un étudiant via
  un formulaire et obtenir son indice de performance prédit.
- **Prédiction multiple** : importer un fichier CSV contenant, dans cet
  ordre, les colonnes `Hours Studied, Previous Scores, Extracurricular
  Activities, Sleep Hours, Sample Question Papers Practiced`, et télécharger
  le fichier avec la colonne `Performance Index Prédit` ajoutée.

## Chiffrement homomorphe des données (TenSEAL / CKKS)

Une case à cocher **🔒 Chiffrer les données** (disponible dans les deux
onglets) permet d'effectuer la prédiction sans jamais exposer les valeurs en
clair au modèle :

1. `Crypt.encrypt` (classe définie dans `crypt.py`, basée sur
   [TenSEAL](https://github.com/OpenMined/TenSEAL), schéma CKKS) chiffre le
   vecteur de caractéristiques côté client et le lie à un contexte
   **public** (sans clé secrète).
2. Le "modèle" (`model_predict_chiffre` dans `app.py`) calcule la
   normalisation et la prédiction (produit scalaire avec les coefficients du
   modèle linéaire) directement sur ce vecteur chiffré, sans jamais le
   déchiffrer — et sans même en avoir la possibilité.
3. `Crypt.decrypt` déchiffre le résultat côté client à l'aide de la clé
   secrète (conservée en mémoire de session, jamais transmise au modèle).

Cette approche ne fonctionne que pour un modèle **linéaire** (attributs
`coef_`/`intercept_`, ex. régression linéaire/Ridge/Lasso, comme le modèle
actuellement sélectionné) : un Decision Tree, non linéaire, ne peut pas être
évalué sur des données chiffrées de cette façon.

### Flux en 3 étapes (onglets dédiés)

Pour bien matérialiser la séparation client / modèle, trois onglets
permettent de piloter chaque étape indépendamment, en faisant circuler les
données chiffrées sous forme de texte base64 (copier-coller ou fichier
`.txt`) :

1. **🔒 Chiffrer** : saisir les caractéristiques d'un étudiant, obtenir les
   données chiffrées (base64), à copier ou télécharger.
2. **🧮 Prédire (sur chiffré)** : coller/importer des données chiffrées en
   entrée ; le modèle calcule la prédiction directement dessus et renvoie un
   résultat lui-même chiffré (base64), sans jamais voir de valeur en clair.
3. **🔓 Déchiffrer** : coller/importer le résultat chiffré pour obtenir
   l'indice de performance prédit en clair, à l'aide de la clé secrète
   conservée dans la session.

Les champs de chaque onglet sont pré-remplis automatiquement avec le
résultat de l'étape précédente, mais acceptent aussi tout texte base64 ou
fichier `.txt` collé/importé manuellement.

## Déploiement (Streamlit Community Cloud)

1. Pousser ce dossier sur un dépôt GitHub (avec `app.py`, `requirements.txt`
   et `models/*.joblib` inclus — pas besoin d'inclure `.venv/`).
2. Aller sur [share.streamlit.io](https://share.streamlit.io), connecter le
   dépôt, choisir `app.py` comme fichier principal.
3. Déployer — Streamlit Cloud installe `requirements.txt` automatiquement.

## Jeu de données

`data/Student_Performance.csv` contient 10 000 lignes avec les colonnes
suivantes :

| Colonne                             | Description                                  |
|--------------------------------------|-----------------------------------------------|
| `Hours Studied`                      | Nombre d'heures d'étude                       |
| `Previous Scores`                    | Note obtenue lors d'un examen précédent       |
| `Extracurricular Activities`         | Pratique d'activités extrascolaires (Yes/No)  |
| `Sleep Hours`                        | Nombre d'heures de sommeil                    |
| `Sample Question Papers Practiced`   | Nombre de sujets d'examen pratiqués           |
| `Performance Index`                  | Indice de performance (variable cible)        |

