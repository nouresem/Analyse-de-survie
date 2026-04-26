# Projet d'analyse de survie

Ce projet a ete realise dans le cadre du Master 1 MIAGE a Polytech Lyon pour l'annee universitaire 2025-2026.


## Participants

- Bouguessa Nour
- Sbartai Sami
- Zougui Intissar

# Projet d'analyse de survie

Application web developpee avec `Streamlit` pour realiser un pipeline complet d'analyse de survie sur des donnees patients : preparation des donnees, exploration statistique, estimation non parametrique (Kaplan-Meier et Nelson-Aalen), modelisation de Cox et prediction individuelle.

## Cadre academique

- Formation : Master 1 MIAGE
- Etablissement : Polytech Lyon
- Annee universitaire : 2025-2026
- Encadrement : Mr. Ahmed Bounekkar

## Equipe projet

- Bouguessa Nour
- Sbartai Sami
- Zougui Intissar

## Fonctionnalites principales

- Chargement et validation de fichiers CSV
- Gestion des valeurs manquantes (suppression, imputation, KNN, interpolation)
- Statistiques descriptives et visualisations exploratoires
- Estimation de survie avec Kaplan-Meier (globale et stratifiee)
- Estimation du risque cumule avec Nelson-Aalen
- Modele de Cox (ajustement, interpretation, diagnostics)
- Prediction individuelle de survie et estimation du risque relatif
- Tests de comparaison des courbes de survie (log-rank et variantes ponderees)

## Structure du projet

```text
projet_survie/
|- app.py
|- modules/
|  |- data_loader.py
|  |- preprocessing.py
|  |- descriptive.py
|  |- kaplan_meier.py
|  |- nelson_aalen.py
|  |- cox_model.py
|  |- prediction.py
|  `- log_rank_tests.py
|- views/
|- ui/
|- core/
|- assets/
`- README.md
```


## Description

Cette application transforme un workflow d'analyse de survie en une interface web complète, 
interactive et rigoureuse, couvrant :

- Chargement et validation de données CSV
- Gestion des valeurs manquantes (MCAR/MAR/MNAR)
- Statistiques descriptives avancées
- Courbes de Kaplan-Meier stratifiées avec tests log-rank
- Estimation du risque cumulé par Nelson-Aalen
- Modèle de régression de Cox avec diagnostics complets
- Prédiction individuelle de survie
- Tests de comparaison multiples pondérés

---

## Installation

```bash
# Cloner le dépôt
git clone https://github.com/votre-repo/projet_survie.git
cd projet_survie

# Installer les dépendances
pip install -r requirements.txt
```

---

## ▶️ Lancement

```bash
streamlit run app.py
```

L'application s'ouvre automatiquement sur `http://localhost:8501`

---

## 📂 Structure du projet

```
projet_survie/
├── app.py                     # Point d'entrée Streamlit
├── modules/
│   ├── data_loader.py         # Chargement et validation CSV
│   ├── preprocessing.py       # Gestion des valeurs manquantes
│   ├── descriptive.py         # Statistiques et graphiques exploratoires
│   ├── kaplan_meier.py        # Estimation Kaplan-Meier
│   ├── nelson_aalen.py        # Risque cumulé Nelson-Aalen
│   ├── cox_model.py           # Modèle de Cox + diagnostics
│   ├── prediction.py          # Prédiction individuelle
│   └── log_rank_tests.py      # Tests de comparaison pondérés
├── utils/
│   ├── plots.py               # Fonctions graphiques Plotly réutilisables
│   └── stats_helpers.py       # Fonctions statistiques utilitaires
├── requirements.txt
└── README.md
```

---

## 📊 Onglets de l'application

| Onglet | Description |
|--------|-------------|
| 📊 Visualisation | Aperçu, métriques, types de variables, détection de doublons |
| 🧹 Données manquantes | Heatmap, stratégies d'imputation, note MCAR/MAR/MNAR |
| 📈 Statistiques descriptives | Normalité, V de Cramér, tableau croisé, analyse de censure |
| 🎨 Graphiques | Histogrammes, boxplots, corrélations, pairplot |
| 📉 Survie & KM | Courbes KM globales et stratifiées, Nelson-Aalen, survie conditionnelle |
| 🔮 Prédiction | Prédiction individuelle KM et Cox, jauge de risque, waterfall |
| 🧬 Modèle de Cox | Ajustement, HR, forest plot, test PH (Schoenfeld), résidus |
| 🔬 Tests de comparaison | Log-rank, tests pondérés, comparaisons deux à deux (Bonferroni) |

---

## 📁 Format du fichier CSV

Le fichier CSV doit contenir les colonnes suivantes :

| Colonne | Type | Description |
|---------|------|-------------|
| `PatientID` | int | Identifiant unique patient (optionnel) |
| `Age` | float | Âge en années |
| `Sex` | str | Sexe : `Male` / `Female` |
| `BMI` | float | Indice de masse corporelle |
| `Smoker` | str | Tabagisme : `Yes` / `No` |
| `Comorbidities` | int | Nombre de comorbidités |
| `Treatment` | str | Traitement : `Standard` / `Experimental` |
| `Physical_Activity` | str | Activité : `Low` / `Moderate` / `High` |
| `Time_to_Event` | float | Durée de suivi (mois) |
| `Event_Observed` | int | Événement : `1` = observé, `0` = censuré |

---

## 📖 Guide d'interprétation

### Courbes de Kaplan-Meier
- **S(t)** : probabilité de survie jusqu'au temps t. S(0) = 1, S(∞) → 0.
- **Médiane** : temps auquel S(t) = 0.5 (50% de survivants).
- **IC 95%** : zone ombrée autour de la courbe. Plus large = moins de précision.

### Modèle de Cox — Hazard Ratio (HR)
- **HR > 1** : facteur de risque (augmente le risque d'événement).
- **HR < 1** : facteur protecteur (diminue le risque).
- **HR = 1** : aucun effet.
- **p-value < 0.05** : effet statistiquement significatif.

### C-index (concordance)
- 0.5 = modèle aléatoire, 1.0 = modèle parfait.
- En survie, un C-index > 0.7 est généralement considéré comme acceptable.

---

## 🌐 Déploiement

### 1. Local
```bash
streamlit run app.py
```

### 2. Streamlit Community Cloud
1. Créer un dépôt GitHub public avec le code
2. Aller sur [share.streamlit.io](https://share.streamlit.io)
3. Connecter le dépôt et pointer vers `app.py`
4. L'application sera accessible via une URL publique

### 3. Docker
```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY . .
RUN pip install --no-cache-dir -r requirements.txt
EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
```

```bash
docker build -t survie-app .
docker run -p 8501:8501 survie-app
```

---

## ⚠️ Limitations connues

- L'export PDF des prédictions nécessite `kaleido` installé correctement.
- Les modèles paramétriques (Weibull, log-normal) sont disponibles via lifelines mais non inclus dans cette version.
- Le bootstrap des IC (N=1000) peut prendre plusieurs minutes sur de grands datasets.

---

## 📚 Librairies utilisées

| Librairie | Usage |
|-----------|-------|
| `streamlit` | Interface web interactive |
| `lifelines` | Kaplan-Meier, Nelson-Aalen, Cox, tests log-rank |
| `plotly` | Visualisations interactives |
| `pandas` / `numpy` | Manipulation des données |
| `scipy` | Tests statistiques (Shapiro-Wilk, Chi², …) |
| `scikit-learn` | Imputation KNN |
| `missingno` | Heatmap valeurs manquantes |
| `fpdf2` | Export PDF |
