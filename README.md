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

##  Lancement

```bash
streamlit run app.py
```

L'application s'ouvre automatiquement sur `http://localhost:8501`

---

