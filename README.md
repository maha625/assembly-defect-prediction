# Pilotage Qualité — Ligne d'assemblage de faisceaux

Tableau de bord Streamlit pour piloter la qualité d'une ligne d'assemblage de faisceaux électriques (phases P1 → P2 → P3 → test électrique final ; les faisceaux à sertissage automatique peuvent sauter P2 : P1 → P3).
Il répond à quatre questions simples :

1. **Où** naissent les défauts, et se propagent-ils d'une phase à l'autre ?
2. **Quelles barrières** de contrôle laissent passer le plus de défauts ?
3. **Quels facteurs** (équipe, machine, attentes, contrôles) expliquent les rebuts ?
4. **Et si** on changeait quelque chose ? (simulateur basé sur un Random Forest)

## Ce que contient l'application

| Page | Contenu |
|---|---|
| **Vue d'ensemble** | 4 KPI (rebut final, défauts P1, fuite estimée, défauts échappés), carte de propagation, fuite par barrière, facteurs clés, mini simulateur |
| **Propagation** | Carte P1 → P2 → P3 → Test, plus un arc pointillé P1 → P3 (faisceaux sans P2), avec facteur d'amplification (×) et probabilités de transition (chaîne de Markov observée) |
| **Facteurs** | Importance des variables (par permutation) et taux de rebut selon la variable choisie |
| **Barrières** | Fuite apparente de chaque contrôle avec intervalle de confiance à 95 % |
| **What-if** | Effet de l'activation du poka-yoke et du remplacement de contrôles visuels par des contrôles instrumentés |

### Définitions des indicateurs

- **Rebut final** : part des pièces testées en échec au test électrique.
- **Fuite estimée** : part des rebuts finaux dont P1, P2 et P3 étaient tous « OK » (défauts non détectés en ligne).
- **Défauts échappés** : nombre de rebuts finaux dont P1, P2 et P3 étaient tous « OK » (P2 non applicable compte comme OK pour les faisceaux sans P2).
- **Routage** : seuls les faisceaux à sertissage automatique peuvent sauter P2 (≈ 30 %). Leurs colonnes P2 sont vides et `Wait_P1_P3_min` donne l'attente avant P3.
- **Amplification (×A)** : risque de défaut à l'étape suivante si l'étape courante est NOK, divisé par ce même risque si elle est OK. ×1 = pas de propagation.

## Modèle

- **Algorithme** : Random Forest (scikit-learn) dans un `Pipeline` (imputation + encodage one-hot + forêt).
- **Cible** : échec au test électrique final (`Electrical_Test_Fail`), sur les pièces testées.
- **Entraînement** : découpage 75 % / 25 % stratifié, recherche aléatoire d'hyperparamètres (validation croisée 4 plis, score AUC).
- **Évaluation** : AUC et PR-AUC sur le jeu de test jamais vu, AUC en validation croisée répétée (5 plis × 3) comparée à une régression logistique de référence ; importance des variables par permutation. Ces métriques sont affichées dans la console à l'exécution du pipeline et enregistrées dans `models/model_card.json` (et `artifacts/tables/model_roc.csv`, `model_lift.csv`).
- **Sauvegarde** : `models/rf_model.joblib` (pipeline complet) et `models/model_card.json` (métriques, paramètres, date).
- **À savoir** : le signal des données est modeste (AUC ≈ 0,66 en validation croisée, au niveau d'une régression logistique : la limite vient des données). Le modèle sert à **prioriser et simuler**, pas à prédire une pièce individuelle.

## Structure du projet

```text
├── data/
│   └── harness_observed.csv        # données observées (10 000 faisceaux, 29 colonnes)
├── models/
│   ├── rf_model.joblib             # modèle Random Forest sauvegardé
│   └── model_card.json             # métriques et hyperparamètres
├── artifacts/
│   └── tables/                     # tables générées par le pipeline
├── src/
│   ├── schema.py                   # colonnes, familles de facteurs, libellés
│   ├── metrics_observed.py         # KPI et fuite par barrière
│   ├── markov_observed.py          # transitions et propagation
│   ├── modeling.py                 # entraînement, sauvegarde, scénarios
│   ├── run_pipeline.py             # exécute tout le calcul
│   ├── theme.py                    # style et palette de l'application
│   ├── charts.py                   # graphiques Plotly
│   └── app_streamlit.py            # application
├── .streamlit/
│   └── config.toml                 # thème (palette bleu-gris)
├── requirements.txt
└── README.md
```

## Lancement

Prérequis : Python 3.10 ou supérieur.

### 1. Environnement virtuel et dépendances

```powershell
# Windows (PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

```bash
# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Calculer les tables et entraîner le modèle

```bash
python src/run_pipeline.py
```

Cette étape (environ une minute) recalcule les tables de `artifacts/tables/` et réentraîne puis sauvegarde le modèle dans `models/`.
Les fichiers déjà fournis permettent de passer directement à l'étape 3.

### 3. Lancer le tableau de bord

```bash
streamlit run src/app_streamlit.py
```

Lancez la commande **depuis la racine du projet** pour que le thème (`.streamlit/config.toml`) soit pris en compte.

L'application s'ouvre sur http://localhost:8501.

### Utiliser vos propres données

Remplacez `data/harness_observed.csv` par un fichier de même format (mêmes colonnes), puis relancez l'étape 2.

## Dépannage

- **« Aucune table trouvée »** : lancez `python src/run_pipeline.py` avant l'application.
- **« Modèle introuvable »** : même solution, le pipeline recrée `models/rf_model.joblib`.
- **Avertissement de version scikit-learn au chargement** : réentraînez le modèle avec la version installée (`python src/run_pipeline.py`).
