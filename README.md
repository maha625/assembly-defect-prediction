# Pilotage Qualité \& Vision IA — Ligne d'Assemblage de Faisceaux Électriques

Tableau de bord Streamlit avancé et pipeline de modélisation multi-niveaux pour piloter, inspecter et prédire la qualité sur une ligne d'assemblage de faisceaux électriques automobiles (phases **P1 → P2 → P3 → Test électrique final**).

> \*\*Note sur le routage de production :\*\* Les faisceaux produits par sertissage automatique peuvent sauter la phase P2 (`P1 → P3`).

\---

## 📋 Table des matières

1. [Vue d'ensemble du projet](#-vue-densemble-du-projet)
2. [Architecture des Modèles et IA](#-architecture-des-modèles-et-ia)

   * [Modèle 1 : Vision \& Segmentation (YOLOv8-Seg)](#modèle-1--vision--segmentation-yolov8-seg)
   * [Modèle 2 : Orientation \& Objets Orientés (YOLOv8-OBB)](#modèle-2--orientation--objets-orientés-yolov8-obb)
   * [Modèle 3 : Analyse des Courbes de Sertissage (Random Forest)](#modèle-3--analyse-des-courbes-de-sertissage-random-forest)
   * [Modèle 4 : Analyse Globale \& Simulateur de Risque (Random Forest)](#modèle-4--analyse-globale--simulateur-de-risque-random-forest)
   * [Modèle 5 : Modèle Père / Prédiction Totale (Régression Logistique)](#modèle-5--modèle-père--prédiction-totale-régression-logistique)
3. [Liaison des Modèles pour la Prédiction Globale](#-liaison-des-modèles-pour-la-prédiction-globale)
4. [Contenu du Tableau de Bord Streamlit (7 Onglets)](#-contenu-du-tableau-de-bord-streamlit-7-onglets)
5. [Structure du Projet](#-structure-du-projet)
6. [Installation et Lancement](#-installation-et-lancement)

\---

## 🎯 Vue d'ensemble du projet

Ce projet de fin d'études / expertise industrielle répond à 4 problématiques majeures de qualité en milieu de fabrication de faisceaux :

1. **Où** naissent les défauts, et comment se propagent-ils d'une phase à l'autre (chaînes de Markov, facteurs d'amplification $\\times A$) ?
2. **Quelles barrières** de contrôle laissent passer le plus de défauts (fuite apparente et intervalle de confiance à 95 %) ?
3. **Quels facteurs** (opérateur, équipe, référence, mode de sertissage/assemblage) expliquent les rebuts (importance par permutation) ?
4. **Et si** on modifiait le process ? (simulateur *What-if* basé sur l'activation du poka-yoke et le remplacement de contrôles visuels par des contrôles instrumentés).

\---

## 🧠 Architecture des Modèles et IA

Le projet combine de la **Computer Vision (YOLO)** pour l'inspection géométrique et visuelle, du **Machine Learning tabulaire** pour la traçabilité des lignes, et un **Modèle Père (Meta-modèle)** unifiant toutes les étapes.

### Modèle 1 : Vision \& Segmentation (`YOLOv8 Segmentation`)

* **Fichiers clés** : `src/module2\_yolo\_inspector.py`, `models/01\_detection\_et\_segmentation\_paliers/best\_ep100.pt`
* **Rôle** : Extraction des masques de segmentation des segments de câbles et connecteurs. Mesure la longueur totale en pixels (`longueur\_px`), les extrémités (`extremites`), et les intersections/jonctions (`intersections`) pour valider la topologie géométrique par rapport au modèle de référence.

### Modèle 2 : Orientation \& Objets Orientés (`YOLOv8-OBB`)

* **Fichiers clés** : `models/03\_orientation\_des\_composants\_paliers/best\_ep100.pt`
* **Rôle** : Détection des composants (connecteurs, clips, boîtiers) avec des boîtes englobantes orientées (*Oriented Bounding Boxes*). Extrait les classes, centres $(x, y)$, dimensions $(w, h)$ et angles d'orientation ($\\theta$).
* **Alignement \& RANSAC** : Apparie les composants du faisceau *réalisé* à ceux du faisceau *demandé* via une transformation affine RANSAC, un calcul d'erreur angulaire (avec symétrie $180^\\circ$) et l'algorithme Hongrois (*linear\_sum\_assignment*).

### Modèle 3 : Analyse des Courbes de Sertissage (`Random Forest`)

* **Fichiers clés** : `models/crimp\_best\_random\_forest\_model.pkl`, `models/crimp\_one\_class\_svm\_model.pkl`, `dashboard/prediction\_total.py`
* **Rôle** : Pour les presses automatiques de sertissage (`Automatique\_Presse`), le système analyse la courbe force/déplacement (points de force, force max, min, moyenne, écart-type, aire sous la courbe par trapèze, pentes max/min). Un modèle Random Forest classifie instantanément si le sertissage est conforme (`1`) ou défectueux (`0`).

### Modèle 4 : Analyse Globale \& Simulateur de Risque (`Random Forest`)

* **Fichiers clés** : `dashboard/modeling.py`, `models/rf\_model.joblib`
* **Rôle** : Entraîné sur le dataset tabulaire historique (`harness\_observed.csv`), ce modèle Random Forest (intégré dans un pipeline `ColumnTransformer` avec imputation par médiane/mode et encodage One-Hot) prédit le risque d'échec au test électrique final à partir des caractéristiques de production et des statuts des phases. Il fournit l'importance par permutation des variables et permet les simulations *What-if*.

### Modèle 5 : Modèle Père / Prédiction Totale (`Régression Logistique` / Meta-modèle)

* **Fichiers clés** : `models/global\_regression\_logistique.joblib`, `dashboard/prediction\_total.py`
* **Rôle** : Le **Modèle Père** est un modèle global (Régression Logistique optimisée) qui fédère l'ensemble de la traçabilité de fabrication et d'inspection pour chaque faisceau.

\---

## 🔗 Liaison des Modèles pour la Prédiction Globale

L'onglet **« Prédiction totale »** du tableau de bord matérialise la chaîne d'intégration complète (le pipeline de bout en bout) :

```text
┌────────────────────────────────────────────────────────────────────────┐
│                        1. Contexte de Production                       │
│    (Référence faisceau \[Harness\_Reference\_RD] \& Équipe \[Shift])        │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │
       ┌────────────────────────────┴────────────────────────────┐
       ▼                                                         ▼
┌──────────────────────────────┐                         ┌──────────────────────────────┐
│        2. SERTISSAGE         │                         │        3. ASSEMBLAGE         │
│  • Mode: Manuel / Auto       │                         │  • Mode: Manuel / Vision IA  │
│  • Si Auto: Courbe Force     │                         │  • Si Vision: Comparaison    │
│    -> Modèle RF Sertissage   │                         │    YOLO-Seg + YOLO-OBB       │
│    -> Statut Sertissage (0/1)│                         │    -> Statut Assemblage(0/1) │
└──────────────┬───────────────┘                         └──────────────┬───────────────┘
               │                                                        │
               └────────────────────────────┬───────────────────────────┘
                                            │
                                            ▼
┌────────────────────────────────────────────────────────────────────────┐
│                        4. OPÉRATIONS DE LIGNE                          │
│   • Coupe \& Dénudage (Opérateur + Statut)                              │
│   • Insertion du Joint (Opérateur + Statut)                            │
│   • Insertion Boîtier (Opérateur + Statut)                             │
│   • Clips \& Interrupteurs (Opérateur + Statut)                         │
│   • Rubanage (Opérateur + Statut)                                      │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│                  5. MODÈLE PÈRE (Régression Logistique)                │
│    Aggloie toutes les variables et déduit la conformité finale         │
│    et la probabilité de succès au test électrique final                │
└────────────────────────────────────────────────────────────────────────┘
```

\---

## 📊 Contenu du Tableau de Bord Streamlit (7 Onglets)

L'application (`dashboard/app\_streamlit.py`) est structurée en 7 vues métier :

1. **Vue d'ensemble** : Les 4 KPI clés (Rebut final, Défauts P1, Fuite estimée, Défauts échappés), carte de propagation, fuite par barrière, facteurs importants et mini-simulateur.
2. **Propagation** : Visualisation de la chaîne de Markov ($\\text{P1} \\to \\text{P2} \\to \\text{P3} \\to \\text{Test}$) avec le saut direct $\\text{P1} \\to \\text{P3}$ et les facteurs d'amplification $(\\times A)$.
3. **Facteurs** : Analyse détaillée de l'importance des variables (par permutation) et taux de rebut par variable.
4. **Barrières** : Évaluation de la fuite apparente de chaque contrôle avec intervalles de confiance à 95 %.
5. **What-if** : Simulateur interactif de l'impact de l'activation du poka-yoke et du remplacement des contrôles visuels par des contrôles instrumentés.
6. **Prédiction totale** : Interface interactive du **Modèle Père** combinant l'analyse automatique des courbes de sertissage (RF), la comparaison par vision IA (YOLO-Seg + YOLO-OBB) entre le faisceau demandé et réalisé, et la traçabilité des opérateurs de ligne.
7. **Diagnostic lot** : Analyse et diagnostic qualité consolidé par lot de production.

\---

## 🗂️ Structure du Projet

```text
├── artifacts/
│   ├── tables/                     # Tables exportées (kpis, facteurs, barrières, markov)
│   └── tmp\_streamlit/              # Images temporaires pour l'inspection vision IA
├── dashboard/
│   ├── app\_streamlit.py            # Point d'entrée principal de l'application Streamlit
│   ├── charts.py                   # Génération des graphiques Plotly
│   ├── diagnostic\_lot.py           # Diagnostic de lot
│   ├── diagnostic\_lot1.py          # Diagnostic de lot (variante 1)
│   ├── markov\_observed.py          # Modélisation de Markov et propagation
│   ├── metrics\_observed.py         # Calcul des KPI et intervalles de confiance
│   ├── modeling.py                 # Entraînement Random Forest et simulateur What-if
│   ├── prediction\_total.py         # Module de prédiction totale (Modèle Père + YOLO)
│   ├── run\_pipeline.py             # Exécution globale du pipeline de calcul et modélisation
│   ├── schema.py                   # Schéma des données, colonnes et libellés français
│   └── theme.py                    # Thème graphique et palette Streamlit
├── data/
│   ├── harness\_observed.csv        # Données historiques observées (10 000 faisceaux)
│   └── processed/                  # Datasets traités et configurations YOLO
├── models/
│   ├── rf\_model.joblib             # Modèle Random Forest global
│   ├── global\_regression\_logistique.joblib # Modèle Père (Régression logistique)
│   ├── crimp\_best\_random\_forest\_model.pkl # Modèle RF sertissage
│   ├── 01\_detection\_et\_segmentation\_paliers/ # Poids YOLOv8 Segmentation
│   └── 03\_orientation\_des\_composants\_paliers/ # Poids YOLOv8-OBB
├── evaluations/                    # Notebooks et rapports d'évaluation des modèles YOLO
├── notebooks/                      # Notebooks d'exploration et de visualisation
├── reports/                        # Rapports de qualité et JSONs d'évaluation
├── src/                            # Scripts source originaux et inspecteur YOLO
├── tests/                          # Jeux de test et validation
├── .streamlit/
│   └── config.toml                 # Configuration du thème Streamlit (bleu-gris)
├── requirements.txt                # Dépendances Python
└── README.md                       # Documentation du projet
```

\---

## 🚀 Installation et Lancement

### Prérequis

* **Python** 3.10 ou supérieur
* **Git**

### 1\. Clonage et environnement virtuel

```powershell
# Windows (PowerShell)
python -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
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

### 2\. Exécuter le pipeline de calcul et d'entraînement (Optionnel, fichiers déjà fournis)

```bash
python dashboard/run\_pipeline.py
```

Cette commande recalcule les tables statistiques (`artifacts/tables/`) et réentraîne les modèles tabulaires.

### 3\. Lancer le tableau de bord Streamlit

```bash
streamlit run dashboard/app\_streamlit.py
```

> \*\*Important :\*\* Lancez la commande depuis la racine du projet pour que le thème personnalisé (`.streamlit/config.toml`) soit correctement chargé par Streamlit.
> L'application s'ouvrira automatiquement sur \*\*http://localhost:8501\*\*.

