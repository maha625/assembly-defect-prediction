from __future__ import annotations

from pathlib import Path

import pandas as pd

PHASE_COLS: dict[str, str] = {
    "P1": "P1_Check_Result",
    "P2": "P2_Check_Result",
    "P3": "P3_Check_Result",
}

CTRL_COLS: dict[str, str] = {
    "P1": "Control_Type_P1",
    "P2": "Control_Type_P2",
    "P3": "Control_Type_P3",
}

# Variables de process (leviers actionnables)
FEATURE_COLS: list[str] = [
    "Shift",
    "Operator_Experience_Months",
    "Hours_Into_Shift",
    "Hours_Since_Maintenance",
    "Crimp_Machine_Lifetime_Hours",
    "Length_Tolerance_Pct",
    "Crimping_Mode",
    "Station_P1_ID",
    "Station_Sub_ID",
    "Wait_P1_P2_min",
    "Wait_P2_P3_min",
    "Wait_P1_P3_min",
]

# Variables liées aux contrôles en ligne (connues avant le test final)
CONTROL_FEATURES: list[str] = [
    "Control_Type_P1",
    "Control_Type_P2",
    "Control_Type_P3",
    "Poka_Yoke_Active",
    "P1_Check_Result",
    "P2_Check_Result",
    "P3_Check_Result",
]

MODEL_FEATURES: list[str] = FEATURE_COLS + CONTROL_FEATURES

# Variables traitées comme catégorielles par le modèle
CATEGORICAL_FEATURES: list[str] = [
    "Shift",
    "Crimping_Mode",
    "Station_P1_ID",
    "Station_Sub_ID",
    "Control_Type_P1",
    "Control_Type_P2",
    "Control_Type_P3",
    "Poka_Yoke_Active",
    "P1_Check_Result",
    "P2_Check_Result",
    "P3_Check_Result",
]

ID_COL = "Product_ID"
FINAL_TEST_COL = "Electrical_Test_Fail"

# Familles de facteurs (affichage)
FEATURE_FAMILY: dict[str, str] = {
    "Shift": "Équipe",
    "Operator_Experience_Months": "Équipe",
    "Hours_Into_Shift": "Équipe",
    "Hours_Since_Maintenance": "Machine & usure",
    "Crimp_Machine_Lifetime_Hours": "Machine & usure",
    "Length_Tolerance_Pct": "Machine & usure",
    "Crimping_Mode": "Machine & usure",
    "Station_P1_ID": "Machine & usure",
    "Station_Sub_ID": "Machine & usure",
    "Wait_P1_P2_min": "Attentes",
    "Wait_P2_P3_min": "Attentes",
    "Wait_P1_P3_min": "Attentes",
    "Control_Type_P1": "Contrôles",
    "Control_Type_P2": "Contrôles",
    "Control_Type_P3": "Contrôles",
    "Poka_Yoke_Active": "Contrôles",
    "P1_Check_Result": "Contrôles",
    "P2_Check_Result": "Contrôles",
    "P3_Check_Result": "Contrôles",
}

LABELS_FR: dict[str, str] = {
    "Shift": "Équipe (shift)",
    "Operator_Experience_Months": "Expérience opérateur",
    "Hours_Into_Shift": "Heure dans le shift",
    "Hours_Since_Maintenance": "Heures depuis maintenance",
    "Crimp_Machine_Lifetime_Hours": "Âge machine de sertissage",
    "Length_Tolerance_Pct": "Tolérance de longueur",
    "Crimping_Mode": "Mode de sertissage",
    "Station_P1_ID": "Poste P1",
    "Station_Sub_ID": "Poste sous-assemblage",
    "Wait_P1_P2_min": "Attente P1→P2",
    "Wait_P2_P3_min": "Attente P2→P3",
    "Wait_P1_P3_min": "Attente P1→P3 (sans P2)",
    "Control_Type_P1": "Contrôle P1",
    "Control_Type_P2": "Contrôle P2",
    "Control_Type_P3": "Contrôle P3",
    "Poka_Yoke_Active": "Poka-yoke actif",
    "P1_Check_Result": "Résultat P1",
    "P2_Check_Result": "Résultat P2",
    "P3_Check_Result": "Résultat P3",
}

BARRIER_LABELS_FR: dict[str, str] = {
    "Micrometer_Sample": "Micromètre",
    "Pull_Tester": "Test de traction",
    "Visual_Operator": "Visuel opérateur",
    "CFM_100_Percent": "CFM 100 %",
    "Dimensional_Check": "Contrôle dimensionnel",
    "Work_Instruction_Scan": "Scan instruction",
    "Visual_Board": "Visuel panneau",
    "Presence_Sensors": "Capteurs de présence",
    "Pick_To_Light": "Pick-to-light",
}


def load_observed_dataset(data_path: Path) -> pd.DataFrame:
    if not data_path.exists():
        raise FileNotFoundError(f"Fichier observé introuvable : {data_path}")
    return pd.read_csv(data_path)


def available_features(df: pd.DataFrame) -> list[str]:
    return [c for c in FEATURE_COLS if c in df.columns]


def is_nok_result(series: pd.Series) -> pd.Series:
    """Identifie les statuts NOK_Rework et NOK_Scrap."""
    s = series.fillna("").astype(str).str.strip()
    return s.str.startswith("NOK")


def is_scrap_result(series: pd.Series) -> pd.Series:
    """Identifie les pièces rebutées en ligne."""
    s = series.fillna("").astype(str).str.strip()
    return s == "NOK_Scrap"
