from __future__ import annotations

import io
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
CHECKPOINT_PATH = ROOT / "models" / "detection_error_src.pt"

MACHINES = ["MACH_01", "MACH_02", "MACH_03", "MACH_04", "MACH_05"]
OPERATORS = [f"OP_{i:02d}" for i in range(1, 9)]
SENSORS = ["SENS_01", "SENS_02", "SENS_03", "SENS_04"]
INSPECTORS = ["INSP_01", "INSP_02", "INSP_03", "INSP_04"]
ALL_ENTITIES = MACHINES + OPERATORS + SENSORS + INSPECTORS

NUM_COLS = [
    "Step_Order",
    "Total_Cable_Steps",
    "Num_Machine_Ops",
    "Num_Manual_Ops",
    "Hours_Into_Shift",
    "Machine_Hours_Since_Maint",
    "Machine_Vibration_mm_s",
    "Machine_Temp_C",
    "Machine_Cycle_Time_sec",
    "Operator_Exp_Months",
    "Operator_Handling_Time_sec",
    "Sensor_Calibration_Drift",
    "Sensor_Anomaly_Score",
    "Sensor_Error_Flag",
    "Inspection_Duration_sec",
    "Human_Error_Flag",
    "Step_Observed_Error",
    "Confirmed_Physical_Defect",
]

CAT_COLS = [
    "Shift",
    "Operation_Mode",
    "Operation_Type",
    "Machine_ID",
    "Operator_ID",
    "Sensor_ID",
    "Inspector_ID",
    "Control_Mode",
]

GROUP_COL = "Batch_ID"
REQUIRED_CSV_COLS = [GROUP_COL] + CAT_COLS + NUM_COLS


# --------------------------------------------------------------------------- #
# Architecture PyTorch identique au notebook d'entraînement
# --------------------------------------------------------------------------- #
class AttentionDeepSetsDiagnostic(nn.Module):
    def __init__(self, in_features: int, hidden_dim: int = 128, num_targets: int = 21):
        super().__init__()
        self.phi = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.attn_score = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, num_targets),
        )
        self.rho = nn.Sequential(
            nn.Linear(hidden_dim + hidden_dim * num_targets, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(hidden_dim * 2, num_targets),
        )
        self.num_targets = num_targets

    def forward(self, x_events: torch.Tensor, group_idx: torch.Tensor, num_groups: int) -> torch.Tensor:
        h = self.phi(x_events)
        dev = x_events.device
        dim = h.size(1)

        # 1. Mean Pooling
        sum_pool = torch.zeros((num_groups, dim), device=dev, dtype=h.dtype)
        sum_pool.index_add_(0, group_idx, h)
        counts = torch.zeros((num_groups, 1), device=dev, dtype=h.dtype)
        counts.index_add_(0, group_idx, torch.ones((h.size(0), 1), device=dev, dtype=h.dtype))
        mean_pool = sum_pool / counts.clamp(min=1.0)

        # 2. Attention Pooling par entité cible
        scores = self.attn_score(h)
        max_scores = torch.full((num_groups, self.num_targets), -1e9, device=dev, dtype=h.dtype)
        max_scores.scatter_reduce_(
            0, group_idx.unsqueeze(1).expand(-1, self.num_targets), scores, reduce="amax", include_self=True
        )
        exp_scores = torch.exp(scores - max_scores[group_idx])
        denom = torch.zeros((num_groups, self.num_targets), device=dev, dtype=h.dtype)
        denom.index_add_(0, group_idx, exp_scores)
        attn_weights = exp_scores / denom[group_idx].clamp(min=1e-8)

        weighted_h = attn_weights.unsqueeze(-1) * h.unsqueeze(1)
        attn_pool = torch.zeros((num_groups, self.num_targets, dim), device=dev, dtype=h.dtype)
        attn_pool.index_add_(0, group_idx, weighted_h)
        attn_flat = attn_pool.reshape(num_groups, -1)

        # 3. Prédiction des logits
        combined = torch.cat([mean_pool, attn_flat], dim=1)
        return self.rho(combined)


@st.cache_resource
def load_deepsets_checkpoint():
    if not CHECKPOINT_PATH.exists():
        return None
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)

    model = AttentionDeepSetsDiagnostic(
        in_features=int(ckpt["in_features"]),
        hidden_dim=int(ckpt.get("hidden_dim", 128)),
        num_targets=int(ckpt.get("num_targets", len(ALL_ENTITIES))),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    return {
        "model": model,
        "scaler": ckpt["scaler"],
        "feature_cols": list(ckpt["feature_cols"]),
        "entities": list(ckpt.get("entities", ALL_ENTITIES)),
        "threshold": float(ckpt.get("threshold", 0.30)),
        "device": device,
    }


def _entity_family(entity: str) -> str:
    if entity.startswith("MACH_"):
        return "Machine"
    if entity.startswith("OP_"):
        return "Opérateur"
    if entity.startswith("SENS_"):
        return "Capteur"
    if entity.startswith("INSP_"):
        return "Inspecteur"
    return "Autre"


def _build_template_csv() -> str:
    sample_rows = [
        {
            "Batch_ID": "BATCH_TEST_01",
            "Shift": "Matin",
            "Operation_Mode": "Auto",
            "Operation_Type": "Crimping",
            "Machine_ID": "MACH_02",
            "Operator_ID": "NONE",
            "Sensor_ID": "SENS_01",
            "Inspector_ID": "NONE",
            "Control_Mode": "Automated",
            "Step_Order": 1,
            "Total_Cable_Steps": 4,
            "Num_Machine_Ops": 2,
            "Num_Manual_Ops": 2,
            "Hours_Into_Shift": 3.5,
            "Machine_Hours_Since_Maint": 180.0,
            "Machine_Vibration_mm_s": 2.4,
            "Machine_Temp_C": 58.2,
            "Machine_Cycle_Time_sec": 4.1,
            "Operator_Exp_Months": 0.0,
            "Operator_Handling_Time_sec": 0.0,
            "Sensor_Calibration_Drift": 0.12,
            "Sensor_Anomaly_Score": 0.65,
            "Sensor_Error_Flag": 0,
            "Inspection_Duration_sec": 0.0,
            "Human_Error_Flag": 0,
            "Step_Observed_Error": 1,
            "Confirmed_Physical_Defect": 1,
        },
        {
            "Batch_ID": "BATCH_TEST_01",
            "Shift": "Matin",
            "Operation_Mode": "Manual",
            "Operation_Type": "Assembly",
            "Machine_ID": "NONE",
            "Operator_ID": "OP_04",
            "Sensor_ID": "NONE",
            "Inspector_ID": "INSP_02",
            "Control_Mode": "Visual",
            "Step_Order": 2,
            "Total_Cable_Steps": 4,
            "Num_Machine_Ops": 2,
            "Num_Manual_Ops": 2,
            "Hours_Into_Shift": 3.6,
            "Machine_Hours_Since_Maint": 0.0,
            "Machine_Vibration_mm_s": 0.0,
            "Machine_Temp_C": 0.0,
            "Machine_Cycle_Time_sec": 0.0,
            "Operator_Exp_Months": 14.0,
            "Operator_Handling_Time_sec": 18.5,
            "Sensor_Calibration_Drift": 0.0,
            "Sensor_Anomaly_Score": 0.0,
            "Sensor_Error_Flag": 0,
            "Inspection_Duration_sec": 6.2,
            "Human_Error_Flag": 0,
            "Step_Observed_Error": 0,
            "Confirmed_Physical_Defect": 0,
        },
    ]
    return pd.DataFrame(sample_rows)[REQUIRED_CSV_COLS].to_csv(index=False)


def _render_csv_schema_guide() -> None:
    with st.expander("📋 Structure et colonnes obligatoires du fichier CSV à importer", expanded=True):
        st.markdown(
            f"Le fichier CSV doit contenir les événements de production regroupés par **`{GROUP_COL}`** "
            f"(**{len(REQUIRED_CSV_COLS)} colonnes obligatoires** au total ; la colonne `Cable_ID` est optionnelle)."
        )

        schema_rows = [
            {"Colonne": "Batch_ID", "Type": "Texte (ID)", "Rôle / Exemple": "Identifiant du lot à diagnostiquer (ex: BATCH_0105)"},
            {"Colonne": "Shift", "Type": "Catégoriel", "Rôle / Exemple": "Équipe de travail (Matin, Apres-Midi, Nuit)"},
            {"Colonne": "Operation_Mode", "Type": "Catégoriel", "Rôle / Exemple": "Mode opératoire (Auto, Manual)"},
            {"Colonne": "Operation_Type", "Type": "Catégoriel", "Rôle / Exemple": "Type d'opération (Cutting, Crimping, Assembly, Inspection...)"},
            {"Colonne": "Machine_ID", "Type": "Catégoriel", "Rôle / Exemple": "MACH_01 à MACH_05 ou NONE si manuel"},
            {"Colonne": "Operator_ID", "Type": "Catégoriel", "Rôle / Exemple": "OP_01 à OP_08 ou NONE si automatique"},
            {"Colonne": "Sensor_ID", "Type": "Catégoriel", "Rôle / Exemple": "SENS_01 à SENS_04 ou NONE"},
            {"Colonne": "Inspector_ID", "Type": "Catégoriel", "Rôle / Exemple": "INSP_01 à INSP_04 ou NONE"},
            {"Colonne": "Control_Mode", "Type": "Catégoriel", "Rôle / Exemple": "Mode de contrôle (Automated, Visual, Instrumental...)"},
            {"Colonne": "Step_Order", "Type": "Numérique (int)", "Rôle / Exemple": "Ordre de l'étape sur le câble (1, 2, 3...)"},
            {"Colonne": "Total_Cable_Steps", "Type": "Numérique (int)", "Rôle / Exemple": "Nombre total d'étapes du câble"},
            {"Colonne": "Num_Machine_Ops", "Type": "Numérique (int)", "Rôle / Exemple": "Nombre d'opérations machines sur le câble"},
            {"Colonne": "Num_Manual_Ops", "Type": "Numérique (int)", "Rôle / Exemple": "Nombre d'opérations manuelles sur le câble"},
            {"Colonne": "Hours_Into_Shift", "Type": "Numérique (float)", "Rôle / Exemple": "Heures écoulées depuis le début du shift"},
            {"Colonne": "Machine_Hours_Since_Maint", "Type": "Numérique (float)", "Rôle / Exemple": "Heures machine depuis la dernière maintenance"},
            {"Colonne": "Machine_Vibration_mm_s", "Type": "Numérique (float)", "Rôle / Exemple": "Vibration machine en mm/s"},
            {"Colonne": "Machine_Temp_C", "Type": "Numérique (float)", "Rôle / Exemple": "Température machine en °C"},
            {"Colonne": "Machine_Cycle_Time_sec", "Type": "Numérique (float)", "Rôle / Exemple": "Temps de cycle machine en secondes"},
            {"Colonne": "Operator_Exp_Months", "Type": "Numérique (float)", "Rôle / Exemple": "Expérience opérateur en mois"},
            {"Colonne": "Operator_Handling_Time_sec", "Type": "Numérique (float)", "Rôle / Exemple": "Temps de manipulation opérateur (s)"},
            {"Colonne": "Sensor_Calibration_Drift", "Type": "Numérique (float)", "Rôle / Exemple": "Dérive de calibration du capteur"},
            {"Colonne": "Sensor_Anomaly_Score", "Type": "Numérique (float)", "Rôle / Exemple": "Score d'anomalie capteur [0..1]"},
            {"Colonne": "Sensor_Error_Flag", "Type": "Binaire (0/1)", "Rôle / Exemple": "1 si erreur capteur déclenchée, sinon 0"},
            {"Colonne": "Inspection_Duration_sec", "Type": "Numérique (float)", "Rôle / Exemple": "Durée d'inspection en secondes"},
            {"Colonne": "Human_Error_Flag", "Type": "Binaire (0/1)", "Rôle / Exemple": "1 si erreur humaine signalée, sinon 0"},
            {"Colonne": "Step_Observed_Error", "Type": "Binaire (0/1)", "Rôle / Exemple": "1 si défaut observé à cette étape, sinon 0"},
            {"Colonne": "Confirmed_Physical_Defect", "Type": "Binaire (0/1)", "Rôle / Exemple": "1 si défaut physique confirmé, sinon 0"},
        ]
        st.dataframe(pd.DataFrame(schema_rows), width="stretch", hide_index=True, height=340)

        st.download_button(
            label="⬇️ Télécharger un modèle CSV d'exemple (template)",
            data=_build_template_csv(),
            file_name="modele_diagnostic_lot.csv",
            mime="text/csv",
        )


def predict_batches_from_df(df_raw: pd.DataFrame, bundle: dict, threshold: float) -> pd.DataFrame:
    df_work = df_raw.copy()
    df_work[GROUP_COL] = df_work[GROUP_COL].astype(str)

    # Préparation identique au notebook d'entraînement
    df_num = df_work[NUM_COLS].apply(pd.to_numeric, errors="coerce").fillna(0.0).copy()
    df_cat = pd.get_dummies(df_work[CAT_COLS].fillna("NONE").astype(str), dtype=np.float32)

    X_raw = pd.concat([df_num, df_cat], axis=1)

    # Alignement strict avec les colonnes exactes du scaler / modèle entraîné
    feature_cols = bundle["feature_cols"]
    X_aligned = X_raw.reindex(columns=feature_cols, fill_value=0.0).astype(np.float32)

    scaler = bundle["scaler"]
    X_scaled_arr = scaler.transform(X_aligned).astype(np.float32)
    X_scaled_df = pd.DataFrame(X_scaled_arr, columns=feature_cols)
    X_scaled_df[GROUP_COL] = df_work[GROUP_COL].values

    model = bundle["model"]
    device = bundle["device"]
    entities = bundle["entities"]

    results = []
    with torch.no_grad():
        for batch_id, grp in X_scaled_df.groupby(GROUP_COL, sort=True):
            feats_np = grp[feature_cols].values.astype(np.float32)
            x_tensor = torch.tensor(feats_np, dtype=torch.float32, device=device)
            g_idx = torch.zeros((x_tensor.size(0),), dtype=torch.long, device=device)

            logits = model(x_tensor, g_idx, num_groups=1)
            probs = torch.sigmoid(logits).squeeze(0).cpu().numpy()

            detected = [
                f"{ent} ({prob*100:.1f}%)"
                for ent, prob in zip(entities, probs)
                if prob >= threshold
            ]
            top_idx = int(np.argmax(probs))

            row_out = {
                "Batch_ID": batch_id,
                "Nb_Evenements": len(grp),
                "Source_Principale": entities[top_idx],
                "Proba_Max (%)": round(float(probs[top_idx]) * 100, 2),
                "Sources_Detectees (seuil)": ", ".join(detected) if detected else "Aucune source au-dessus du seuil",
            }
            for ent, prob in zip(entities, probs):
                row_out[ent] = round(float(prob) * 100, 2)
            results.append(row_out)

    return pd.DataFrame(results)


def build_excel_report(df_results: pd.DataFrame, df_input: pd.DataFrame, threshold: float) -> bytes:
    """Génère un classeur Excel multi-onglets formaté avec mise en forme conditionnelle."""
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.formatting.rule import CellIsRule
    from openpyxl.utils import get_column_letter

    buffer = io.BytesIO()
    summary_cols = [
        "Batch_ID",
        "Nb_Evenements",
        "Source_Principale",
        "Proba_Max (%)",
        "Sources_Detectees (seuil)",
    ]
    df_summary = df_results[summary_cols].copy()
    df_summary.insert(2, "Seuil_Utilise (%)", round(threshold * 100, 1))

    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        df_summary.to_excel(writer, sheet_name="Synthese_Lots", index=False)
        df_results.to_excel(writer, sheet_name="Probabilites_21_Sources", index=False)
        df_input.head(500).to_excel(writer, sheet_name="Donnees_Importees", index=False)

        header_fill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
        header_font = Font(color="FFFFFF", bold=True)
        alert_fill = PatternFill(start_color="FFC7CE", end_color="FFC7CE", fill_type="solid")
        alert_font = Font(color="9C0006", bold=True)

        for sheet_name in writer.sheets:
            ws = writer.sheets[sheet_name]
            ws.freeze_panes = "A2"
            ws.auto_filter.ref = ws.dimensions

            # Style des en-têtes
            for cell in ws[1]:
                cell.fill = header_fill
                cell.font = header_font
                cell.alignment = Alignment(horizontal="center", vertical="center")

            # Ajustement automatique de la largeur des colonnes
            for col_cells in ws.columns:
                col_letter = get_column_letter(col_cells[0].column)
                max_len = max(len(str(c.value or "")) for c in col_cells[:100])
                ws.column_dimensions[col_letter].width = min(max(max_len + 4, 14), 45)

        # Mise en évidence des probabilités >= seuil dans l'onglet Probabilites_21_Sources
        ws_probs = writer.sheets["Probabilites_21_Sources"]
        if ws_probs.max_row >= 2 and ws_probs.max_column >= 6:
            start_col = get_column_letter(6)
            end_col = get_column_letter(ws_probs.max_column)
            cell_range = f"{start_col}2:{end_col}{ws_probs.max_row}"
            ws_probs.conditional_formatting.add(
                cell_range,
                CellIsRule(
                    operator="greaterThanOrEqual",
                    formula=[str(round(threshold * 100, 2))],
                    fill=alert_fill,
                    font=alert_font,
                ),
            )

    buffer.seek(0)
    return buffer.getvalue()


def main() -> None:
    st.title("Diagnostic Multi-Source par Lot (Deep Sets)")
    st.caption(
        "Importez un fichier CSV d'événements de production pour identifier les sources d'erreurs "
        "(Machines, Opérateurs, Capteurs, Inspecteurs) responsables des défauts d'un lot."
    )

    bundle = load_deepsets_checkpoint()
    if bundle is None:
        st.error(
            f"Checkpoint introuvable : `{CHECKPOINT_PATH}`. "
            "Exécutez d'abord le notebook d'entraînement Deep Sets pour sauvegarder `models/detection_error_src.pt`."
        )
        return

    # 1. Affichage des données attendues dans le CSV
    _render_csv_schema_guide()

    # 2. Import du fichier CSV et paramètres
    st.subheader("1. Importer un lot à tester (CSV)")
    c_up, c_thr = st.columns([2.2, 1])
    with c_up:
        uploaded_csv = st.file_uploader(
            "Choisissez le fichier CSV contenant les événements du ou des lots",
            type=["csv"],
            key="batch_diag_csv",
        )
    with c_thr:
        threshold = st.slider(
            "Seuil de décision C",
            min_value=0.05,
            max_value=0.95,
            value=float(bundle["threshold"]),
            step=0.05,
            help="Une entité est signalée comme source probable si sa probabilité dépasse ce seuil.",
        )

    if uploaded_csv is None:
        st.info("Importez un fichier CSV conforme à la structure ci-dessus pour lancer le diagnostic.")
        return

    try:
        df_input = pd.read_csv(uploaded_csv)
    except Exception as exc:
        st.error(f"Impossible de lire le fichier CSV : {exc}")
        return

    missing_cols = [c for c in REQUIRED_CSV_COLS if c not in df_input.columns]
    if missing_cols:
        st.error(
            f"Le fichier CSV importé est invalide. Colonnes obligatoires manquantes ({len(missing_cols)}) : "
            f"`{', '.join(missing_cols)}`"
        )
        return

    if df_input.empty:
        st.warning("Le fichier CSV importé est vide.")
        return

    st.success(
        f"Fichier valide : **{len(df_input):,}** événements répartis sur "
        f"**{df_input[GROUP_COL].nunique()}** lot(s) (`{GROUP_COL}`).".replace(",", " ")
    )

    with st.expander("Aperçu des données importées (10 premières lignes)"):
        st.dataframe(df_input.head(10), width="stretch", hide_index=True)

    # 3. Exécution du diagnostic (stocké en session_state pour que les téléchargements ne réinitialisent pas la page)
    if st.button("Lancer le diagnostic multi-source", type="primary"):
        with st.spinner("Analyse des séquences d'événements par Deep Sets..."):
            st.session_state["diag_lot_results"] = predict_batches_from_df(df_input, bundle, threshold)
            st.session_state["diag_lot_threshold"] = threshold

    df_results = st.session_state.get("diag_lot_results")
    if df_results is not None:
        # Recalcul dynamique de la colonne Sources_Detectees si l'utilisateur déplace le curseur du seuil
        entities = bundle["entities"]
        df_display = df_results.copy()
        detected_list = []
        for _, r in df_display.iterrows():
            det = [f"{ent} ({r[ent]:.1f}%)" for ent in entities if float(r[ent]) >= threshold * 100]
            detected_list.append(", ".join(det) if det else "Aucune source au-dessus du seuil")
        df_display["Sources_Detectees (seuil)"] = detected_list

        st.subheader("2. Résultats globaux par lot")
        summary_cols = [
            "Batch_ID",
            "Nb_Evenements",
            "Source_Principale",
            "Proba_Max (%)",
            "Sources_Detectees (seuil)",
        ]
        st.dataframe(df_display[summary_cols], width="stretch", hide_index=True)

        # Boutons d'export CSV et Excel côte à côte
        col_dl1, col_dl2 = st.columns(2)
        with col_dl1:
            csv_export = df_display.to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                label="⬇️ Télécharger le rapport CSV",
                data=csv_export,
                file_name="diagnostic_multisource_resultats.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with col_dl2:
            excel_export = build_excel_report(df_display, df_input, threshold)
            st.download_button(
                label="📊 Télécharger le rapport Excel (.xlsx)",
                data=excel_export,
                file_name="diagnostic_multisource_resultats.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
            )

        # Détail visuel pour un lot sélectionné
        st.subheader("3. Détail des probabilités par entité (21 sources)")
        selected_batch = st.selectbox(
            "Sélectionner un lot à inspecter en détail",
            df_display["Batch_ID"].tolist(),
        )
        row_sel = df_display[df_display["Batch_ID"] == selected_batch].iloc[0]

        df_detail = pd.DataFrame(
            {
                "Entité": entities,
                "Catégorie": [_entity_family(e) for e in entities],
                "Probabilité (%)": [float(row_sel[e]) for e in entities],
            }
        ).sort_values("Probabilité (%)", ascending=True)

        fig = px.bar(
            df_detail,
            x="Probabilité (%)",
            y="Entité",
            color="Catégorie",
            orientation="h",
            title=f"Profil de risque multi-source — Lot {selected_batch} (seuil = {threshold*100:.0f}%)",
            height=540,
        )
        fig.add_vline(
            x=threshold * 100,
            line_dash="dash",
            line_color="red",
            annotation_text=f"Seuil ({threshold*100:.0f}%)",
        )
        fig.update_layout(xaxis_range=[0, 100], margin=dict(l=10, r=20, t=45, b=20))
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
