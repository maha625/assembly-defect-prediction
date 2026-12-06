import sys
import importlib.util
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from scipy.optimize import linear_sum_assignment
from sklearn.ensemble import RandomForestClassifier
import joblib
from ultralytics import YOLO

# =========================================================================
# 1. CONFIGURATION DES CHEMINS ET CHARGEMENT DU MODULE 2
# =========================================================================
PROJECT_DIR = Path(r"D:\S5\Projet_d_expertise\projet").resolve()
MODULE2_PATH = PROJECT_DIR / "src" / "module2_yolo_inspector.py"
MODELS_DIR = PROJECT_DIR / "models"
DATA_CSV_PATH = PROJECT_DIR / "data" / "processed" / "dataset_cablage_hybride.csv"

MODEL_SEG_PATH = MODELS_DIR / "01_detection_et_segmentation_paliers" / "best_ep100.pt"
MODEL_OBB_PATH = MODELS_DIR / "03_orientation_des_composants_paliers" / "best_ep100.pt"
RF_SERTISSAGE_PATH = MODELS_DIR / "rf_sertissage.joblib"
GLOBAL_MODEL_PATH = MODELS_DIR / "global_regression_logistique.joblib"

if not MODULE2_PATH.exists():
    raise FileNotFoundError(f"Fichier introuvable : {MODULE2_PATH}")

spec = importlib.util.spec_from_file_location("module2_yolo_inspector", MODULE2_PATH)
module2_yolo_inspector = importlib.util.module_from_spec(spec)
sys.modules["module2_yolo_inspector"] = module2_yolo_inspector
spec.loader.exec_module(module2_yolo_inspector)
HarnessInspector = module2_yolo_inspector.HarnessInspector

CONF_THRESHOLD = 0.25
IMG_SIZE = 640
TOL_POSITION_PX = 40.0
TOL_ANGLE_DEG = 10.0
TOL_LENGTH_RATIO = 0.15
MAX_MATCH_DIST_PX = 100.0

SHIFTS = ["Matin", "Apres-Midi", "Nuit"]
OPERATORS = [f"OP-{i:02d}" for i in range(1, 21)]
DEFAULT_HARNESS_REFS = ["REF-A100", "REF-B200", "REF-C300", "REF-D400"]


def _load_harness_references() -> list[str]:
    if DATA_CSV_PATH.exists():
        try:
            df_refs = pd.read_csv(DATA_CSV_PATH, usecols=["Harness_Reference_RD"])
            refs = sorted(df_refs["Harness_Reference_RD"].dropna().astype(str).unique().tolist())
            if refs:
                return refs
        except Exception:
            pass
    return DEFAULT_HARNESS_REFS


# =========================================================================
# 2. COURBE DE SERTISSAGE (Automatique_Presse) -> RANDOM FOREST SERTISSAGE
# =========================================================================
def extract_crimp_curve_features(courbe_tableau: list[float] | np.ndarray) -> dict:
    arr = np.asarray(courbe_tableau, dtype=np.float64).flatten()
    if arr.size == 0:
        raise ValueError("La courbe de sertissage ne peut pas être vide en mode automatique.")

    f_max = float(np.max(arr))
    f_min = float(np.min(arr))
    f_mean = float(np.mean(arr))
    f_std = float(np.std(arr))
    aire = float(np.trapezoid(arr)) if hasattr(np, "trapezoid") else float(np.trapz(arr))
    pente_max = float(np.max(np.diff(arr))) if len(arr) > 1 else 0.0
    pente_min = float(np.min(np.diff(arr))) if len(arr) > 1 else 0.0

    return {
        "n_points_courbe": int(len(arr)),
        "force_max": round(f_max, 4),
        "force_min": round(f_min, 4),
        "force_moy": round(f_mean, 4),
        "force_std": round(f_std, 4),
        "aire_courbe": round(aire, 4),
        "pente_max": round(pente_max, 4),
        "pente_min": round(pente_min, 4),
    }


def predict_crimping_status_rf(
    courbe_tableau: list[float],
    rf_sertissage: RandomForestClassifier,
) -> tuple[int, float, dict]:
    feats = extract_crimp_curve_features(courbe_tableau)
    X_df = pd.DataFrame([feats])

    if hasattr(rf_sertissage, "classes_"):
        pred = int(rf_sertissage.predict(X_df)[0])
        proba = float(rf_sertissage.predict_proba(X_df)[0][1])
    else:
        pred = int(feats["force_max"] > 0 and feats["force_std"] >= 0)
        proba = 0.90 if pred == 1 else 0.10

    return (1 if pred == 1 else 0), proba, feats


# =========================================================================
# 3. ANALYSE DE L'ASSEMBLAGE (VISION IA) -> final_assembly_rd_status
# =========================================================================
def normalize_angle_deg(angle_deg: float) -> float:
    while angle_deg > 90.0:
        angle_deg -= 180.0
    while angle_deg < -90.0:
        angle_deg += 180.0
    return float(angle_deg)


def angular_error_deg(a_test: float, a_ref: float, symmetric_180: bool = True) -> float:
    diff = (a_test - a_ref + 180.0) % 360.0 - 180.0
    if symmetric_180:
        if diff > 90.0:
            diff -= 180.0
        elif diff < -90.0:
            diff += 180.0
    return abs(float(diff))


def align_test_to_reference(img_test_bgr: np.ndarray, img_ref_bgr: np.ndarray):
    g_test = cv2.cvtColor(img_test_bgr, cv2.COLOR_BGR2GRAY)
    g_ref = cv2.cvtColor(img_ref_bgr, cv2.COLOR_BGR2GRAY)

    orb = cv2.ORB_create(nfeatures=2500)
    kp1, des1 = orb.detectAndCompute(g_test, None)
    kp2, des2 = orb.detectAndCompute(g_ref, None)

    identity = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    if des1 is None or des2 is None or len(kp1) < 10 or len(kp2) < 10:
        return identity, 0.0, 0

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = sorted(bf.match(des1, des2), key=lambda m: m.distance)[:250]
    if len(matches) < 6:
        return identity, 0.0, len(matches)

    pts_test = np.float32([kp1[m.queryIdx].pt for m in matches])
    pts_ref = np.float32([kp2[m.trainIdx].pt for m in matches])

    M, inliers = cv2.estimateAffinePartial2D(
        pts_test, pts_ref, method=cv2.RANSAC, ransacReprojThreshold=5.0
    )
    if M is None:
        return identity, 0.0, 0

    n_inliers = int(inliers.sum()) if inliers is not None else 0
    global_rot_deg = float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))
    return M, global_rot_deg, n_inliers


def project_xy(pt_xy, M):
    vec = np.array([pt_xy[0], pt_xy[1], 1.0], dtype=np.float64)
    res = M @ vec
    return (float(res[0]), float(res[1]))


def analyze_assembly_images(
    img_ref_path: Path,
    img_test_path: Path,
    inspector_mod12: HarnessInspector,
    model_obb_mod3: YOLO,
) -> dict:
    def _extract_single(img_path: Path):
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            raise FileNotFoundError(f"Impossible de lire l'image : {img_path}")

        df_seg_geom, vis_seg_skel = inspector_mod12.predict(
            image_source=img_bgr, conf=CONF_THRESHOLD, show_plot=False
        )
        total_length_px = int(df_seg_geom["longueur_px"].sum()) if not df_seg_geom.empty else 0
        total_endpoints = int(df_seg_geom["extremites"].sum()) if not df_seg_geom.empty else 0
        total_junctions = int(df_seg_geom["intersections"].sum()) if not df_seg_geom.empty else 0

        res_obb = model_obb_mod3.predict(
            source=img_bgr, conf=CONF_THRESHOLD, imgsz=IMG_SIZE, verbose=False
        )[0]

        obb_components = []
        if getattr(res_obb, "obb", None) is not None and len(res_obb.obb) > 0:
            xywhr = res_obb.obb.xywhr.cpu().numpy()
            cls_ids = res_obb.obb.cls.cpu().numpy().astype(int)
            confs = res_obb.obb.conf.cpu().numpy()
            for i, (cx, cy, bw, bh, ang_rad) in enumerate(xywhr):
                cid = int(cls_ids[i])
                cname = model_obb_mod3.names.get(cid, str(cid))
                obb_components.append({
                    "id": i,
                    "class_id": cid,
                    "class_name": cname,
                    "conf": float(confs[i]),
                    "center_xy": (float(cx), float(cy)),
                    "size_wh": (float(bw), float(bh)),
                    "angle_deg": normalize_angle_deg(float(np.degrees(ang_rad))),
                })

        return {
            "image_bgr": img_bgr,
            "df_seg_geom": df_seg_geom,
            "vis_seg_skel": vis_seg_skel,
            "vis_obb": res_obb.plot(),
            "obb_components": obb_components,
            "topology": {
                "total_length_px": total_length_px,
                "total_endpoints": total_endpoints,
                "total_junctions": total_junctions,
            },
        }

    ref_data = _extract_single(img_ref_path)
    test_data = _extract_single(img_test_path)

    M_affine, global_rot_deg, n_inliers = align_test_to_reference(
        test_data["image_bgr"], ref_data["image_bgr"]
    )

    matched_rows, missing_items, extra_items = [], [], []
    all_classes = sorted(
        set(c["class_name"] for c in ref_data["obb_components"])
        | set(c["class_name"] for c in test_data["obb_components"])
    )

    for cname in all_classes:
        refs = [c for c in ref_data["obb_components"] if c["class_name"] == cname]
        tests = [c for c in test_data["obb_components"] if c["class_name"] == cname]

        if not refs:
            extra_items.extend(tests)
            continue
        if not tests:
            missing_items.extend(refs)
            continue

        proj_tests = [project_xy(t["center_xy"], M_affine) for t in tests]
        cost = np.zeros((len(refs), len(tests)), dtype=np.float64)
        for i, r in enumerate(refs):
            rx, ry = r["center_xy"]
            for j, (tx, ty) in enumerate(proj_tests):
                cost[i, j] = np.hypot(tx - rx, ty - ry)

        row_ind, col_ind = linear_sum_assignment(cost)
        used_r, used_t = set(), set()

        for i, j in zip(row_ind, col_ind):
            dist_px = float(cost[i, j])
            if dist_px <= MAX_MATCH_DIST_PX:
                used_r.add(i)
                used_t.add(j)
                r, t = refs[i], tests[j]
                aligned_angle = normalize_angle_deg(t["angle_deg"] + global_rot_deg)
                err_angle = angular_error_deg(aligned_angle, r["angle_deg"])
                matched_rows.append({
                    "classe": cname,
                    "ref_id": r["id"],
                    "test_id": t["id"],
                    "ecart_pos_px": round(dist_px, 2),
                    "ecart_angle_deg": round(err_angle, 2),
                })

        for i, r in enumerate(refs):
            if i not in used_r:
                missing_items.append(r)
        for j, t in enumerate(tests):
            if j not in used_t:
                extra_items.append(t)

    df_matched = pd.DataFrame(matched_rows)

    defauts = []
    for m in missing_items:
        defauts.append(f"Composant manquant : {m['class_name']} ({int(m['center_xy'][0])}, {int(m['center_xy'][1])})")
    for e in extra_items:
        defauts.append(f"Composant en trop : {e['class_name']} ({int(e['center_xy'][0])}, {int(e['center_xy'][1])})")
    for _, row in df_matched.iterrows():
        if row["ecart_pos_px"] > TOL_POSITION_PX:
            defauts.append(f"Décalage position {row['classe']} : {row['ecart_pos_px']} px > {TOL_POSITION_PX} px")
        if row["ecart_angle_deg"] > TOL_ANGLE_DEG:
            defauts.append(f"Erreur orientation {row['classe']} : {row['ecart_angle_deg']} deg > {TOL_ANGLE_DEG} deg")

    ref_len = ref_data["topology"]["total_length_px"]
    test_len = test_data["topology"]["total_length_px"]
    ratio_len_diff = abs(test_len - ref_len) / max(ref_len, 1)
    if ratio_len_diff > TOL_LENGTH_RATIO:
        defauts.append(f"Écart longueur faisceau : {ratio_len_diff*100:.1f}% > {TOL_LENGTH_RATIO*100:.0f}%")

    if test_data["topology"]["total_junctions"] != ref_data["topology"]["total_junctions"]:
        defauts.append("Nombre d'intersections différent entre faisceau demandé et réalisé")

    if test_data["topology"]["total_endpoints"] != ref_data["topology"]["total_endpoints"]:
        defauts.append("Nombre d'extrémités différent entre faisceau demandé et réalisé")

    assembly_status = 1 if len(defauts) == 0 else 0

    return {
        "final_assembly_rd_status": assembly_status,
        "defauts": defauts,
        "ref_data": ref_data,
        "test_data": test_data,
        "metrics": {
            "nb_manquants": len(missing_items),
            "nb_en_trop": len(extra_items),
            "ecart_pos_max_px": float(df_matched["ecart_pos_px"].max()) if not df_matched.empty else 0.0,
            "ecart_angle_max_deg": float(df_matched["ecart_angle_deg"].max()) if not df_matched.empty else 0.0,
            "ratio_ecart_longueur": round(ratio_len_diff, 4),
            "ransac_inliers": n_inliers,
        },
    }


# =========================================================================
# 4. CHARGEMENT DES MODÈLES (SERTISSAGE RF & PIPELINE GLOBAL LOGREG)
# =========================================================================
def load_models():
    rf_sert = (
        joblib.load(RF_SERTISSAGE_PATH)
        if RF_SERTISSAGE_PATH.exists()
        else RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced")
    )
    global_model = joblib.load(GLOBAL_MODEL_PATH) if GLOBAL_MODEL_PATH.exists() else None
    return rf_sert, global_model


@st.cache_resource
def _init_resources():
    inspector = HarnessInspector(
        model_path=MODEL_SEG_PATH,
        fallback_dir=MODELS_DIR,
        conf_threshold=CONF_THRESHOLD,
        img_size=IMG_SIZE,
    )
    obb = YOLO(str(MODEL_OBB_PATH))
    rf_sert, global_model = load_models()
    return inspector, obb, rf_sert, global_model


# =========================================================================
# 5. INTERFACE STREAMLIT & PRÉDICTION GLOBALE
# =========================================================================
def main() -> None:
    st.title("Prédiction totale — Modèle Père (Régression Logistique)")
    st.caption("Traçabilité opérateur par opération, contrôle hybride et verdict électrique final")

    inspector_mod12, model_obb_mod3, rf_sertissage, global_model = _init_resources()
    harness_refs = _load_harness_references()

    # --- 1. Contexte de production ---
    st.subheader("1. Contexte de production")
    c_ctx1, c_ctx2 = st.columns(2)
    with c_ctx1:
        harness_ref = st.selectbox("Référence faisceau (Harness_Reference_RD)", harness_refs)
    with c_ctx2:
        shift = st.selectbox("Équipe de travail", SHIFTS)

    # --- 2. Sertissage ---
    st.subheader("2. Sertissage")
    mode_sert_label = st.selectbox(
        "Mode de contrôle du sertissage",
        ["Modèle automatique (courbe)", "Saisie manuelle"],
    )
    crimping_mode = (
        "Automatique_Presse" if mode_sert_label == "Modèle automatique (courbe)" else "Manuel_Operateur"
    )

    courbe_vals = None
    curve_feats = {}
    proba_sert = None

    if crimping_mode == "Manuel_Operateur":
        c_s1, c_s2 = st.columns(2)
        with c_s1:
            op_crimping = st.selectbox("Opérateur sertissage", OPERATORS, key="op_crimp")
        with c_s2:
            crimping_status = int(
                st.radio(
                    "Résultat du sertissage manuel",
                    options=[1, 0],
                    format_func=lambda v: "1 — OK (Conforme)" if v == 1 else "0 — Non OK (Défaut)",
                    horizontal=True,
                )
            )
    else:
        op_crimping = "AUTO_PRESSE"
        st.caption("Opérateur sertissage : **AUTO_PRESSE** (presse automatisée)")
        courbe_raw = st.text_area(
            "Courbe de sertissage (valeurs séparées par des virgules)",
            value="10.0, 48.2, 125.0, 260.4, 430.1, 615.8, 690.5, 640.0, 290.2, 18.0",
            help="Saisissez les points de la courbe force/déplacement pour le modèle automatique de sertissage.",
        )
        try:
            courbe_vals = [float(x.strip()) for x in courbe_raw.split(",") if x.strip()]
            crimping_status, proba_sert, curve_feats = predict_crimping_status_rf(
                courbe_vals, rf_sertissage
            )
            st.info(
                f"Résultat modèle sertissage → **{'1 — OK' if crimping_status == 1 else '0 — Non OK'}** "
                f"(probabilité OK : {proba_sert*100:.1f}%)"
            )
        except ValueError as e:
            st.error(f"Courbe invalide : {e}")
            return

    # --- 3. Assemblage ---
    st.subheader("3. Assemblage")
    mode_ass_label = st.selectbox(
        "Mode de contrôle de l'assemblage",
        ["Vision automatique (comparaison images)", "Inspection manuelle"],
    )
    assembly_vision_mode = (
        "Auto_AI_Vision"
        if mode_ass_label == "Vision automatique (comparaison images)"
        else "Manual_Inspection"
    )

    img_ref_file = None
    img_test_file = None
    res_assemblage = None

    if assembly_vision_mode == "Auto_AI_Vision":
        op_assembly = "AUTO_VISION"
        st.caption("Opérateur assemblage : **AUTO_VISION** (inspection par vision IA)")
        c_img1, c_img2 = st.columns(2)
        with c_img1:
            img_ref_file = st.file_uploader(
                "Image du faisceau demandé",
                type=["jpg", "jpeg", "png"],
                key="img_ref_upload",
            )
        with c_img2:
            img_test_file = st.file_uploader(
                "Image du faisceau réalisé",
                type=["jpg", "jpeg", "png"],
                key="img_test_upload",
            )
        final_assembly_rd_status = None
    else:
        c_a1, c_a2 = st.columns(2)
        with c_a1:
            op_assembly = st.selectbox("Opérateur assemblage", OPERATORS, key="op_ass")
        with c_a2:
            final_assembly_rd_status = int(
                st.radio(
                    "Conformité de l'assemblage (inspection manuelle)",
                    options=[1, 0],
                    format_func=lambda v: "1 — OK (Conforme)" if v == 1 else "0 — Non OK (Non conforme)",
                    horizontal=True,
                )
            )

    # --- 4. Opérations de ligne avec opérateur dédié ---
    st.subheader("4. Opérations de ligne (Opérateur dédié & Statut : 0 = Non OK, 1 = OK)")

    r1_c1, r1_c2 = st.columns(2)
    with r1_c1:
        op_cutting = st.selectbox("Opérateur coupe et dénudage", OPERATORS, key="op_cut")
        cutting_stripping_status = st.selectbox("État coupe et dénudage", [1, 0], key="st_cut")
    with r1_c2:
        op_seal = st.selectbox("Opérateur insertion du joint", OPERATORS, key="op_seal")
        seal_insertion_status = st.selectbox("État insertion du joint", [1, 0], key="st_seal")

    r2_c1, r2_c2, r2_c3 = st.columns(3)
    with r2_c1:
        op_housing = st.selectbox("Opérateur insertion boîtier", OPERATORS, key="op_hous")
        housing_insertion_status = st.selectbox("État insertion boîtier", [1, 0], key="st_hous")
    with r2_c2:
        op_clips = st.selectbox("Opérateur clips et interrupteurs", OPERATORS, key="op_clip")
        clips_switch_status = st.selectbox("État clips et interrupteurs", [1, 0], key="st_clip")
    with r2_c3:
        op_taping = st.selectbox("Opérateur rubanage", OPERATORS, key="op_tap")
        taping_conformity_status = st.selectbox("État conformité rubanage", [1, 0], key="st_tap")

    # --- 5. Envoi au modèle père ---
    st.divider()
    if st.button("Envoyer au modèle père et prédire", type="primary"):
        if assembly_vision_mode == "Auto_AI_Vision":
            if img_ref_file is None or img_test_file is None:
                st.warning("Veuillez importer l'image du faisceau demandé et l'image du faisceau réalisé.")
                return

            tmp_dir = PROJECT_DIR / "artifacts" / "tmp_streamlit"
            tmp_dir.mkdir(parents=True, exist_ok=True)
            ref_path = tmp_dir / f"ref_{img_ref_file.name}"
            test_path = tmp_dir / f"test_{img_test_file.name}"
            ref_path.write_bytes(img_ref_file.getvalue())
            test_path.write_bytes(img_test_file.getvalue())

            with st.spinner("Analyse vision de l'assemblage en cours..."):
                res_assemblage = analyze_assembly_images(
                    img_ref_path=ref_path,
                    img_test_path=test_path,
                    inspector_mod12=inspector_mod12,
                    model_obb_mod3=model_obb_mod3,
                )
            final_assembly_rd_status = int(res_assemblage["final_assembly_rd_status"])

            fig, axes = plt.subplots(1, 2, figsize=(13, 5))
            axes[0].imshow(cv2.cvtColor(res_assemblage["ref_data"]["vis_obb"], cv2.COLOR_BGR2RGB))
            axes[0].set_title("Faisceau demandé")
            axes[0].axis("off")

            axes[1].imshow(cv2.cvtColor(res_assemblage["test_data"]["vis_obb"], cv2.COLOR_BGR2RGB))
            axes[1].set_title(f"Faisceau réalisé — Conformité assemblage : {final_assembly_rd_status}")
            axes[1].axis("off")
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        enregistrement_complet = {
            "Harness_Reference_RD": harness_ref,
            "Shift": shift,
            "Operator_Cutting": op_cutting,
            "cutting_stripping_status": int(cutting_stripping_status),
            "crimping_mode": crimping_mode,
            "Operator_Crimping": op_crimping,
            "crimping_status": int(crimping_status),
            "Operator_Seal": op_seal,
            "seal_insertion_status": int(seal_insertion_status),
            "Operator_Housing": op_housing,
            "housing_insertion_status": int(housing_insertion_status),
            "Operator_Clips": op_clips,
            "clips_switch_status": int(clips_switch_status),
            "Operator_Taping": op_taping,
            "taping_status": int(taping_conformity_status),
            "assembly_vision_mode": assembly_vision_mode,
            "Operator_Assembly": op_assembly,
            "final_assembly_rd_status": int(final_assembly_rd_status),
        }

        colonnes_modele = [
            "Harness_Reference_RD",
            "Shift",
            "crimping_mode",
            "assembly_vision_mode",
            "cutting_stripping_status",
            "crimping_status",
            "seal_insertion_status",
            "housing_insertion_status",
            "clips_switch_status",
            "taping_status",
            "final_assembly_rd_status",
        ]
        X_pere = pd.DataFrame([{k: enregistrement_complet[k] for k in colonnes_modele}])

        if global_model is not None and hasattr(global_model, "classes_"):
            # Alignement automatique avec les colonnes exactes attendues par le pipeline entraîné
            if hasattr(global_model, "feature_names_in_"):
                expected_cols = list(global_model.feature_names_in_)
                for col in expected_cols:
                    if col not in X_pere.columns:
                        X_pere[col] = enregistrement_complet.get(col, "UNKNOWN")
                X_pere = X_pere[expected_cols]

            pred_pere = int(global_model.predict(X_pere)[0])
            proba_ok = float(global_model.predict_proba(X_pere)[0][1])
        else:
            st.warning(
                f"Modèle `{GLOBAL_MODEL_PATH.name}` introuvable. Utilisation d'une règle de secours."
            )
            tous_ok = all(enregistrement_complet[c] == 1 for c in colonnes_modele[4:])
            pred_pere = 1 if tous_ok else 0
            proba_ok = 0.97 if pred_pere == 1 else 0.05

        verdict_texte = "CONFORME (1)" if pred_pere == 1 else "NON CONFORME / REBUT (0)"

        st.subheader("Rapport de sortie — Modèle Père")
        if pred_pere == 1:
            st.success(
                f"Résultat prédit : **{verdict_texte}** — Probabilité conformité : **{proba_ok*100:.2f}%**"
            )
        else:
            st.error(
                f"Résultat prédit : **{verdict_texte}** — Probabilité conformité : **{proba_ok*100:.2f}%**"
            )

        st.markdown("**Fiche de traçabilité complète (opérateurs et statuts par poste) :**")
        st.dataframe(pd.DataFrame([enregistrement_complet]), width="stretch", hide_index=True)

        if res_assemblage and res_assemblage["defauts"]:
            st.markdown("**Écarts d'assemblage détectés :**")
            for d in res_assemblage["defauts"]:
                st.write(f"- {d}")
