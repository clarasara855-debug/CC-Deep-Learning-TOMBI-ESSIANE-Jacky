"""
Application Streamlit — Détection de fraude bancaire par Deep Learning (ANN TensorFlow/Keras).
Master 2 IABD — Projet « Deep Learning ANN » sur Fraud_light.csv (PaySim).

L'application charge uniquement les artefacts entraînés et sauvegardés dans `models/`
(aucun réentraînement n'est effectué dans l'interface).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from tensorflow import keras

from src.preprocessing import (
    RAW_REQUIRED_COLUMNS,
    TRANSACTION_TYPES,
    engineer_features,
    load_and_clean_data,
    load_preprocessor,
    validate_inference_dataframe,
)

# ---------------------------------------------------------------------------
# Configuration de la page et chemins
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Détection de Fraude Bancaire — ANN (M2 IABD)",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "Fraud_light.csv"
MODELS_DIR = BASE_DIR / "models"


# ---------------------------------------------------------------------------
# Fonctions de chargement avec mise en cache (@st.cache_data / @st.cache_resource)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_datasets() -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, int]]:
    """Charge le CSV brut (pour stats brutes) et la version nettoyée (sans index ni doublons)."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Jeu de données introuvable : {DATA_PATH}")
    df_raw = pd.read_csv(DATA_PATH)
    df_clean, stats = load_and_clean_data(DATA_PATH)
    return df_raw, df_clean, stats


@st.cache_data(show_spinner=False)
def load_json_reports() -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], List[Dict[str, Any]]]:
    """Charge les rapports JSON générés par src/train.py."""
    required = [
        "metrics.json",
        "history.json",
        "test_predictions.json",
        "feature_importance.json",
    ]
    for fname in required:
        if not (MODELS_DIR / fname).exists():
            raise FileNotFoundError(
                f"Artefact manquant ({MODELS_DIR / fname}). "
                "Veuillez exécuter `python src/train.py` au préalable."
            )

    with open(MODELS_DIR / "metrics.json", encoding="utf-8") as f:
        metrics = json.load(f)
    with open(MODELS_DIR / "history.json", encoding="utf-8") as f:
        history = json.load(f)
    with open(MODELS_DIR / "test_predictions.json", encoding="utf-8") as f:
        test_preds = json.load(f)
    with open(MODELS_DIR / "feature_importance.json", encoding="utf-8") as f:
        feat_imp = json.load(f)
    return metrics, history, test_preds, feat_imp


@st.cache_resource(show_spinner=False)
def load_inference_artifacts() -> Dict[str, Any]:
    """Charge le préprocesseur et les modèles sauvegardés (une seule fois en mémoire)."""
    prep_path = MODELS_DIR / "preprocessor.joblib"
    ann_opt_path = MODELS_DIR / "ann_optimized.keras"
    if not prep_path.exists() or not ann_opt_path.exists():
        raise FileNotFoundError(
            "Modèles ou préprocesseur manquants dans `models/`. "
            "Exécutez d'abord `python src/train.py`."
        )

    preprocessor = load_preprocessor(prep_path)
    ann_opt = keras.models.load_model(ann_opt_path)

    ensemble = []
    for idx in range(3):
        ens_path = MODELS_DIR / f"ann_ensemble_{idx}.keras"
        if ens_path.exists():
            ensemble.append(keras.models.load_model(ens_path))

    return {
        "preprocessor": preprocessor,
        "ann_optimized": ann_opt,
        "ann_ensemble": ensemble,
    }


def predict_fraud_probabilities(
    df_input: pd.DataFrame,
    artifacts: Dict[str, Any],
    model_choice: str = "ANN Optimisé (Optuna)",
) -> np.ndarray:
    """Prétraitement identique au train puis prédiction par l'ANN ou l'ensemble d'ANN."""
    X_proc = artifacts["preprocessor"].transform(df_input)
    if model_choice == "ANN Ensemble (3 modèles)" and artifacts["ann_ensemble"]:
        probs = [m.predict(X_proc, batch_size=256, verbose=0).ravel() for m in artifacts["ann_ensemble"]]
        return np.mean(probs, axis=0)
    return artifacts["ann_optimized"].predict(X_proc, batch_size=256, verbose=0).ravel()


# ---------------------------------------------------------------------------
# Vérification globale des artefacts au démarrage
# ---------------------------------------------------------------------------
try:
    df_raw, df_clean, cleaning_stats = load_datasets()
    metrics_report, history_report, test_preds_report, feat_imp_report = load_json_reports()
    artifacts = load_inference_artifacts()
except Exception as exc:
    st.error(f"Erreur de chargement des ressources : {exc}")
    st.info("Vérifiez que `data/Fraud_light.csv` existe et lancez `python src/train.py`.")
    st.stop()


# ---------------------------------------------------------------------------
# Barre latérale de navigation
# ---------------------------------------------------------------------------
st.sidebar.title("🛡️ Détection de Fraude")
st.sidebar.caption("Master 2 IABD — Deep Learning ANN (TensorFlow 2.22 / Keras 3)")

PAGES = [
    "1. Accueil",
    "2. Exploration",
    "3. Modélisation",
    "4. Performances",
    "5. Prédiction",
    "6. Prédiction par lot",
    "7. Explicabilité",
]
selected_page = st.sidebar.radio("Navigation", PAGES)

opt_ann_metrics = metrics_report["models"]["ANN Optimisé (Optuna)"]["optimized_threshold"]
st.sidebar.markdown("---")
st.sidebar.metric("ROC-AUC (ANN Optimisé)", f"{opt_ann_metrics['roc_auc']:.5f}")
st.sidebar.metric("F1-Score (Test)", f"{opt_ann_metrics['f1']:.4f}")
st.sidebar.caption(f"Seuil optimal (val) : `{opt_ann_metrics['threshold']:.3f}`")


# ---------------------------------------------------------------------------
# PAGE 1 : ACCUEIL
# ---------------------------------------------------------------------------
if selected_page == "1. Accueil":
    st.title("Détection de Fraudes Financières par Réseau de Neurones (ANN)")
    st.markdown(
        """
        Cette application met en œuvre un pipeline complet de **Deep Learning (Perceptron Multicouche — ANN)**
        avec **TensorFlow / Keras**, complété par une comparaison rigoureuse face à des modèles de référence
        (Régression Logistique et Random Forest) sur le jeu de données **`Fraud_light.csv`** (extrait de *PaySim*).
        """
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Lignes brutes", f"{cleaning_stats['initial_rows']:,}".replace(",", " "))
    col2.metric("Doublons supprimés", f"{cleaning_stats['duplicates_removed']}")
    col3.metric("Lignes nettoyées", f"{cleaning_stats['clean_rows']:,}".replace(",", " "))
    col4.metric("Valeurs manquantes", f"{cleaning_stats['missing_values']}")

    st.subheader("Description du jeu de données et choix méthodologiques clés")
    st.markdown(
        """
        - **Cible (`isFraud`)** : classification binaire équilibrée artificiellement (**8 213** non-fraudes / **8 213** fraudes initialement ; **8 213** / **8 197** après suppression des **16 doublons** hors `index`, qui étaient tous des fraudes).
        - **Types de transaction (`type`)** : `CASH_OUT`, `TRANSFER`, `PAYMENT`, `CASH_IN`, `DEBIT`. Les fraudes apparaissent **exclusivement** dans `TRANSFER` et `CASH_OUT`.
        - **Suppression de `index`** : identifiant d'origine sans valeur métier (risque de fuite).
        - **Exclusion justifiée de `step` dans le modèle** : l'exploration révèle que **100 % des non-fraudes ont `step <= 7`** tandis que les fraudes couvrent `step = 1..743`. Utiliser `step` comme variable prédictive exploiterait un artéfact d'échantillonnage (fuite temporelle) au lieu d'apprendre les vrais signaux de fraude.
        - **Feature engineering sans fuite** : `errorBalanceOrig`, `errorBalanceDest`, indicateurs de solde nul, `log1p` sur les montants, encodage One-Hot de `type` et `StandardScaler` ajusté **exclusivement** sur le jeu d'entraînement (70 %).
        """
    )

    st.info(
        "Attention (analyse critique) : le jeu `Fraud_light.csv` étant sous-échantillonné à 50/50 "
        "(contre ~0,13 % de fraudes dans PaySim réel), les scores de précision ne doivent pas être "
        "transposés directement en production sans recalibrage du seuil ou ré-estimation des probabilités a priori."
    )


# ---------------------------------------------------------------------------
# PAGE 2 : EXPLORATION (EDA)
# ---------------------------------------------------------------------------
elif selected_page == "2. Exploration":
    st.title("Exploration Interactive des Données (EDA)")

    with st.expander("Filtres interactifs", expanded=True):
        f_col1, f_col2, f_col3 = st.columns(3)
        selected_types = f_col1.multiselect(
            "Types de transaction",
            options=TRANSACTION_TYPES,
            default=TRANSACTION_TYPES,
        )
        fraud_filter = f_col2.selectbox(
            "Classe `isFraud`",
            options=["Toutes", "Légitimes (0)", "Fraudes (1)"],
        )
        max_amt = float(df_clean["amount"].max())
        amt_range = f_col3.slider(
            "Plage de montant (`amount`)",
            min_value=0.0,
            max_value=max_amt,
            value=(0.0, max_amt),
        )

    df_filt = df_clean[
        df_clean["type"].isin(selected_types)
        & (df_clean["amount"] >= amt_range[0])
        & (df_clean["amount"] <= amt_range[1])
    ].copy()
    if fraud_filter == "Légitimes (0)":
        df_filt = df_filt[df_filt["isFraud"] == 0]
    elif fraud_filter == "Fraudes (1)":
        df_filt = df_filt[df_filt["isFraud"] == 1]

    st.caption(f"Sous-ensemble filtré : **{len(df_filt):,}** transactions.".replace(",", " "))

    tab_a, tab_b, tab_c, tab_d = st.tabs(
        ["Aperçu & Stats", "Fraude par Type & Montants", "Artéfact `step` & Soldes", "Corrélations"]
    )

    with tab_a:
        st.dataframe(df_filt.head(100), width="stretch")
        st.subheader("Statistiques descriptives")
        st.dataframe(df_filt.describe().T, width="stretch")

    with tab_b:
        c1, c2 = st.columns(2)
        ct_type = (
            df_filt.groupby(["type", "isFraud"])
            .size()
            .reset_index(name="count")
        )
        ct_type["Classe"] = ct_type["isFraud"].map({0: "Légitime (0)", 1: "Fraude (1)"})
        fig_type = px.bar(
            ct_type,
            x="type",
            y="count",
            color="Classe",
            barmode="group",
            title="Répartition des fraudes selon le type de transaction",
            color_discrete_map={"Légitime (0)": "#2E86AB", "Fraude (1)": "#D64550"},
        )
        c1.plotly_chart(fig_type, width="stretch")

        df_log = df_filt.copy()
        df_log["log1p_amount"] = np.log1p(df_log["amount"])
        df_log["Classe"] = df_log["isFraud"].map({0: "Légitime (0)", 1: "Fraude (1)"})
        fig_amt = px.histogram(
            df_log,
            x="log1p_amount",
            color="Classe",
            nbins=50,
            barmode="overlay",
            opacity=0.65,
            title="Distribution de log1p(amount) par classe",
            color_discrete_map={"Légitime (0)": "#2E86AB", "Fraude (1)": "#D64550"},
        )
        c2.plotly_chart(fig_amt, width="stretch")

    with tab_c:
        c1, c2 = st.columns(2)
        df_step = df_filt.copy()
        df_step["Classe"] = df_step["isFraud"].map({0: "Légitime (0)", 1: "Fraude (1)"})
        fig_step = px.histogram(
            df_step,
            x="step",
            color="Classe",
            nbins=60,
            barmode="overlay",
            opacity=0.7,
            title="Distribution de `step` — Mise en évidence de la fuite d'échantillonnage (non-fraudes <= 7)",
            color_discrete_map={"Légitime (0)": "#2E86AB", "Fraude (1)": "#D64550"},
        )
        c1.plotly_chart(fig_step, width="stretch")

        df_eng_vis = engineer_features(df_filt)
        df_eng_vis["Classe"] = df_filt["isFraud"].map({0: "Légitime (0)", 1: "Fraude (1)"})
        df_eng_vis["signed_log_errOrig"] = np.sign(df_eng_vis["errorBalanceOrig"]) * np.log1p(
            np.abs(df_eng_vis["errorBalanceOrig"])
        )
        fig_err = px.box(
            df_eng_vis,
            x="Classe",
            y="signed_log_errOrig",
            color="Classe",
            title="Erreur de solde émetteur (log signé) : pouvoir discriminant",
            color_discrete_map={"Légitime (0)": "#2E86AB", "Fraude (1)": "#D64550"},
        )
        c2.plotly_chart(fig_err, width="stretch")

    with tab_d:
        df_corr_src = engineer_features(df_clean).drop(columns=["type"])
        df_corr_src["isFraud"] = df_clean["isFraud"].to_numpy()
        corr_matrix = df_corr_src.corr(numeric_only=True)
        fig_corr = px.imshow(
            corr_matrix,
            text_auto=".2f",
            aspect="auto",
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            title="Matrice de corrélation (variables construites + cible isFraud)",
        )
        st.plotly_chart(fig_corr, width="stretch")


# ---------------------------------------------------------------------------
# PAGE 3 : MODÉLISATION
# ---------------------------------------------------------------------------
elif selected_page == "3. Modélisation":
    st.title("Architecture ANN, Hyperparamètres Optuna & Comparatif")

    optuna_info = metrics_report["optuna"]
    best_p = optuna_info["best_params"]
    best_units = optuna_info["best_hidden_units"]
    cv_summary = metrics_report["cross_validation"]["summary"]

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Architecture retenue", " -> ".join(str(u) for u in best_units) + " -> 1")
    col2.metric("Paramètres entraînables", f"{metrics_report['ann_optimized_params_count']:,}".replace(",", " "))
    col3.metric("ROC-AUC CV 5-fold", f"{cv_summary['roc_auc']['mean']:.5f} ± {cv_summary['roc_auc']['std']:.5f}")
    col4.metric("F1 CV 5-fold", f"{cv_summary['f1']['mean']:.4f} ± {cv_summary['f1']['std']:.4f}")

    st.subheader("Hyperparamètres optimisés par Optuna & Justification théorique")
    c_arch, c_opt = st.columns(2)
    with c_arch:
        st.markdown(
            """
            - **Couches `Dense` + Initialisation `He normal`** : préserve la variance des signaux à travers les couches ReLU/LeakyReLU lors de la rétropropagation.
            - **`BatchNormalization`** : stabilise la distribution des pré-activations par mini-lot et accélère la convergence.
            - **`Dropout` + Régularisation `L1/L2`** : évite la co-adaptation neuronale et limite le surapprentissage.
            - **Optimiseur `Adam` + `ReduceLROnPlateau` + `EarlyStopping`** : adaptation du pas d'apprentissage par moment, puis arrêt optimal sur `val_auc` avec restauration des meilleurs poids.
            - **`class_weight` équilibré** : calculé dynamiquement sur le train (`{0: %.4f, 1: %.4f}`) pour garantir la portabilité du pipeline.
            """
            % (
                metrics_report["class_weight"]["0"],
                metrics_report["class_weight"]["1"],
            )
        )
    with c_opt:
        st.json(
            {
                "hidden_units": best_units,
                "activation": best_p["activation"],
                "dropout_rate": best_p["dropout_rate"],
                "l1_reg": best_p["l1_reg"],
                "l2_reg": best_p["l2_reg"],
                "learning_rate": round(best_p["learning_rate"], 6),
                "batch_size": best_p["batch_size"],
                "best_val_auc_optuna": optuna_info["best_val_auc"],
            }
        )

    st.subheader("Courbes d'apprentissage (Train vs Validation)")
    model_hist_choice = st.radio(
        "Modèle à visualiser",
        options=["ann_optimized", "ann_simple"],
        format_func=lambda k: "ANN Optimisé (Optuna)" if k == "ann_optimized" else "ANN Simple (Baseline MLP)",
        horizontal=True,
    )
    hist = history_report[model_hist_choice]
    epochs = list(range(1, len(hist["loss"]) + 1))

    ch1, ch2 = st.columns(2)
    fig_loss = go.Figure()
    fig_loss.add_trace(go.Scatter(x=epochs, y=hist["loss"], mode="lines", name="Train Loss"))
    fig_loss.add_trace(go.Scatter(x=epochs, y=hist["val_loss"], mode="lines", name="Val Loss"))
    fig_loss.update_layout(title="Évolution de la perte (Binary Cross-Entropy)", xaxis_title="Époque", yaxis_title="Loss")
    ch1.plotly_chart(fig_loss, width="stretch")

    fig_auc = go.Figure()
    fig_auc.add_trace(go.Scatter(x=epochs, y=hist["auc"], mode="lines", name="Train ROC-AUC"))
    fig_auc.add_trace(go.Scatter(x=epochs, y=hist["val_auc"], mode="lines", name="Val ROC-AUC"))
    fig_auc.update_layout(title="Évolution du ROC-AUC", xaxis_title="Époque", yaxis_title="ROC-AUC")
    ch2.plotly_chart(fig_auc, width="stretch")

    st.subheader("Tableau comparatif final sur le jeu de test (seuil optimisé sur validation)")
    rows = []
    for m_name, m_data in metrics_report["models"].items():
        opt_m = m_data["optimized_threshold"]
        def_m = m_data["default_0_5"]
        rows.append(
            {
                "Modèle": m_name,
                "Seuil optimal (val)": opt_m["threshold"],
                "Accuracy (seuil opt)": opt_m["accuracy"],
                "Précision (seuil opt)": opt_m["precision"],
                "Rappel (seuil opt)": opt_m["recall"],
                "F1-Score (seuil opt)": opt_m["f1"],
                "F1-Score (seuil 0.50)": def_m["f1"],
                "ROC-AUC": opt_m["roc_auc"],
                "PR-AUC": opt_m["pr_auc"],
            }
        )
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# PAGE 4 : PERFORMANCES INTERACTIVES
# ---------------------------------------------------------------------------
elif selected_page == "4. Performances":
    st.title("Évaluation sur le Jeu de Test & Optimisation du Seuil")

    model_names = list(metrics_report["models"].keys())
    default_idx = model_names.index("ANN Optimisé (Optuna)") if "ANN Optimisé (Optuna)" in model_names else 0
    chosen_model = st.selectbox("Sélectionner un modèle", options=model_names, index=default_idx)

    opt_thr = metrics_report["models"][chosen_model]["optimized_threshold"]["threshold"]
    threshold = st.slider(
        "Seuil de décision (faites varier pour observer l'effet en direct sur le jeu de test)",
        min_value=0.05,
        max_value=0.95,
        value=float(opt_thr),
        step=0.01,
    )
    st.caption(
        f"Seuil optimal sélectionné sur la validation pour **{chosen_model}** : `{opt_thr:.3f}`. "
        "(Le jeu de test n'a jamais servi à choisir ce seuil.)"
    )

    y_test = np.array(test_preds_report["y_test"], dtype=int)
    y_prob = np.array(test_preds_report["probabilities"][chosen_model], dtype=float)
    y_pred = (y_prob >= threshold).astype(int)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    roc_auc = metrics_report["models"][chosen_model]["optimized_threshold"]["roc_auc"]
    pr_auc = metrics_report["models"][chosen_model]["optimized_threshold"]["pr_auc"]

    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Accuracy", f"{acc:.4f}")
    m2.metric("Précision", f"{prec:.4f}")
    m3.metric("Rappel", f"{rec:.4f}")
    m4.metric("F1-Score", f"{f1:.4f}")
    m5.metric("ROC-AUC", f"{roc_auc:.5f}")
    m6.metric("PR-AUC", f"{pr_auc:.5f}")

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    fpr_point = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    tpr_point = rec

    p1, p2, p3 = st.columns(3)

    fig_cm = px.imshow(
        cm,
        x=["Prédit Légitime (0)", "Prédit Fraude (1)"],
        y=["Réel Légitime (0)", "Réel Fraude (1)"],
        text_auto=True,
        color_continuous_scale="Blues",
        title=f"Matrice de confusion (seuil = {threshold:.2f})",
    )
    p1.plotly_chart(fig_cm, width="stretch")

    roc_data = metrics_report["models"][chosen_model]["optimized_threshold"]["roc_curve"]
    fig_roc = go.Figure()
    fig_roc.add_trace(
        go.Scatter(x=roc_data["fpr"], y=roc_data["tpr"], mode="lines", name=f"ROC (AUC={roc_auc:.4f})")
    )
    fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash"), name="Aléatoire"))
    fig_roc.add_trace(
        go.Scatter(
            x=[fpr_point],
            y=[tpr_point],
            mode="markers",
            marker=dict(size=12, color="red"),
            name=f"Seuil {threshold:.2f}",
        )
    )
    fig_roc.update_layout(title="Courbe ROC", xaxis_title="Taux de Faux Positifs (FPR)", yaxis_title="Taux de Vrais Positifs (TPR)")
    p2.plotly_chart(fig_roc, width="stretch")

    pr_data = metrics_report["models"][chosen_model]["optimized_threshold"]["pr_curve"]
    fig_pr = go.Figure()
    fig_pr.add_trace(
        go.Scatter(x=pr_data["recall"], y=pr_data["precision"], mode="lines", name=f"PR (AP={pr_auc:.4f})")
    )
    fig_pr.add_trace(
        go.Scatter(
            x=[rec],
            y=[prec],
            mode="markers",
            marker=dict(size=12, color="red"),
            name=f"Seuil {threshold:.2f}",
        )
    )
    fig_pr.update_layout(title="Courbe Precision-Recall", xaxis_title="Rappel", yaxis_title="Précision")
    p3.plotly_chart(fig_pr, width="stretch")


# ---------------------------------------------------------------------------
# PAGE 5 : PRÉDICTION UNITAIRE
# ---------------------------------------------------------------------------
elif selected_page == "5. Prédiction":
    st.title("Scoring Temps Réel d'une Transaction")

    model_choice = st.radio(
        "Modèle d'inférence",
        options=["ANN Optimisé (Optuna)", "ANN Ensemble (3 modèles)"],
        horizontal=True,
    )
    default_thr = metrics_report["models"][model_choice]["optimized_threshold"]["threshold"]

    with st.form("single_tx_form"):
        c1, c2, c3 = st.columns(3)
        tx_type = c1.selectbox("Type de transaction (`type`)", options=TRANSACTION_TYPES, index=4)
        amount = c2.number_input("Montant (`amount`)", min_value=0.0, value=181000.0, step=100.0)
        step = c3.number_input("Pas de temps (`step` en heures)", min_value=1, max_value=1000, value=25, step=1)

        c4, c5 = st.columns(2)
        old_org = c4.number_input("Solde initial émetteur (`oldbalanceOrg`)", min_value=0.0, value=181000.0, step=100.0)
        new_org = c4.number_input("Nouveau solde émetteur (`newbalanceOrig`)", min_value=0.0, value=0.0, step=100.0)

        old_dest = c5.number_input("Solde initial destinataire (`oldbalanceDest`)", min_value=0.0, value=0.0, step=100.0)
        new_dest = c5.number_input("Nouveau solde destinataire (`newbalanceDest`)", min_value=0.0, value=0.0, step=100.0)

        decision_thr = st.slider("Seuil de décision", 0.05, 0.95, float(default_thr), 0.01)
        submitted = st.form_submit_button("Analyser la transaction", type="primary")

    st.caption(
        "Note méthodologique : `step` est collecté à titre informatif/audit mais volontairement exclu "
        "des variables du modèle pour éviter l'artéfact d'échantillonnage de `Fraud_light.csv` (`step <= 7` pour les non-fraudes)."
    )

    if submitted:
        df_one = pd.DataFrame(
            [
                {
                    "step": step,
                    "type": tx_type,
                    "amount": amount,
                    "oldbalanceOrg": old_org,
                    "newbalanceOrig": new_org,
                    "oldbalanceDest": old_dest,
                    "newbalanceDest": new_dest,
                }
            ]
        )
        try:
            prob = float(predict_fraud_probabilities(df_one, artifacts, model_choice=model_choice)[0])
            eng = engineer_features(validate_inference_dataframe(df_one)).iloc[0]
            is_fraud_pred = prob >= decision_thr

            res_col1, res_col2 = st.columns([1, 1])
            with res_col1:
                if is_fraud_pred:
                    st.error(f"### 🚨 VERDICT : FRAUDE SUSPECTÉE\nProbabilité estimée : **{prob * 100:.2f} %** (seuil {decision_thr:.2f})")
                else:
                    st.success(f"### ✅ VERDICT : TRANSACTION LÉGITIME\nProbabilité de fraude : **{prob * 100:.2f} %** (seuil {decision_thr:.2f})")

                st.write("**Indicateurs métier calculés :**")
                st.write(
                    {
                        "errorBalanceOrig": round(float(eng["errorBalanceOrig"]), 2),
                        "errorBalanceDest": round(float(eng["errorBalanceDest"]), 2),
                        "is_zero_newbalanceOrig": int(eng["is_zero_newbalanceOrig"]),
                        "is_zero_oldbalanceDest": int(eng["is_zero_oldbalanceDest"]),
                    }
                )

            with res_col2:
                fig_gauge = go.Figure(
                    go.Indicator(
                        mode="gauge+number",
                        value=prob * 100.0,
                        number={"suffix": " %"},
                        title={"text": "Score de Risque de Fraude"},
                        gauge={
                            "axis": {"range": [0, 100]},
                            "bar": {"color": "#D64550" if is_fraud_pred else "#2E86AB"},
                            "steps": [
                                {"range": [0, decision_thr * 100], "color": "#E8F5E9"},
                                {"range": [decision_thr * 100, 100], "color": "#FFEBEE"},
                            ],
                            "threshold": {
                                "line": {"color": "black", "width": 3},
                                "thickness": 0.75,
                                "value": decision_thr * 100,
                            },
                        },
                    )
                )
                st.plotly_chart(fig_gauge, width="stretch")
        except Exception as exc:
            st.error(f"Erreur lors du scoring : {exc}")


# ---------------------------------------------------------------------------
# PAGE 6 : PRÉDICTION PAR LOT (CSV)
# ---------------------------------------------------------------------------
elif selected_page == "6. Prédiction par lot":
    st.title("Prédiction par Lot (Upload CSV)")
    st.markdown(
        f"Colonnes obligatoires dans le CSV : `{', '.join(RAW_REQUIRED_COLUMNS)}` "
        "(les colonnes supplémentaires comme `step` ou `index` sont tolérées)."
    )

    sample_csv = df_clean[RAW_REQUIRED_COLUMNS].head(20).to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Télécharger un CSV d'exemple (20 lignes)",
        data=sample_csv,
        file_name="exemple_transactions.csv",
        mime="text/csv",
    )

    batch_model = st.radio(
        "Modèle pour le scoring par lot",
        options=["ANN Optimisé (Optuna)", "ANN Ensemble (3 modèles)"],
        horizontal=True,
    )
    batch_thr = st.slider(
        "Seuil de décision par lot",
        0.05,
        0.95,
        float(metrics_report["models"][batch_model]["optimized_threshold"]["threshold"]),
        0.01,
    )

    uploaded_file = st.file_uploader("Importer un fichier CSV de transactions", type=["csv"])
    if uploaded_file is not None:
        try:
            df_batch = pd.read_csv(uploaded_file)
            if df_batch.empty:
                st.warning("Le fichier CSV importé est vide.")
            else:
                probs = predict_fraud_probabilities(df_batch, artifacts, model_choice=batch_model)
                df_out = df_batch.copy()
                df_out["fraud_probability"] = np.round(probs, 6)
                df_out["predicted_isFraud"] = (probs >= batch_thr).astype(int)
                df_out["verdict"] = np.where(df_out["predicted_isFraud"] == 1, "FRAUDE", "LEGITIME")

                n_total = len(df_out)
                n_fraud = int(df_out["predicted_isFraud"].sum())
                b1, b2, b3 = st.columns(3)
                b1.metric("Transactions scorées", f"{n_total:,}".replace(",", " "))
                b2.metric("Fraudes détectées", f"{n_fraud:,}".replace(",", " "))
                b3.metric("Taux détecté", f"{(n_fraud / n_total) * 100:.2f} %")

                st.dataframe(df_out.head(100), width="stretch")
                csv_result = df_out.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="Télécharger les résultats scorés (CSV)",
                    data=csv_result,
                    file_name="predictions_fraude.csv",
                    mime="text/csv",
                    type="primary",
                )
        except Exception as exc:
            st.error(f"Impossible de traiter le fichier CSV : {exc}")


# ---------------------------------------------------------------------------
# PAGE 7 : EXPLICABILITÉ & ANALYSE CRITIQUE
# ---------------------------------------------------------------------------
elif selected_page == "7. Explicabilité":
    st.title("Explicabilité (Permutation Importance) & Analyse Critique")

    df_imp = pd.DataFrame(feat_imp_report)
    metric_view = st.radio(
        "Critère d'importance (mesuré sur le jeu de test)",
        options=["f1_drop_mean", "auc_drop_mean"],
        format_func=lambda c: "Baisse moyenne de F1-Score" if c == "f1_drop_mean" else "Baisse moyenne de ROC-AUC",
        horizontal=True,
    )
    err_col = "f1_drop_std" if metric_view == "f1_drop_mean" else "auc_drop_std"

    df_imp_sorted = df_imp.sort_values(metric_view, ascending=True)
    fig_imp = px.bar(
        df_imp_sorted,
        x=metric_view,
        y="feature",
        error_x=err_col,
        orientation="h",
        title="Importance des variables par permutation (ANN Optimisé sur jeu de test)",
        labels={metric_view: "Perte de performance après permutation", "feature": "Variable"},
        color=metric_view,
        color_continuous_scale="Tealgrn",
    )
    st.plotly_chart(fig_imp, width="stretch")

    st.subheader("Analyse critique (Master 2 IABD)")
    st.markdown(
        """
        1. **Pouvoir discriminant des erreurs de solde** : `errorBalanceOrig`, `errorBalanceDest` et l'indicateur de vidage complet du compte émetteur (`is_zero_newbalanceOrig`) capturent la signature comptable caractéristique des fraudes dans PaySim (montant débité incohérent avec l'évolution des soldes ou compte vidé intégralement).
        2. **Prévention stricte des fuites de données** :
           - Suppression de `index` (identifiant de ligne PaySim fortement corrélé à `isFraud`).
           - Suppression des 16 doublons exacts hors `index` (tous frauduleux).
           - Exclusion de `step` des features : toutes les non-fraudes sont concentrées dans `step ∈ [1, 7]`, contre `[1, 743]` pour les fraudes.
           - `StandardScaler` ajusté uniquement sur les 70 % d'entraînement ; seuil de décision choisi uniquement sur les 15 % de validation.
        3. **Risque de surapprentissage maîtrisé** : vérifié par l'écart faible entre train/validation sur les courbes d'apprentissage, le recours à `BatchNormalization` + `Dropout` + `L1/L2` + `EarlyStopping`, et la stabilité confirmée en validation croisée 5-fold.
        4. **Limite majeure de déploiement réel** : `Fraud_light.csv` est artificiellement équilibré (50 % / 50 %), alors que la fraude bancaire réelle représente moins de 0,2 % des transactions. En production, le taux de faux positifs augmenterait mécaniquement (paradoxe de la précision / théorème de Bayes) et nécessiterait un réétalonnage probabiliste et une validation temporelle hors échantillon.
        """
    )
