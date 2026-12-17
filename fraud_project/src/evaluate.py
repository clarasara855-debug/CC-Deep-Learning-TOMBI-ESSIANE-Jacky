"""
Module d'évaluation, d'optimisation du seuil de décision et d'interprétabilité.

Principes clés :
- Le seuil de décision est optimisé exclusivement sur le jeu de validation
  (jamais sur le jeu de test) afin d'éviter le surapprentissage du seuil.
- Les métriques incluent Accuracy, Précision, Rappel, F1, ROC-AUC, PR-AUC et matrice de confusion.
- L'interprétabilité repose sur la Permutation Importance mesurée sur le jeu de test
  (baisse de ROC-AUC et de F1 lors de la permutation aléatoire de chaque variable).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence, Tuple

import joblib
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from tensorflow import keras

from src.preprocessing import (
    RANDOM_STATE,
    load_and_clean_data,
    load_preprocessor,
    split_stratified_data,
)


def find_optimal_threshold(
    y_val: np.ndarray,
    y_val_prob: np.ndarray,
    min_thr: float = 0.05,
    max_thr: float = 0.95,
    num_steps: int = 181,
) -> Tuple[float, float]:
    """
    Recherche sur le jeu de validation le seuil maximisant le F1-score.
    Ne jamais utiliser le jeu de test pour choisir ce seuil.
    """
    thresholds = np.linspace(min_thr, max_thr, num_steps)
    best_thr = 0.5
    best_f1 = -1.0

    for thr in thresholds:
        preds = (y_val_prob >= thr).astype(int)
        score = f1_score(y_val, preds, zero_division=0)
        if score > best_f1:
            best_f1 = float(score)
            best_thr = float(thr)

    return round(best_thr, 4), round(best_f1, 6)


def _downsample_curve(x: np.ndarray, y: np.ndarray, max_points: int = 200) -> Tuple[List[float], List[float]]:
    """Sous-échantillonne une courbe ROC/PR pour garder un JSON léger."""
    if len(x) <= max_points:
        return [round(float(v), 6) for v in x], [round(float(v), 6) for v in y]
    indices = np.linspace(0, len(x) - 1, max_points, dtype=int)
    return (
        [round(float(x[i]), 6) for i in indices],
        [round(float(y[i]), 6) for i in indices],
    )


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """Calcule l'ensemble des métriques de classification binaire et les courbes ROC/PR."""
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    prec_curve, rec_curve, _ = precision_recall_curve(y_true, y_prob)

    fpr_list, tpr_list = _downsample_curve(fpr, tpr)
    rec_list, prec_list = _downsample_curve(rec_curve, prec_curve)

    return {
        "threshold": round(float(threshold), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 6),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 6),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 6),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 6),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 6),
        "confusion_matrix": cm.tolist(),
        "roc_curve": {"fpr": fpr_list, "tpr": tpr_list},
        "pr_curve": {"recall": rec_list, "precision": prec_list},
    }


def compute_permutation_importance(
    predict_prob_fn: Callable[[np.ndarray], np.ndarray],
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: Sequence[str],
    threshold: float = 0.5,
    n_repeats: int = 10,
    random_state: int = RANDOM_STATE,
) -> List[Dict[str, Any]]:
    """
    Calcule l'importance par permutation sur le jeu de test (mesurée en baisse de ROC-AUC et de F1).
    Indépendant de l'architecture interne du modèle (model-agnostic).
    """
    rng = np.random.default_rng(random_state)
    base_prob = predict_prob_fn(X_test)
    base_auc = float(roc_auc_score(y_test, base_prob))
    base_f1 = float(f1_score(y_test, (base_prob >= threshold).astype(int), zero_division=0))

    results: List[Dict[str, Any]] = []
    X_work = X_test.copy()

    for col_idx, feat_name in enumerate(feature_names):
        auc_drops = []
        f1_drops = []
        original_col = X_work[:, col_idx].copy()

        for _ in range(n_repeats):
            perm_idx = rng.permutation(len(X_work))
            X_work[:, col_idx] = original_col[perm_idx]
            perm_prob = predict_prob_fn(X_work)
            perm_auc = float(roc_auc_score(y_test, perm_prob))
            perm_f1 = float(
                f1_score(y_test, (perm_prob >= threshold).astype(int), zero_division=0)
            )
            auc_drops.append(base_auc - perm_auc)
            f1_drops.append(base_f1 - perm_f1)

        X_work[:, col_idx] = original_col
        results.append(
            {
                "feature": feat_name,
                "auc_drop_mean": round(float(np.mean(auc_drops)), 6),
                "auc_drop_std": round(float(np.std(auc_drops)), 6),
                "f1_drop_mean": round(float(np.mean(f1_drops)), 6),
                "f1_drop_std": round(float(np.std(f1_drops)), 6),
            }
        )

    results.sort(key=lambda item: item["f1_drop_mean"], reverse=True)
    return results


def predict_ann_probs(model: keras.Model, X: np.ndarray) -> np.ndarray:
    """Prédit les probabilités 1D de fraude pour un modèle Keras."""
    return model.predict(X, batch_size=256, verbose=0).ravel()


def predict_ensemble_probs(models: Sequence[keras.Model], X: np.ndarray) -> np.ndarray:
    """Calcule la moyenne des probabilités prédites par un ensemble de modèles Keras."""
    probs = [predict_ann_probs(m, X) for m in models]
    return np.mean(probs, axis=0)


def evaluate_from_artifacts(
    data_path: str | Path = "data/Fraud_light.csv",
    models_dir: str | Path = "models",
) -> Dict[str, Any]:
    """
    Recharge les artefacts sauvegardés et ré-évalue tous les modèles sur le jeu de test.
    Utile pour vérifier la reproductibilité indépendamment de train.py.
    """
    models_path = Path(models_dir)
    df_clean, cleaning_stats = load_and_clean_data(data_path)
    X_train, X_val, X_test, y_train, y_val, y_test = split_stratified_data(df_clean)

    preprocessor = load_preprocessor(models_path / "preprocessor.joblib")
    X_val_proc = preprocessor.transform(X_val)
    X_test_proc = preprocessor.transform(X_test)

    logreg = joblib.load(models_path / "baseline_logreg.joblib")
    rf = joblib.load(models_path / "baseline_rf.joblib")
    ann_simple = keras.models.load_model(models_path / "ann_simple.keras")
    ann_opt = keras.models.load_model(models_path / "ann_optimized.keras")

    ensemble_models = []
    for idx in range(3):
        ens_file = models_path / f"ann_ensemble_{idx}.keras"
        if ens_file.exists():
            ensemble_models.append(keras.models.load_model(ens_file))

    model_probs = {
        "Logistic Regression (Baseline)": (
            logreg.predict_proba(X_val_proc)[:, 1],
            logreg.predict_proba(X_test_proc)[:, 1],
        ),
        "Random Forest (Baseline)": (
            rf.predict_proba(X_val_proc)[:, 1],
            rf.predict_proba(X_test_proc)[:, 1],
        ),
        "ANN Simple": (
            predict_ann_probs(ann_simple, X_val_proc),
            predict_ann_probs(ann_simple, X_test_proc),
        ),
        "ANN Optimisé (Optuna)": (
            predict_ann_probs(ann_opt, X_val_proc),
            predict_ann_probs(ann_opt, X_test_proc),
        ),
    }
    if ensemble_models:
        model_probs["ANN Ensemble (3 modèles)"] = (
            predict_ensemble_probs(ensemble_models, X_val_proc),
            predict_ensemble_probs(ensemble_models, X_test_proc),
        )

    evaluation: Dict[str, Any] = {
        "cleaning_stats": cleaning_stats,
        "split_sizes": {
            "train": int(len(X_train)),
            "val": int(len(X_val)),
            "test": int(len(X_test)),
        },
        "models": {},
    }

    for name, (val_p, test_p) in model_probs.items():
        opt_thr, val_f1 = find_optimal_threshold(y_val, val_p)
        evaluation["models"][name] = {
            "default_0_5": compute_classification_metrics(y_test, test_p, threshold=0.5),
            "optimized_threshold": compute_classification_metrics(
                y_test, test_p, threshold=opt_thr
            ),
            "val_best_f1": val_f1,
        }

    return evaluation


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    report = evaluate_from_artifacts(
        data_path=project_root / "data" / "Fraud_light.csv",
        models_dir=project_root / "models",
    )
    print("\n=== RÉSUMÉ ÉVALUATION SUR JEU DE TEST (SEUIL OPTIMISÉ SUR VALIDATION) ===")
    for model_name, metrics in report["models"].items():
        m = metrics["optimized_threshold"]
        print(
            f"{model_name:32s} | Seuil={m['threshold']:.3f} | Acc={m['accuracy']:.4f} | "
            f"Prec={m['precision']:.4f} | Rec={m['recall']:.4f} | F1={m['f1']:.4f} | "
            f"ROC-AUC={m['roc_auc']:.5f} | PR-AUC={m['pr_auc']:.5f}"
        )
