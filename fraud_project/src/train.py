"""
Script principal d'entraînement, d'optimisation Optuna, de validation croisée et de sauvegarde.

Pipeline exécuté :
1. Chargement et nettoyage (suppression de `index` et des 16 doublons).
2. Séparation stratifiée 70 % train / 15 % validation / 15 % test (random_state=42).
3. Ajustement de FraudPreprocessor uniquement sur le train (aucune fuite de données).
4. Calcul de class_weight='balanced' (justifié pour la robustesse et le léger écart post-déduplication).
5. Entraînement des modèles de référence (Régression Logistique, Random Forest).
6. Entraînement de l'ANN Simple (MLP baseline TensorFlow/Keras).
7. Recherche d'hyperparamètres avec Optuna (couches, neurones, activation, dropout, L1/L2, lr, batch_size).
8. Entraînement de l'ANN Optimisé + Validation croisée stratifiée 5-fold (sur train+val).
9. Entraînement d'un Ensemble de 3 ANN (graines distinctes, moyenne des probabilités).
10. Évaluation finale sur le jeu de test + Permutation Importance + export JSON/Keras/Joblib.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import optuna
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_class_weight
from tensorflow import keras

# Assure l'import de `src.*` même si exécuté via `python src/train.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluate import (
    compute_classification_metrics,
    compute_permutation_importance,
    find_optimal_threshold,
    predict_ann_probs,
    predict_ensemble_probs,
)
from src.model import build_ann_model, create_callbacks, set_global_seeds
from src.preprocessing import (
    RANDOM_STATE,
    FraudPreprocessor,
    load_and_clean_data,
    save_preprocessor,
    split_stratified_data,
)

optuna.logging.set_verbosity(optuna.logging.WARNING)


def _history_to_dict(history: keras.callbacks.History) -> Dict[str, List[float]]:
    """Convertit l'historique Keras en dictionnaire JSON-sérialisable."""
    return {
        key: [round(float(val), 6) for val in values]
        for key, values in history.history.items()
    }


def run_optuna_search(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    class_weight: Dict[int, float],
    n_trials: int = 12,
) -> Dict[str, Any]:
    """Optimise les hyperparamètres de l'ANN via Optuna (maximisation de val_auc)."""
    input_dim = X_train.shape[1]

    def objective(trial: optuna.Trial) -> float:
        set_global_seeds(RANDOM_STATE + trial.number)
        n_layers = trial.suggest_int("n_layers", 2, 4)
        first_units = trial.suggest_categorical("first_units", [64, 96, 128])
        activation = trial.suggest_categorical("activation", ["relu", "leaky_relu"])
        dropout_rate = trial.suggest_float("dropout_rate", 0.1, 0.35, step=0.05)
        l1_reg = trial.suggest_categorical("l1_reg", [0.0, 1e-5, 1e-4])
        l2_reg = trial.suggest_categorical("l2_reg", [1e-5, 1e-4, 1e-3])
        learning_rate = trial.suggest_float("learning_rate", 3e-4, 3e-3, log=True)
        batch_size = trial.suggest_categorical("batch_size", [32, 64, 128])

        hidden_units = [max(16, first_units // (2**i)) for i in range(n_layers)]
        keras.backend.clear_session()
        model = build_ann_model(
            input_dim=input_dim,
            hidden_units=hidden_units,
            activation=activation,
            dropout_rate=dropout_rate,
            l1_reg=l1_reg,
            l2_reg=l2_reg,
            use_batchnorm=True,
            learning_rate=learning_rate,
            name=f"optuna_trial_{trial.number}",
        )
        callbacks = create_callbacks(checkpoint_path=None, patience_es=8, patience_lr=3)
        model.fit(
            X_train,
            y_train,
            validation_data=(X_val, y_val),
            epochs=40,
            batch_size=batch_size,
            class_weight=class_weight,
            callbacks=callbacks,
            verbose=0,
        )
        val_probs = predict_ann_probs(model, X_val)
        return float(roc_auc_score(y_val, val_probs))

    sampler = optuna.samplers.TPESampler(seed=RANDOM_STATE)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best_params = dict(study.best_params)
    best_units = [
        max(16, best_params["first_units"] // (2**i))
        for i in range(best_params["n_layers"])
    ]

    trials_summary = [
        {
            "number": t.number,
            "value_val_auc": round(float(t.value), 6) if t.value is not None else None,
            "params": t.params,
        }
        for t in study.trials
    ]

    return {
        "best_val_auc": round(float(study.best_value), 6),
        "best_params": best_params,
        "best_hidden_units": best_units,
        "trials": trials_summary,
    }


def run_stratified_cv(
    X_raw_df,
    y_all: np.ndarray,
    best_params: Dict[str, Any],
    best_units: List[int],
    n_splits: int = 5,
) -> Dict[str, Any]:
    """
    Validation croisée stratifiée 5-fold sur train+val pour vérifier la robustesse.
    Un FraudPreprocessor neuf est ajusté à l'intérieur de chaque pli (zéro fuite).
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    fold_results: List[Dict[str, float]] = []

    for fold_idx, (tr_idx, va_idx) in enumerate(skf.split(X_raw_df, y_all), start=1):
        set_global_seeds(RANDOM_STATE + fold_idx)
        keras.backend.clear_session()

        prep = FraudPreprocessor()
        X_tr = prep.fit_transform(X_raw_df.iloc[tr_idx])
        X_va = prep.transform(X_raw_df.iloc[va_idx])
        y_tr, y_va = y_all[tr_idx], y_all[va_idx]

        cw_arr = compute_class_weight("balanced", classes=np.array([0, 1]), y=y_tr)
        cw = {0: float(cw_arr[0]), 1: float(cw_arr[1])}

        model = build_ann_model(
            input_dim=X_tr.shape[1],
            hidden_units=best_units,
            activation=best_params["activation"],
            dropout_rate=best_params["dropout_rate"],
            l1_reg=best_params["l1_reg"],
            l2_reg=best_params["l2_reg"],
            use_batchnorm=True,
            learning_rate=best_params["learning_rate"],
            name=f"cv_fold_{fold_idx}",
        )
        callbacks = create_callbacks(checkpoint_path=None, patience_es=10, patience_lr=4)
        model.fit(
            X_tr,
            y_tr,
            validation_data=(X_va, y_va),
            epochs=50,
            batch_size=best_params["batch_size"],
            class_weight=cw,
            callbacks=callbacks,
            verbose=0,
        )
        va_prob = predict_ann_probs(model, X_va)
        va_pred = (va_prob >= 0.5).astype(int)

        fold_results.append(
            {
                "fold": fold_idx,
                "accuracy": round(float(accuracy_score(y_va, va_pred)), 6),
                "precision": round(float(precision_score(y_va, va_pred, zero_division=0)), 6),
                "recall": round(float(recall_score(y_va, va_pred, zero_division=0)), 6),
                "f1": round(float(f1_score(y_va, va_pred, zero_division=0)), 6),
                "roc_auc": round(float(roc_auc_score(y_va, va_prob)), 6),
                "pr_auc": round(float(average_precision_score(y_va, va_prob)), 6),
            }
        )

    summary = {}
    for metric in ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]:
        vals = [f[metric] for f in fold_results]
        summary[metric] = {
            "mean": round(float(np.mean(vals)), 6),
            "std": round(float(np.std(vals)), 6),
        }

    return {"n_splits": n_splits, "folds": fold_results, "summary": summary}


def main() -> None:
    t_start = time.time()
    set_global_seeds(RANDOM_STATE)

    data_path = PROJECT_ROOT / "data" / "Fraud_light.csv"
    models_dir = PROJECT_ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    print("1. Chargement et nettoyage des données...")
    df_clean, cleaning_stats = load_and_clean_data(data_path)
    print(f"   Stats nettoyage : {cleaning_stats}")

    print("2. Séparation stratifiée 70/15/15 (train / val / test)...")
    X_train_df, X_val_df, X_test_df, y_train, y_val, y_test = split_stratified_data(df_clean)

    print("3. Ajustement du préprocesseur uniquement sur le train...")
    preprocessor = FraudPreprocessor()
    X_train_proc = preprocessor.fit_transform(X_train_df)
    X_val_proc = preprocessor.transform(X_val_df)
    X_test_proc = preprocessor.transform(X_test_df)
    feature_names = preprocessor.get_feature_names()
    save_preprocessor(preprocessor, models_dir / "preprocessor.joblib")
    print(f"   Features ({len(feature_names)}) : {feature_names}")

    # Poids de classe calculés dynamiquement sur le train
    cw_arr = compute_class_weight("balanced", classes=np.array([0, 1]), y=y_train)
    class_weight = {0: float(cw_arr[0]), 1: float(cw_arr[1])}
    print(f"   class_weight calculé : {class_weight}")

    print("4. Entraînement des baselines (Régression Logistique & Random Forest)...")
    logreg = LogisticRegression(
        max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
    )
    logreg.fit(X_train_proc, y_train)
    joblib.dump(logreg, models_dir / "baseline_logreg.joblib")

    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=16,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    rf.fit(X_train_proc, y_train)
    joblib.dump(rf, models_dir / "baseline_rf.joblib")

    print("5. Entraînement de l'ANN Simple (MLP baseline)...")
    keras.backend.clear_session()
    ann_simple = build_ann_model(
        input_dim=X_train_proc.shape[1],
        hidden_units=(64, 32),
        activation="relu",
        dropout_rate=0.2,
        l1_reg=0.0,
        l2_reg=1e-4,
        use_batchnorm=True,
        learning_rate=1e-3,
        name="ann_simple",
    )
    simple_ckpt = models_dir / "ann_simple.keras"
    hist_simple = ann_simple.fit(
        X_train_proc,
        y_train,
        validation_data=(X_val_proc, y_val),
        epochs=60,
        batch_size=64,
        class_weight=class_weight,
        callbacks=create_callbacks(checkpoint_path=simple_ckpt, patience_es=10, patience_lr=4),
        verbose=0,
    )
    ann_simple = keras.models.load_model(simple_ckpt)

    print("6. Recherche d'hyperparamètres Optuna (12 essais)...")
    optuna_report = run_optuna_search(
        X_train_proc, y_train, X_val_proc, y_val, class_weight=class_weight, n_trials=12
    )
    best_p = optuna_report["best_params"]
    best_units = optuna_report["best_hidden_units"]
    print(
        f"   Meilleurs hyperparamètres : units={best_units}, "
        f"act={best_p['activation']}, dropout={best_p['dropout_rate']:.2f}, "
        f"l1={best_p['l1_reg']}, l2={best_p['l2_reg']}, lr={best_p['learning_rate']:.5f}, "
        f"batch={best_p['batch_size']} (val_auc={optuna_report['best_val_auc']:.5f})"
    )

    print("7. Entraînement de l'ANN Optimisé...")
    set_global_seeds(RANDOM_STATE)
    keras.backend.clear_session()
    ann_opt = build_ann_model(
        input_dim=X_train_proc.shape[1],
        hidden_units=best_units,
        activation=best_p["activation"],
        dropout_rate=best_p["dropout_rate"],
        l1_reg=best_p["l1_reg"],
        l2_reg=best_p["l2_reg"],
        use_batchnorm=True,
        learning_rate=best_p["learning_rate"],
        name="ann_optimized",
    )
    opt_ckpt = models_dir / "ann_optimized.keras"
    hist_opt = ann_opt.fit(
        X_train_proc,
        y_train,
        validation_data=(X_val_proc, y_val),
        epochs=80,
        batch_size=best_p["batch_size"],
        class_weight=class_weight,
        callbacks=create_callbacks(checkpoint_path=opt_ckpt, patience_es=12, patience_lr=4),
        verbose=0,
    )
    ann_opt = keras.models.load_model(opt_ckpt)

    print("8. Validation croisée stratifiée 5-fold (sur train + val)...")
    import pandas as pd

    X_tr_val_df = pd.concat([X_train_df, X_val_df], ignore_index=True)
    y_tr_val = np.concatenate([y_train, y_val])
    cv_report = run_stratified_cv(X_tr_val_df, y_tr_val, best_p, best_units, n_splits=5)
    print(
        f"   CV 5-fold ROC-AUC = {cv_report['summary']['roc_auc']['mean']:.5f} "
        f"+/- {cv_report['summary']['roc_auc']['std']:.5f} | "
        f"F1 = {cv_report['summary']['f1']['mean']:.5f} "
        f"+/- {cv_report['summary']['f1']['std']:.5f}"
    )

    print("9. Entraînement de l'ANN Ensemble (3 modèles)...")
    ensemble_models = []
    for idx, seed in enumerate([RANDOM_STATE, 101, 202]):
        set_global_seeds(seed)
        keras.backend.clear_session()
        m = build_ann_model(
            input_dim=X_train_proc.shape[1],
            hidden_units=best_units,
            activation=best_p["activation"],
            dropout_rate=best_p["dropout_rate"],
            l1_reg=best_p["l1_reg"],
            l2_reg=best_p["l2_reg"],
            use_batchnorm=True,
            learning_rate=best_p["learning_rate"],
            name=f"ann_ensemble_{idx}",
        )
        ens_ckpt = models_dir / f"ann_ensemble_{idx}.keras"
        m.fit(
            X_train_proc,
            y_train,
            validation_data=(X_val_proc, y_val),
            epochs=80,
            batch_size=best_p["batch_size"],
            class_weight=class_weight,
            callbacks=create_callbacks(checkpoint_path=ens_ckpt, patience_es=12, patience_lr=4),
            verbose=0,
        )
        ensemble_models.append(keras.models.load_model(ens_ckpt))

    print("10. Évaluation finale sur le jeu de test et calcul des importances...")
    models_eval_inputs = {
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
        "ANN Ensemble (3 modèles)": (
            predict_ensemble_probs(ensemble_models, X_val_proc),
            predict_ensemble_probs(ensemble_models, X_test_proc),
        ),
    }

    metrics_report: Dict[str, Any] = {
        "cleaning_stats": cleaning_stats,
        "split_sizes": {
            "train": int(len(X_train_df)),
            "val": int(len(X_val_df)),
            "test": int(len(X_test_df)),
        },
        "class_weight": class_weight,
        "feature_names": feature_names,
        "optuna": optuna_report,
        "cross_validation": cv_report,
        "ann_optimized_params_count": int(ann_opt.count_params()),
        "ann_simple_params_count": int(ann_simple.count_params()),
        "models": {},
    }

    test_predictions: Dict[str, Any] = {
        "y_test": y_test.tolist(),
        "probabilities": {},
    }

    for name, (val_p, test_p) in models_eval_inputs.items():
        opt_thr, val_f1 = find_optimal_threshold(y_val, val_p)
        metrics_report["models"][name] = {
            "default_0_5": compute_classification_metrics(y_test, test_p, threshold=0.5),
            "optimized_threshold": compute_classification_metrics(
                y_test, test_p, threshold=opt_thr
            ),
            "val_best_f1": val_f1,
        }
        test_predictions["probabilities"][name] = [round(float(p), 6) for p in test_p]

    opt_thr_ann = metrics_report["models"]["ANN Optimisé (Optuna)"]["optimized_threshold"]["threshold"]
    perm_importance = compute_permutation_importance(
        predict_prob_fn=lambda X: predict_ann_probs(ann_opt, X),
        X_test=X_test_proc,
        y_test=y_test,
        feature_names=feature_names,
        threshold=opt_thr_ann,
        n_repeats=10,
        random_state=RANDOM_STATE,
    )

    history_report = {
        "ann_simple": _history_to_dict(hist_simple),
        "ann_optimized": _history_to_dict(hist_opt),
    }

    with open(models_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_report, f, indent=2, ensure_ascii=False)

    with open(models_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(history_report, f, indent=2, ensure_ascii=False)

    with open(models_dir / "test_predictions.json", "w", encoding="utf-8") as f:
        json.dump(test_predictions, f)

    with open(models_dir / "feature_importance.json", "w", encoding="utf-8") as f:
        json.dump(perm_importance, f, indent=2, ensure_ascii=False)

    elapsed = time.time() - t_start
    print(f"\nPipeline terminé en {elapsed:.1f} s !")
    print("\n=== TABLEAU COMPARATIF FINAL (JEU DE TEST) ===")
    for model_name, m_dict in metrics_report["models"].items():
        m = m_dict["optimized_threshold"]
        print(
            f"{model_name:32s} | Seuil={m['threshold']:.3f} | Acc={m['accuracy']:.4f} | "
            f"Prec={m['precision']:.4f} | Rec={m['recall']:.4f} | F1={m['f1']:.4f} | "
            f"ROC-AUC={m['roc_auc']:.5f} | PR-AUC={m['pr_auc']:.5f}"
        )


if __name__ == "__main__":
    main()
