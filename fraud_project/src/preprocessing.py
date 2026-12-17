"""
Module de chargement, nettoyage, feature engineering et prétraitement sans fuite de données.

Principes clés (lien avec le cours) :
1. Suppression de `index` (identifiant de ligne d'origine -> risque de fuite) et des doublons.
2. Exclusion justifiée de `step` des variables prédictives : dans Fraud_light.csv,
   100 % des transactions légitimes ont `step <= 7` contre `1..743` pour les fraudes
   (artéfact d'échantillonnage de PaySim). L'inclure induirait une fuite temporelle majeure.
3. Feature engineering purement ligne à ligne (déterministe, aucune statistique globale) :
   - erreurs de solde (cohérence comptable avant/après transaction),
   - indicateurs de solde nul,
   - transformation log1p sur les montants (réduction d'asymétrie),
   - encodage one-hot fixe de `type`.
4. Séparation stratifiée 70 % train / 15 % validation / 15 % test avant tout ajustement
   du scaler (StandardScaler ajusté uniquement sur le train).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE: int = 42

# Modalités officielles de la variable catégorielle `type` dans PaySim
TRANSACTION_TYPES: List[str] = [
    "CASH_IN",
    "CASH_OUT",
    "DEBIT",
    "PAYMENT",
    "TRANSFER",
]

# Colonnes brutes minimales attendues pour l'inférence (scoring)
RAW_REQUIRED_COLUMNS: List[str] = [
    "type",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
]

TARGET_COLUMN: str = "isFraud"

ENGINEERED_CONTINUOUS_COLS: List[str] = [
    "log_amount",
    "log_oldbalanceOrg",
    "log_newbalanceOrig",
    "log_oldbalanceDest",
    "log_newbalanceDest",
    "errorBalanceOrig",
    "errorBalanceDest",
]

BINARY_FLAG_COLS: List[str] = [
    "is_zero_oldbalanceOrg",
    "is_zero_newbalanceOrig",
    "is_zero_oldbalanceDest",
    "is_zero_newbalanceDest",
]


def load_and_clean_data(csv_path: str | Path) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """
    Charge le CSV brut, vérifie l'intégrité, supprime `index` et les doublons.

    Retourne :
        df_clean : DataFrame nettoyé (contient encore `step` pour l'EDA, mais pas `index`).
        stats    : Dictionnaire récapitulatif du nettoyage.
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Fichier de données introuvable : {path}")

    df = pd.read_csv(path)
    required = set(RAW_REQUIRED_COLUMNS + [TARGET_COLUMN])
    missing_cols = sorted(required - set(df.columns))
    if missing_cols:
        raise ValueError(f"Colonnes obligatoires manquantes : {missing_cols}")

    initial_rows = len(df)
    missing_values = int(df.isna().sum().sum())

    # Suppression de `index` (identifiant technique d'origine sans valeur métier)
    if "index" in df.columns:
        df = df.drop(columns=["index"])

    duplicates_count = int(df.duplicated().sum())
    df_clean = df.drop_duplicates(keep="first").reset_index(drop=True)

    stats = {
        "initial_rows": initial_rows,
        "missing_values": missing_values,
        "duplicates_removed": duplicates_count,
        "clean_rows": len(df_clean),
        "non_fraud_count": int((df_clean[TARGET_COLUMN] == 0).sum()),
        "fraud_count": int((df_clean[TARGET_COLUMN] == 1).sum()),
    }
    return df_clean, stats


def validate_inference_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Valide et normalise un DataFrame brut destiné à la prédiction (formulaire ou lot CSV).
    """
    missing_cols = [col for col in RAW_REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Colonnes manquantes pour la prédiction : {', '.join(missing_cols)}"
        )

    out = df.copy()
    numeric_cols = [
        "amount",
        "oldbalanceOrg",
        "newbalanceOrig",
        "oldbalanceDest",
        "newbalanceDest",
    ]
    for col in numeric_cols:
        out[col] = pd.to_numeric(out[col], errors="coerce")
        if out[col].isna().any():
            raise ValueError(
                f"La colonne '{col}' contient des valeurs non numériques ou manquantes."
            )

    out["type"] = out["type"].astype(str).str.strip().str.upper()
    return out


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Construit les variables métier et mathématiques ligne par ligne (sans fuite de données).

    Variables créées :
    - log1p sur montant et soldes pour compresser les échelles sur plusieurs ordres de grandeur ;
    - errorBalanceOrig = oldbalanceOrg - amount - newbalanceOrig (anomalie côté émetteur) ;
    - errorBalanceDest = oldbalanceDest + amount - newbalanceDest (anomalie côté destinataire) ;
    - indicateurs binaires de solde nul (fréquents lors de vidages de compte frauduleux).
    """
    feat = pd.DataFrame(index=df.index)

    feat["log_amount"] = np.log1p(np.clip(df["amount"].to_numpy(dtype=np.float64), 0.0, None))
    feat["log_oldbalanceOrg"] = np.log1p(
        np.clip(df["oldbalanceOrg"].to_numpy(dtype=np.float64), 0.0, None)
    )
    feat["log_newbalanceOrig"] = np.log1p(
        np.clip(df["newbalanceOrig"].to_numpy(dtype=np.float64), 0.0, None)
    )
    feat["log_oldbalanceDest"] = np.log1p(
        np.clip(df["oldbalanceDest"].to_numpy(dtype=np.float64), 0.0, None)
    )
    feat["log_newbalanceDest"] = np.log1p(
        np.clip(df["newbalanceDest"].to_numpy(dtype=np.float64), 0.0, None)
    )

    feat["errorBalanceOrig"] = (
        df["oldbalanceOrg"] - df["amount"] - df["newbalanceOrig"]
    ).astype(np.float64)
    feat["errorBalanceDest"] = (
        df["oldbalanceDest"] + df["amount"] - df["newbalanceDest"]
    ).astype(np.float64)

    feat["is_zero_oldbalanceOrg"] = (df["oldbalanceOrg"] == 0).astype(np.float32)
    feat["is_zero_newbalanceOrig"] = (df["newbalanceOrig"] == 0).astype(np.float32)
    feat["is_zero_oldbalanceDest"] = (df["oldbalanceDest"] == 0).astype(np.float32)
    feat["is_zero_newbalanceDest"] = (df["newbalanceDest"] == 0).astype(np.float32)

    # `type` est conservé pour l'encodage One-Hot dans le ColumnTransformer
    feat["type"] = df["type"].astype(str).to_numpy()
    return feat


class FraudPreprocessor(BaseEstimator, TransformerMixin):
    """
    Préprocesseur complet scikit-learn encapsulant feature engineering,
    StandardScaler (sur variables continues) et OneHotEncoder (sur `type`).
    """

    def __init__(self) -> None:
        self.column_transformer = ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), ENGINEERED_CONTINUOUS_COLS),
                ("bin", "passthrough", BINARY_FLAG_COLS),
                (
                    "cat",
                    OneHotEncoder(
                        categories=[TRANSACTION_TYPES],
                        handle_unknown="ignore",
                        sparse_output=False,
                    ),
                    ["type"],
                ),
            ],
            remainder="drop",
        )
        self.feature_names_: List[str] = []

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray | None = None) -> "FraudPreprocessor":
        """Ajuste le StandardScaler et le OneHotEncoder uniquement sur le jeu d'entraînement."""
        X_eng = engineer_features(validate_inference_dataframe(X))
        self.column_transformer.fit(X_eng)
        ohe_names = [f"type_{t}" for t in TRANSACTION_TYPES]
        self.feature_names_ = ENGINEERED_CONTINUOUS_COLS + BINARY_FLAG_COLS + ohe_names
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """Transforme un DataFrame brut en matrice float32 prête pour l'ANN et les baselines."""
        X_eng = engineer_features(validate_inference_dataframe(X))
        transformed = self.column_transformer.transform(X_eng)
        return np.asarray(transformed, dtype=np.float32)

    def get_feature_names(self) -> List[str]:
        """Retourne la liste ordonnée des noms de variables après transformation."""
        if not self.feature_names_:
            ohe_names = [f"type_{t}" for t in TRANSACTION_TYPES]
            return ENGINEERED_CONTINUOUS_COLS + BINARY_FLAG_COLS + ohe_names
        return list(self.feature_names_)


def split_stratified_data(
    df: pd.DataFrame,
    val_size: float = 0.15,
    test_size: float = 0.15,
    random_state: int = RANDOM_STATE,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """
    Sépare les données de façon stratifiée en train (70 %), validation (15 %) et test (15 %).
    Les colonnes `step` et `isFraud` ne sont pas transmises aux features X.
    """
    feature_cols = RAW_REQUIRED_COLUMNS
    X = df[feature_cols].copy()
    y = df[TARGET_COLUMN].to_numpy(dtype=np.int32)

    # 1. Isolation du jeu de test final (15 %)
    X_temp, X_test, y_temp, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    # 2. Séparation train / validation sur les 85 % restants
    relative_val_size = val_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp,
        y_temp,
        test_size=relative_val_size,
        stratify=y_temp,
        random_state=random_state,
    )

    return (
        X_train.reset_index(drop=True),
        X_val.reset_index(drop=True),
        X_test.reset_index(drop=True),
        y_train,
        y_val,
        y_test,
    )


def save_preprocessor(preprocessor: FraudPreprocessor, path: str | Path) -> None:
    """Sauvegarde le préprocesseur ajusté avec joblib."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, out_path)


def load_preprocessor(path: str | Path) -> FraudPreprocessor:
    """Charge un préprocesseur sauvegardé."""
    in_path = Path(path)
    if not in_path.exists():
        raise FileNotFoundError(f"Préprocesseur introuvable : {in_path}")
    return joblib.load(in_path)
