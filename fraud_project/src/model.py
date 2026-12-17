"""
Définition des architectures ANN (MLP) avec TensorFlow 2.22 / Keras 3.

Choix techniques justifiés (lien avec le cours Deep Learning ANN) :
- Couches Dense : adaptées aux données tabulaires prétraitées pour modéliser des
  interactions non linéaires entre soldes, montants et types de transaction.
- Activation ReLU / LeakyReLU : évite la saturation du gradient (vanishing gradient)
  lors de la rétropropagation, contrairement à sigmoïde/tanh dans les couches cachées.
  LeakyReLU maintient une pente faible (0.1) pour x < 0 et prévient les neurones morts.
- Initialisation He (he_normal) : adapte la variance initiale des poids à la géométrie
  ReLU (Var(W) = 2 / n_in) pour stabiliser la propagation avant et arrière.
- BatchNormalization : recentre et normalise les pré-activations par mini-lot,
  lisse la surface de perte et accélère la convergence d'Adam.
- Dropout + régularisation L1/L2 : limite la co-adaptation des neurones et pénalise
  les poids excessifs pour réduire le surapprentissage.
- Sortie Dense(1, activation='sigmoid') + binary_crossentropy : estime la probabilité
  a posteriori P(y=1|x) et assure un gradient bien conditionné avec l'entropie croisée.
"""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers


def set_global_seeds(seed: int = 42) -> None:
    """Fixe toutes les graines aléatoires pour garantir la reproductibilité."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    keras.utils.set_random_seed(seed)


def build_ann_model(
    input_dim: int,
    hidden_units: Sequence[int] = (64, 32),
    activation: str = "relu",
    dropout_rate: float = 0.2,
    l1_reg: float = 0.0,
    l2_reg: float = 1e-4,
    use_batchnorm: bool = True,
    learning_rate: float = 1e-3,
    name: str = "ann_fraud_detector",
) -> keras.Model:
    """
    Construit et compile un perceptron multicouche (MLP) pour la classification binaire.
    """
    reg = (
        regularizers.l1_l2(l1=l1_reg, l2=l2_reg)
        if (l1_reg > 0.0 or l2_reg > 0.0)
        else None
    )

    inputs = keras.Input(shape=(input_dim,), name="transaction_features")
    x = inputs

    for idx, units in enumerate(hidden_units, start=1):
        x = layers.Dense(
            units,
            kernel_initializer="he_normal",
            kernel_regularizer=reg,
            use_bias=not use_batchnorm,
            name=f"dense_{idx}",
        )(x)

        if use_batchnorm:
            x = layers.BatchNormalization(name=f"batchnorm_{idx}")(x)

        if activation == "leaky_relu":
            x = layers.LeakyReLU(negative_slope=0.1, name=f"leaky_relu_{idx}")(x)
        else:
            x = layers.Activation("relu", name=f"relu_{idx}")(x)

        if dropout_rate > 0.0:
            x = layers.Dropout(dropout_rate, name=f"dropout_{idx}")(x)

    outputs = layers.Dense(1, activation="sigmoid", name="fraud_probability")(x)
    model = keras.Model(inputs=inputs, outputs=outputs, name=name)

    optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(
        optimizer=optimizer,
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            keras.metrics.AUC(name="auc"),
            keras.metrics.AUC(curve="PR", name="pr_auc"),
        ],
    )
    return model


def create_callbacks(
    checkpoint_path: Optional[str | Path] = None,
    patience_es: int = 12,
    patience_lr: int = 4,
) -> List[keras.callbacks.Callback]:
    """
    Crée les callbacks d'entraînement :
    - EarlyStopping : arrête lorsque l'AUC de validation stagne et restaure les meilleurs poids.
    - ReduceLROnPlateau : réduit le taux d'apprentissage d'Adam pour affiner la descente.
    - ModelCheckpoint (optionnel) : sauvegarde le meilleur modèle .keras sur disque.
    """
    callbacks: List[keras.callbacks.Callback] = [
        keras.callbacks.EarlyStopping(
            monitor="val_auc",
            mode="max",
            patience=patience_es,
            restore_best_weights=True,
            verbose=0,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            mode="min",
            factor=0.5,
            patience=patience_lr,
            min_lr=1e-6,
            verbose=0,
        ),
    ]

    if checkpoint_path is not None:
        ckpt = Path(checkpoint_path)
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        callbacks.append(
            keras.callbacks.ModelCheckpoint(
                filepath=str(ckpt),
                monitor="val_auc",
                mode="max",
                save_best_only=True,
                verbose=0,
            )
        )

    return callbacks
