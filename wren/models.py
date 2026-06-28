"""Model builders.

* :func:`build_unet_lstm` -- spatiotemporal U-Net-LSTM that forecasts the next
  NDMI image from a short sequence (from the weather-station notebook).
* :func:`build_transformer` -- attention model that maps a flattened NDMI image
  to soil moisture & temperature (from the MoistureLSTM notebook).
"""
from __future__ import annotations

from typing import Tuple

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.layers import (Concatenate, Conv2D, Dense, Input, Lambda,
                                      LSTM, MaxPooling2D, Reshape, TimeDistributed,
                                      UpSampling2D)
from tensorflow.keras.models import Model

from . import config as C
from .metrics import MaskedMeanAbsoluteError, MaskedPSNR, MaskedSSIM


# --- Spatiotemporal U-Net-LSTM ------------------------------------------------
def build_unet_lstm(input_shape: Tuple[int, int, int, int],
                    num_output_channels: int = 1) -> Model:
    """U-Net encoder/decoder with an LSTM bottleneck over the time axis.

    ``input_shape`` = ``(sequence_length, H, W, C_in)``.
    """
    inputs = Input(shape=input_shape)

    # Encoder (shared across time via TimeDistributed)
    conv1 = TimeDistributed(Conv2D(64, 3, activation="relu", padding="same"))(inputs)
    pool1 = TimeDistributed(MaxPooling2D((2, 2)))(conv1)
    conv2 = TimeDistributed(Conv2D(128, 3, activation="relu", padding="same"))(pool1)
    pool2 = TimeDistributed(MaxPooling2D((2, 2)))(conv2)

    # Temporal bottleneck
    _, seq, hp, wp, cp = pool2.shape
    lstm_in = Reshape((seq, hp * wp * cp))(pool2)
    lstm_out = LSTM(256, return_sequences=False)(lstm_in)

    th = input_shape[1] // 4
    tw = input_shape[2] // 4
    bottleneck = Reshape((th, tw, 128))(
        Dense(th * tw * 128, activation="relu")(lstm_out)
    )

    # Decoder, with skip connections from the *last* input frame
    conv2_skip = Lambda(lambda x: x[:, -1])(conv2)
    conv1_skip = Lambda(lambda x: x[:, -1])(conv1)

    up1 = UpSampling2D((2, 2))(bottleneck)
    conv3 = Conv2D(64, 3, activation="relu", padding="same")(Concatenate()([up1, conv2_skip]))
    up2 = UpSampling2D((2, 2))(conv3)
    conv4 = Conv2D(32, 3, activation="relu", padding="same")(Concatenate()([up2, conv1_skip]))
    outputs = Conv2D(num_output_channels, 1, activation="linear")(conv4)

    return Model(inputs, outputs, name="unet_lstm")


def compile_unet_lstm(model: Model) -> Model:
    model.compile(
        optimizer="adam",
        loss=tf.keras.losses.MeanSquaredError(
            reduction=tf.keras.losses.Reduction.SUM_OVER_BATCH_SIZE),
        metrics=[
            MaskedMeanAbsoluteError(),
            MaskedPSNR(max_val=C.NDMI_VALID_MAX, min_val=C.NDMI_VALID_MIN),
            MaskedSSIM(max_val=C.NDMI_VALID_MAX, min_val=C.NDMI_VALID_MIN),
        ],
    )
    return model


# --- Transformer for soil prediction -----------------------------------------
class TransformerBlock(layers.Layer):
    def __init__(self, embed_dim, num_heads, ff_dim, rate=0.1, **kwargs):
        super().__init__(**kwargs)
        self.att = layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim)
        self.ffn = keras.Sequential([
            layers.Dense(ff_dim, activation="relu"),
            layers.Dense(embed_dim),
        ])
        self.norm1 = layers.LayerNormalization(epsilon=1e-6)
        self.norm2 = layers.LayerNormalization(epsilon=1e-6)
        self.drop1 = layers.Dropout(rate)
        self.drop2 = layers.Dropout(rate)
        self.cfg = dict(embed_dim=embed_dim, num_heads=num_heads, ff_dim=ff_dim, rate=rate)

    def call(self, inputs, training=None):
        attn = self.drop1(self.att(inputs, inputs), training=training)
        out1 = self.norm1(inputs + attn)
        ffn = self.drop2(self.ffn(out1), training=training)
        return self.norm2(out1 + ffn)

    def get_config(self):
        return {**super().get_config(), **self.cfg}


def build_transformer(sequence_length: int, num_targets: int = 2,
                      embed_dim: int = 64, num_heads: int = 4, ff_dim: int = 128,
                      num_blocks: int = 2) -> Model:
    """Map a flattened NDMI pixel sequence to ``num_targets`` soil values."""
    inputs = keras.Input(shape=(sequence_length, 1))
    x = layers.Dense(embed_dim, activation="relu")(inputs)

    positions = tf.range(start=0, limit=sequence_length, delta=1)
    pos_emb = layers.Embedding(input_dim=sequence_length, output_dim=embed_dim)(positions)
    x = x + pos_emb

    block = TransformerBlock(embed_dim, num_heads, ff_dim)
    for _ in range(num_blocks):
        x = block(x)

    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(64, activation="relu")(x)
    outputs = layers.Dense(num_targets, activation="linear")(x)
    return keras.Model(inputs, outputs, name="ndmi_transformer")
