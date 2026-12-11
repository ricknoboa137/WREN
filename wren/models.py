"""Model builders.

* :func:`build_unet_lstm` -- spatiotemporal U-Net-LSTM that forecasts the next
  NDMI image from a short sequence (from the weather-station notebook).
* :func:`build_image_transformer` -- spatiotemporal ViT that forecasts the next
  NDMI image (same output as the U-Net-LSTM, attention-based).
* :func:`build_transformer` -- attention model that maps a flattened NDMI image
  to soil moisture & temperature (from the MoistureLSTM notebook).
"""
from __future__ import annotations

from typing import Tuple

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.layers import (Concatenate, Conv2D, Dense, Input, Lambda,
                                      LSTM, MaxPooling2D, Permute, Reshape,
                                      TimeDistributed, UpSampling2D)
from tensorflow.keras.models import Model

from . import config as C
from .metrics import (MaskedMeanAbsoluteError, MaskedPSNR, MaskedSSIM, RSquared)


# --- Spatiotemporal U-Net-LSTM ------------------------------------------------
def build_unet_lstm(input_shape: Tuple[int, int, int, int],
                    num_output_channels: int = 1, aux_dim: int = 0,
                    lstm_units: int = 128, bottleneck_channels: int = 64) -> Model:
    """U-Net encoder/decoder with an LSTM bottleneck over the time axis.

    Forecasts the next NDMI image from a sequence of past ones. ``input_shape``
    = ``(sequence_length, H, W, C_in)``.

    If ``aux_dim > 0`` the model takes a second input -- an auxiliary feature
    vector (weather / season context, see
    :func:`wren.datasets.make_conditioned_sequences`) -- which is concatenated
    with the temporal bottleneck so the forecast is conditioned on it. Call
    ``model.fit([X, aux], y, ...)`` in that case.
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
    lstm_out = LSTM(lstm_units, return_sequences=False)(lstm_in)

    aux_inputs = None
    if aux_dim > 0:
        aux_inputs = Input(shape=(aux_dim,), name="aux")
        lstm_out = Concatenate()([lstm_out, aux_inputs])

    th = input_shape[1] // 4
    tw = input_shape[2] // 4
    bottleneck = Reshape((th, tw, bottleneck_channels))(
        Dense(th * tw * bottleneck_channels, activation="relu")(lstm_out)
    )

    # Decoder, with skip connections from the *last* input frame
    conv2_skip = Lambda(lambda x: x[:, -1])(conv2)
    conv1_skip = Lambda(lambda x: x[:, -1])(conv1)

    up1 = UpSampling2D((2, 2))(bottleneck)
    conv3 = Conv2D(64, 3, activation="relu", padding="same")(Concatenate()([up1, conv2_skip]))
    up2 = UpSampling2D((2, 2))(conv3)
    conv4 = Conv2D(32, 3, activation="relu", padding="same")(Concatenate()([up2, conv1_skip]))
    outputs = Conv2D(num_output_channels, 1, activation="linear")(conv4)

    model_inputs = [inputs, aux_inputs] if aux_dim > 0 else inputs
    return Model(model_inputs, outputs, name="unet_lstm")


def compile_unet_lstm(model: Model) -> Model:
    model.compile(
        optimizer="adam",
        loss=tf.keras.losses.MeanSquaredError(
            reduction=tf.keras.losses.Reduction.SUM_OVER_BATCH_SIZE),
        # weighted_metrics (not metrics) so Keras forwards the per-pixel mask
        # (sample_weight) to the metrics; otherwise the masked PSNR/SSIM never
        # receive the mask and report a constant 0.
        weighted_metrics=[
            MaskedMeanAbsoluteError(),
            MaskedPSNR(max_val=C.NDMI_VALID_MAX, min_val=C.NDMI_VALID_MIN),
            MaskedSSIM(max_val=C.NDMI_VALID_MAX, min_val=C.NDMI_VALID_MIN),
        ],
    )
    return model


# --- Tuned U-Net-LSTM (v2): channel-reduced temporal bottleneck ---------------
def build_unet_lstm_v2(input_shape: Tuple[int, int, int, int],
                       num_output_channels: int = 1, aux_dim: int = 0,
                       base_filters: int = 48, reduce_channels: int = 24,
                       lstm_units: int = 96, bottleneck_channels: int = 48,
                       dropout: float = 0.1, residual: bool = False) -> Model:
    """Resized U-Net-LSTM that is an order of magnitude smaller than v1.

    The original :func:`build_unet_lstm` runs the LSTM over the *flattened*
    encoder feature map (``hp*wp*cp`` ~ 1.1e5 features), which alone costs
    ~59M parameters and overfits a few-hundred-image dataset. Here a 1x1 conv
    first reduces the encoder channels to ``reduce_channels`` before flattening,
    so the LSTM sees a far smaller vector. Same U-Net skip structure and output,
    plus dropout for regularisation. ``input_shape`` = ``(seq, H, W, C_in)``;
    with ``aux_dim > 0`` it takes a second weather/season input.

    With ``residual=True`` the network predicts the *change* from the last input
    image: the output is ``last image + correction``, and the correction layer
    starts at zero, so the untrained model is exactly persistence.
    """
    inputs = Input(shape=input_shape)
    conv1 = TimeDistributed(Conv2D(base_filters, 3, activation="relu", padding="same"))(inputs)
    pool1 = TimeDistributed(MaxPooling2D((2, 2)))(conv1)
    conv2 = TimeDistributed(Conv2D(base_filters * 2, 3, activation="relu", padding="same"))(pool1)
    pool2 = TimeDistributed(MaxPooling2D((2, 2)))(conv2)

    # Reduce channels *before* flattening for the LSTM (the key size fix).
    red = TimeDistributed(Conv2D(reduce_channels, 1, activation="relu", padding="same"))(pool2)
    _, seq, hp, wp, cp = red.shape
    lstm_in = Reshape((seq, hp * wp * cp))(red)
    lstm_out = LSTM(lstm_units, return_sequences=False, dropout=dropout)(lstm_in)

    aux_inputs = None
    if aux_dim > 0:
        aux_inputs = Input(shape=(aux_dim,), name="aux")
        lstm_out = Concatenate()([lstm_out, aux_inputs])

    th, tw = input_shape[1] // 4, input_shape[2] // 4
    dense = Dense(th * tw * bottleneck_channels, activation="relu")(lstm_out)
    if dropout:
        dense = layers.Dropout(dropout)(dense)
    bottleneck = Reshape((th, tw, bottleneck_channels))(dense)

    conv2_skip = Lambda(lambda x: x[:, -1])(conv2)
    conv1_skip = Lambda(lambda x: x[:, -1])(conv1)
    up1 = UpSampling2D((2, 2))(bottleneck)
    conv3 = Conv2D(base_filters, 3, activation="relu", padding="same")(Concatenate()([up1, conv2_skip]))
    up2 = UpSampling2D((2, 2))(conv3)
    conv4 = Conv2D(base_filters // 2, 3, activation="relu", padding="same")(Concatenate()([up2, conv1_skip]))
    if residual:
        delta = Conv2D(num_output_channels, 1, activation="linear",
                       kernel_initializer="zeros", bias_initializer="zeros")(conv4)
        last_img = Lambda(lambda x: x[:, -1, ..., :num_output_channels])(inputs)
        outputs = layers.Add()([last_img, delta])
    else:
        outputs = Conv2D(num_output_channels, 1, activation="linear")(conv4)

    model_inputs = [inputs, aux_inputs] if aux_dim > 0 else inputs
    return Model(model_inputs, outputs, name="unet_lstm_res" if residual else "unet_lstm_v2")


# --- ConvLSTM forecaster (new) ------------------------------------------------
def build_convlstm(input_shape: Tuple[int, int, int, int],
                   num_output_channels: int = 1, aux_dim: int = 0,
                   filters=(32, 48), dropout: float = 0.1) -> Model:
    """ConvLSTM2D encoder that forecasts the next NDMI image.

    Unlike the U-Net-LSTM (which flattens space before an LSTM), ConvLSTM keeps
    the 2-D structure inside the recurrence, so spatial locality is preserved
    through time with far fewer parameters. A stack of ``ConvLSTM2D`` layers
    encodes the sequence; the last hidden state is decoded by two conv layers to
    the forecast image. ``aux`` (weather/season) is broadcast over the spatial
    grid and concatenated before decoding. ``input_shape`` = ``(seq, H, W, C)``.
    """
    seq, H, W, _ = input_shape
    inputs = Input(shape=input_shape)
    x = inputs
    for i, f in enumerate(filters):
        last = (i == len(filters) - 1)
        x = layers.ConvLSTM2D(f, 3, padding="same", return_sequences=not last,
                              dropout=dropout, recurrent_dropout=0.0)(x)
        x = layers.BatchNormalization()(x)

    aux_inputs = None
    if aux_dim > 0:
        aux_inputs = Input(shape=(aux_dim,), name="aux")
        a = Dense(filters[-1], activation="relu")(aux_inputs)
        a = Reshape((1, 1, filters[-1]))(a)
        a = Lambda(lambda t: tf.tile(t[0], [1, tf.shape(t[1])[1], tf.shape(t[1])[2], 1]))([a, x])
        x = Concatenate()([x, a])

    x = Conv2D(filters[-1], 3, activation="relu", padding="same")(x)
    x = Conv2D(filters[0], 3, activation="relu", padding="same")(x)
    outputs = Conv2D(num_output_channels, 1, activation="linear")(x)

    model_inputs = [inputs, aux_inputs] if aux_dim > 0 else inputs
    return Model(model_inputs, outputs, name="convlstm")


# --- Spatiotemporal image transformer (forecasts the next NDMI image) --------
def build_image_transformer(input_shape: Tuple[int, int, int, int],
                            num_output_channels: int = 1, aux_dim: int = 0,
                            patch_size: int = 16, embed_dim: int = 64,
                            num_heads: int = 4, ff_dim: int = 128,
                            num_blocks: int = 4) -> Model:
    """Attention-based alternative to :func:`build_unet_lstm`.

    Forecasts the next NDMI image from a sequence of past ones, producing the
    same ``(H, W, num_output_channels)`` output so it is a drop-in replacement:
    compile it with :func:`compile_unet_lstm` and train it on the data from
    :func:`wren.datasets.make_ndmi_sequences` / ``make_conditioned_sequences``.

    How it works (ViViT / MAE-decoder style):

    1. **Patchify** each frame with a strided conv -> a grid of patch tokens.
    2. Flatten to ``seq * n_patches`` tokens, add learned positional embeddings
       (so attention is over a few hundred tokens, not every pixel -- no OOM).
    3. **Self-attention** transformer blocks mix space and time jointly.
    4. Average the tokens over time, then **un-patchify**: project each patch
       token back to a ``patch_size x patch_size`` pixel block and fold the grid
       back into the full image.

    ``input_shape`` = ``(sequence_length, H, W, C_in)``. If ``aux_dim > 0`` a
    weather/season vector is added as an extra conditioning token (second input;
    call ``model.fit([X, aux], y, ...)``).
    """
    seq, H, W, _ = input_shape
    if H % patch_size or W % patch_size:
        raise ValueError(f"{H}x{W} must be divisible by patch_size={patch_size}.")
    gh, gw = H // patch_size, W // patch_size
    n_patches = gh * gw
    n_tokens = seq * n_patches

    inputs = Input(shape=input_shape)
    # Per-frame patch embedding -> (seq, gh, gw, embed)
    x = TimeDistributed(Conv2D(embed_dim, patch_size, strides=patch_size,
                               padding="valid"))(inputs)
    x = Reshape((n_tokens, embed_dim))(x)                       # (seq*gh*gw, embed)

    positions = tf.range(start=0, limit=n_tokens, delta=1)
    x = x + layers.Embedding(input_dim=n_tokens, output_dim=embed_dim)(positions)

    aux_inputs = None
    if aux_dim > 0:
        aux_inputs = Input(shape=(aux_dim,), name="aux")
        aux_tok = Reshape((1, embed_dim))(Dense(embed_dim, activation="relu")(aux_inputs))
        x = Concatenate(axis=1)([x, aux_tok])                   # extra cond. token

    for _ in range(num_blocks):
        x = TransformerBlock(embed_dim, num_heads, ff_dim)(x)

    # Drop the aux token (if any) and average the patch tokens over time.
    x = Lambda(lambda t: t[:, :n_tokens, :])(x)
    x = Reshape((seq, n_patches, embed_dim))(x)
    x = Lambda(lambda t: tf.reduce_mean(t, axis=1))(x)         # (n_patches, embed)

    # Un-patchify: each token -> a patch of pixels, folded back to (H, W, C).
    x = Dense(patch_size * patch_size * num_output_channels, activation="linear")(x)
    x = Reshape((gh, gw, patch_size, patch_size, num_output_channels))(x)
    x = Permute((1, 3, 2, 4, 5))(x)                            # (gh, p, gw, p, C)
    outputs = Reshape((H, W, num_output_channels))(x)

    model_inputs = [inputs, aux_inputs] if aux_dim > 0 else inputs
    return Model(model_inputs, outputs, name="image_transformer")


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


def build_transformer(input_shape: Tuple[int, int, int], num_targets: int = 2,
                      patch_size: int = 16, embed_dim: int = 64, num_heads: int = 4,
                      ff_dim: int = 128, num_blocks: int = 2) -> Model:
    """Patch-based (ViT-style) transformer mapping an NDMI image to soil values.

    ``input_shape`` = ``(H, W, C)``. The image is split into ``patch_size`` x
    ``patch_size`` patches, each linearly embedded into a token. Self-attention
    then runs over the (few dozen) patch tokens rather than over every pixel --
    this is what avoids the ``[heads, n, n]`` out-of-memory blow-up you get when
    a 128x112 image is flattened to a 14336-long pixel "sequence".
    """
    h, w, _ = input_shape
    if h % patch_size or w % patch_size:
        raise ValueError(
            f"input {h}x{w} must be divisible by patch_size={patch_size}.")
    n_patches = (h // patch_size) * (w // patch_size)

    inputs = keras.Input(shape=input_shape)
    # Strided conv = non-overlapping patch extraction + linear embedding.
    patches = layers.Conv2D(embed_dim, kernel_size=patch_size, strides=patch_size,
                            padding="valid")(inputs)          # (h/p, w/p, embed)
    x = layers.Reshape((n_patches, embed_dim))(patches)       # (n_patches, embed)

    positions = tf.range(start=0, limit=n_patches, delta=1)
    pos_emb = layers.Embedding(input_dim=n_patches, output_dim=embed_dim)(positions)
    x = x + pos_emb

    block = TransformerBlock(embed_dim, num_heads, ff_dim)
    for _ in range(num_blocks):
        x = block(x)

    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(64, activation="relu")(x)
    outputs = layers.Dense(num_targets, activation="linear")(x)
    return keras.Model(inputs, outputs, name="ndmi_vit")


def build_soil_mlp(input_dim: int, num_targets: int = 2,
                   hidden=(64, 32), dropout: float = 0.2) -> Model:
    """Compact fusion MLP for the reframed soil task.

    Takes a flat feature vector (recent NDMI history + weather drivers +
    day-of-year, see :func:`wren.datasets.make_soil_feature_table`) and predicts
    ``num_targets`` soil values. Small on purpose: the dataset is ~150 samples,
    so a heavy network would overfit. Standardize the inputs/targets before
    training.
    """
    inp = keras.Input(shape=(input_dim,))
    x = inp
    for h in hidden:
        x = layers.Dense(h, activation="relu")(x)
        if dropout:
            x = layers.Dropout(dropout)(x)
    out = layers.Dense(num_targets, activation="linear")(x)
    return keras.Model(inp, out, name="soil_mlp")


def compile_regressor(model: Model, num_targets: int = 2,
                      learning_rate: float = 1e-3) -> Model:
    """Compile a regression model with MAE, RMSE and R^2 metrics.

    These are the meaningful scores for continuous targets. Classification
    scores like F1/precision/recall do *not* apply -- soil moisture and
    temperature are continuous, not classes. If you later bin water stress into
    discrete classes, swap in a softmax head + those metrics.
    """
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="mean_squared_error",
        metrics=[
            "mae",
            keras.metrics.RootMeanSquaredError(name="rmse"),
            RSquared(num_outputs=num_targets, name="r2"),
        ],
    )
    return model


def compile_transformer(model: Model, num_targets: int = 2,
                        learning_rate: float = 1e-4) -> Model:
    """Backwards-compatible alias for :func:`compile_regressor` (used by the
    image-only ViT baseline)."""
    return compile_regressor(model, num_targets=num_targets, learning_rate=learning_rate)
