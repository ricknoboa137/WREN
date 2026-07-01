"""Masked Keras metrics that ignore the null (outside-field) region.

The mask is supplied per sample via Keras' ``sample_weight`` (1 = valid pixel,
0 = null). Ported and tidied from ``Weather_Stations_DataAnalysis.ipynb``.
"""
from __future__ import annotations

import tensorflow as tf

from . import config as C


def masked_mse_loss(y_true, y_pred):
    """Per-pixel MSE; the actual masking is applied by Keras through
    ``sample_weight`` passed to ``model.fit``."""
    mse = tf.keras.losses.MeanSquaredError(reduction=tf.keras.losses.Reduction.NONE)
    return mse(y_true, y_pred)


def _expand_mask(sample_weight, ref):
    if tf.rank(sample_weight) < tf.rank(ref):
        return tf.expand_dims(sample_weight, axis=-1)
    return sample_weight


class MaskedMeanAbsoluteError(tf.keras.metrics.Metric):
    def __init__(self, name="masked_mae", **kwargs):
        super().__init__(name=name, **kwargs)
        self.total = self.add_weight(name="total", initializer="zeros")
        self.count = self.add_weight(name="count", initializer="zeros")

    def update_state(self, y_true, y_pred, sample_weight=None):
        abs_err = tf.abs(y_true - y_pred)
        if sample_weight is not None:
            w = _expand_mask(sample_weight, abs_err)
            abs_err = abs_err * w
            count = tf.reduce_sum(tf.cast(sample_weight, tf.float32)) * tf.cast(tf.shape(y_true)[-1], tf.float32)
        else:
            count = tf.cast(tf.size(abs_err), tf.float32)
        self.total.assign_add(tf.reduce_sum(abs_err))
        self.count.assign_add(count)

    def result(self):
        return tf.math.divide_no_nan(self.total, self.count)

    def reset_state(self):
        self.total.assign(0.0)
        self.count.assign(0.0)


class RSquared(tf.keras.metrics.Metric):
    """Streaming coefficient of determination (R^2) for regression targets.

    Computed per output column and averaged (sklearn 'uniform_average' style), so
    targets on different scales (e.g. soil moisture vs. temperature) contribute
    equally. TF 2.10 has no built-in R2Score, hence this implementation.
    """

    def __init__(self, num_outputs: int = 1, name="r2", **kwargs):
        super().__init__(name=name, **kwargs)
        self.num_outputs = num_outputs
        self.sum_y = self.add_weight(name="sum_y", shape=(num_outputs,), initializer="zeros")
        self.sum_y2 = self.add_weight(name="sum_y2", shape=(num_outputs,), initializer="zeros")
        self.ss_res = self.add_weight(name="ss_res", shape=(num_outputs,), initializer="zeros")
        self.count = self.add_weight(name="count", initializer="zeros")

    def update_state(self, y_true, y_pred, sample_weight=None):
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.cast(y_pred, tf.float32)
        self.sum_y.assign_add(tf.reduce_sum(y_true, axis=0))
        self.sum_y2.assign_add(tf.reduce_sum(tf.square(y_true), axis=0))
        self.ss_res.assign_add(tf.reduce_sum(tf.square(y_true - y_pred), axis=0))
        self.count.assign_add(tf.cast(tf.shape(y_true)[0], tf.float32))

    def result(self):
        mean_y = tf.math.divide_no_nan(self.sum_y, self.count)
        ss_tot = self.sum_y2 - self.count * tf.square(mean_y)
        r2 = 1.0 - tf.math.divide_no_nan(self.ss_res, ss_tot)
        return tf.reduce_mean(r2)

    def reset_state(self):
        for v in self.variables:
            v.assign(tf.zeros_like(v))


class MaskedPSNR(tf.keras.metrics.Metric):
    def __init__(self, name="masked_psnr", max_val=C.NDMI_VALID_MAX,
                 min_val=C.NDMI_VALID_MIN, **kwargs):
        super().__init__(name=name, **kwargs)
        self.total = self.add_weight(name="total", initializer="zeros")
        self.n = self.add_weight(name="n", initializer="zeros")
        self.range_sq = (max_val - min_val) ** 2

    def update_state(self, y_true, y_pred, sample_weight=None):
        if sample_weight is None:
            return
        mask = tf.cast(_expand_mask(sample_weight, y_true), tf.float32)
        sq = tf.square(y_true - y_pred) * mask
        sum_sq = tf.reduce_sum(sq, axis=[1, 2, 3])
        n_valid = tf.reduce_sum(mask, axis=[1, 2, 3])
        mse = tf.math.divide_no_nan(sum_sq, n_valid)
        psnr = tf.where(mse > 1e-10,
                        10.0 * tf.math.log(self.range_sq / mse) / tf.math.log(10.0),
                        100.0)
        # Weight by whether the image has any valid pixel (avoids tf.boolean_mask,
        # which fails under graph tracing when used as a weighted metric).
        keep = tf.cast(n_valid > 0, tf.float32)          # (batch,)
        self.total.assign_add(tf.reduce_sum(psnr * keep))
        self.n.assign_add(tf.reduce_sum(keep))

    def result(self):
        return tf.math.divide_no_nan(self.total, self.n)

    def reset_state(self):
        self.total.assign(0.0)
        self.n.assign(0.0)


class MaskedSSIM(tf.keras.metrics.Metric):
    def __init__(self, name="masked_ssim", max_val=C.NDMI_VALID_MAX,
                 min_val=C.NDMI_VALID_MIN, **kwargs):
        super().__init__(name=name, **kwargs)
        self.total = self.add_weight(name="total", initializer="zeros")
        self.n = self.add_weight(name="n", initializer="zeros")
        self.dynamic_range = max_val - min_val

    def update_state(self, y_true, y_pred, sample_weight=None):
        if sample_weight is None:
            return
        mask = tf.cast(_expand_mask(sample_weight, y_true), tf.bool)
        # Null pixels set to 0 so they do not dominate the windowed SSIM.
        yt = tf.where(mask, y_true, tf.zeros_like(y_true))
        yp = tf.where(mask, y_pred, tf.zeros_like(y_pred))
        ssim = tf.image.ssim(yt, yp, max_val=self.dynamic_range)   # (batch,)
        # Weight by whether the image has any valid pixel (avoids tf.boolean_mask,
        # which fails under graph tracing when used as a weighted metric).
        keep = tf.cast(tf.reduce_any(mask, axis=[1, 2, 3]), tf.float32)  # (batch,)
        self.total.assign_add(tf.reduce_sum(ssim * keep))
        self.n.assign_add(tf.reduce_sum(keep))

    def result(self):
        return tf.math.divide_no_nan(self.total, self.n)

    def reset_state(self):
        self.total.assign(0.0)
        self.n.assign(0.0)
