"""Preprocessing and IO functions."""

import tensorflow as tf


N_STRIPS = 3279
X_PLANES = 116
X_MUFILTER_PLANES = 34
X_SIZE = N_STRIPS * X_PLANES
X_MUFILTER_SIZE = N_STRIPS * X_MUFILTER_PLANES

@tf.function
def reshape_data(train_data, truth):
    x_flat = train_data[:, :X_SIZE]
    x_mufilter_flat = train_data[:, X_SIZE:X_SIZE + X_MUFILTER_SIZE]

    # Use -1 so TF infers the batch dimension correctly during tracing
    hitmaps = tf.reshape(x_flat, (-1, N_STRIPS, X_PLANES))
    hitmaps_mufilter = tf.reshape(x_mufilter_flat, (-1, N_STRIPS, X_MUFILTER_PLANES))

    hitmaps_v = hitmaps[:, :, ::2]
    hitmaps_h = hitmaps[:, :, 1::2]

    X_v = tf.expand_dims(tf.transpose(hitmaps_v, perm=[0, 2, 1]), 3) # vertical view of target detector
    X_h = tf.expand_dims(tf.transpose(hitmaps_h, perm=[0, 2, 1]), 3) # horizontal view of target detector
    X_mufilter_h = tf.expand_dims(tf.transpose(hitmaps_mufilter, perm=[0, 2, 1]), 3) # mufilter detector

    return (X_v, X_h, X_mufilter_h), truth # true neutrino energy

