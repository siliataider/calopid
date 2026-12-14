#!/usr/bin/env python
# coding: utf-8
"""Train CNNs."""
import ROOT

import argparse
import logging

import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.callbacks import ReduceLROnPlateau
from tensorflow.keras.models import load_model

from config import tensor_spec_mufilter, tensor_spec_target
from losses import normalised_mse, normalised_rmse
from preprocessing_root import reshape_data


# Sizes derived from the original X (3279, 116) and X_mufilter (3279, 34) hitmaps,
# flattened row-major into the RVec<Float_t> columns
N_STRIPS = 3279
X_PLANES = 116
X_MUFILTER_PLANES = 34
X_SIZE = N_STRIPS * X_PLANES  # 380364
X_MUFILTER_SIZE = N_STRIPS * X_MUFILTER_PLANES  # 111486


def main():
    """Train a pre-built Keras CNN model."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        help="""Keras model to load.""",
        required=True,
    )
    parser.add_argument(
        "-n",
        "--epochs",
        type=int,
        help="""Number of epochs to train for to use.""",
        required=True,
    )
    parser.add_argument(
        "-b",
        "--batch-size",
        type=int,
        help="""Number of samples per batch.""",
        required=True,
    )
    parser.add_argument(
        "--data",
        help="""Training dataset to use.""" """Supports retieval via XRootD.""",
        required=True,
    )
    parser.add_argument(
        "--regression",
        help="""Whether to perform regression or classification (default).""",
        action="store_true",
    )
    parser.add_argument(
        "--target",
        help="""Target variable for inference.""",
        default="nu_flavour",
        choices=["nu_flavour", "nu_energy"],
    )
    args = parser.parse_args()

    rdf = ROOT.RDataFrame("df", args.data)
    n_events = rdf.Count().GetValue()

    if "energy" in args.model:
        args.target = "nu_energy"
        args.regression = True

    loader = ROOT.Experimental.ML.RDataLoader(
        rdf,
        columns=["X", "X_mufilter", args.target],
        target=args.target,
        batch_size=args.batch_size,
        batches_in_memory=5,
        max_vec_sizes={"X": X_SIZE, "X_mufilter": X_MUFILTER_SIZE},
    )

    ds_train = (
        loader.as_tensorflow()
        .map(reshape_data)
        .repeat()
    )

    keras.config.enable_unsafe_deserialization()
    model = load_model(
        args.model,
        custom_objects={"normalised_mse": normalised_mse, "loss": normalised_rmse},
    )

    reduce_lr = ReduceLROnPlateau(
        monitor="loss", factor=0.5, patience=6, min_lr=1e-6, verbose=1
    )

    fit_result = model.fit(
        ds_train.prefetch(tf.data.AUTOTUNE),
        epochs=args.epochs,
        steps_per_epoch=loader.num_batches,
        callbacks=[reduce_lr],
    )

    model_name = model.name
    epochs = args.epochs + int(args.model.split("_")[-1].split(".")[0][1:])
    model.save(f"{model_name}_n{n_events}_e{epochs}.keras")
    history = pd.DataFrame(fit_result.history)
    history.to_csv(f"history_{model_name}_n{n_events}_e{epochs}.csv")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()

"""
GPU Training Summary (BATCH SIZE 16)
Time: ~3.7 hours total (5 epochs × ~45 minutes each)
Epoch   Time            Loss    MAE
1       2702s (~45min)  0.6153  207.1
2       2690s (~45min)  0.0464  42.7
3       2690s (~45min)  0.0401  40.4
4       2689s (~45min)  0.0389  40.3
5       2688s (~45min)  0.0357  38.5

batches_in_memory=5
5000/5000 ━━━━━━━━━━━━━━━━━━━━ 2625s 523ms/step - loss: 0.6198 - mae: 209.0988 - learning_rate: 0.0010
Epoch 2/5
5000/5000 ━━━━━━━━━━━━━━━━━━━━ 2614s 523ms/step - loss: 0.0676 - mae: 46.8068 - learning_rate: 0.0010
Epoch 3/5
5000/5000 ━━━━━━━━━━━━━━━━━━━━ 2614s 523ms/step - loss: 0.0559 - mae: 44.7124 - learning_rate: 0.0010
Epoch 4/5
5000/5000 ━━━━━━━━━━━━━━━━━━━━ 2613s 523ms/step - loss: 0.0473 - mae: 42.7837 - learning_rate: 0.0010
Epoch 5/5
5000/5000 ━━━━━━━━━━━━━━━━━━━━ 2613s 523ms/step - loss: 0.0448 - mae: 42.2920 - learning_rate: 0.0010

batches_in_memory=100
5000/5000 ━━━━━━━━━━━━━━━━━━━━ 2702s 538ms/step - loss: 0.6153 - mae: 207.0676 - learning_rate: 0.0010
Epoch 2/5
5000/5000 ━━━━━━━━━━━━━━━━━━━━ 2690s 538ms/step - loss: 0.0464 - mae: 42.6888 - learning_rate: 0.0010
Epoch 3/5
5000/5000 ━━━━━━━━━━━━━━━━━━━━ 2690s 538ms/step - loss: 0.0401 - mae: 40.3623 - learning_rate: 0.0010
Epoch 4/5
5000/5000 ━━━━━━━━━━━━━━━━━━━━ 2689s 538ms/step - loss: 0.0389 - mae: 40.2689 - learning_rate: 0.0010
Epoch 5/5
5000/5000 ━━━━━━━━━━━━━━━━━━━━ 2688s 538ms/step - loss: 0.0357 - mae: 38.4821 - learning_rate: 0.0010

"""