# AdvSND calopid: RDataLoader benchmark

Fork of [olantwin/calopid](https://github.com/olantwin/calopid), the CNN energy regression for the
AdvSND calorimeter of SND@LHC.

This `rdataloader` branch contains only the changes needed to load the training data with ROOT's
[`RDataLoader`](https://root.cern/doc/master/group__Py__ML.html), plus this folder. To see them:

```bash
git diff main...rdataloader
```

Part of [rdataloader-benchmarks](https://github.com/siliataider/rdataloader-benchmarks).

## What is compared

Both scripts train the same pre-built Keras CNN on the same ROOT file, with the same batch size:

- `train_cnn.py` is the original, unchanged. It reads the file with uproot one event at a time
  (`step_size=1`) inside a `tf.data.Dataset.from_generator`, reshapes each event, then batches.
- `train_cnn_root.py` reads the same file with `RDataLoader` (`as_tensorflow()`), which yields whole
  batches of flattened `X` and `X_mufilter` arrays. `preprocessing_root.py` splits and reshapes them
  per batch into the three detector views the model expects.

The data loading is the only difference. Note that the uproot path casts the hitmaps to `float16`,
while RDataLoader delivers `float32`.

## Data

The data and the model are not distributed with this repository. Put the following files in
`rdataloader-benchmark/data/`:

| File | Size | Content |
|---|---|---|
| `df_piplus_target_sat7_train.root` | 2.8 GB | Training sample, TTree `df`, 80000 events with `X[3279][116]`, `X_mufilter[3279][34]` and `nu_energy` |
| `CNN_nadelhorn-nmse-5-flip_energy_combined_e0.keras` | 95 MB | Untrained energy regression CNN, built with `build_cnn_regressor.ipynb` |

Ask the calopid authors for the training sample. Other paths can be given with the `DATA` and `MODEL`
environment variables.

## Run

TensorFlow 2.17 needs Python 3.9 to 3.12.

```bash
git clone -b rdataloader https://github.com/siliataider/calopid.git
cd calopid
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r rdataloader-benchmark/requirements.txt
# put the data files in rdataloader-benchmark/data/
./rdataloader-benchmark/run.sh [EPOCHS] [BATCH_SIZE]   # defaults: 1 epoch, batch size 16
```

`run.sh` trains with each script in its own process, saves the logs in `results/*.txt` and the
trained models in `results/models/`, and writes the timings to `results/latest.json`.

One epoch over the full sample takes hours on a CPU (about 2 h at batch size 16), so use a GPU
machine for the full benchmark.

## Results

No full measurement yet: it needs a GPU machine.

Smoke check on 2026-12-14 (pip ROOT 6.42.00, TensorFlow 2.17, CPU only): both scripts train one epoch
over a 160-event slice of the training sample at batch size 16 (10 steps). On a CPU the model takes about
11 s per step, which hides the data loading, so this only shows that both paths run, not which one is
faster.
