# AdvSND calopid: RDataLoader benchmark

Fork of [olantwin/calopid](https://github.com/olantwin/calopid).

This `rdataloader` branch contains only the changes needed to load the training data with ROOT's
[`RDataLoader`](https://root.cern/doc/master/group__Py__ML.html), plus this folder. To see them:

```bash
git diff main...rdataloader
```

Part of [rdataloader-benchmarks](https://github.com/siliataider/rdataloader-benchmarks).

## What is compared

TODO

## Data

The data is not distributed with this repository. Put the following files in
`rdataloader-benchmark/data/`:

| File | Size | Where to get it |
|---|---|---|
| TODO | | |

## Run

```bash
git clone -b rdataloader https://github.com/siliataider/calopid.git
cd calopid
python3 -m venv .venv
source .venv/bin/activate
pip install -r rdataloader-benchmark/requirements.txt
# put the data files in rdataloader-benchmark/data/
./rdataloader-benchmark/run.sh
```

## Results

TODO: latest numbers, with ROOT version, date and machine. The same numbers are stored in
`rdataloader-benchmark/results/latest.json` for the dashboard.
