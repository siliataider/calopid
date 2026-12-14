#!/usr/bin/env bash
# Run the AdvSND calopid RDataLoader benchmark. See README.md in this folder.
#
#   ./rdataloader-benchmark/run.sh [EPOCHS] [BATCH_SIZE]
#
# Trains the same pre-built Keras CNN twice, once with the original uproot data loading (train_cnn.py)
# and once with RDataLoader (train_cnn_root.py), each in its own process.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EPOCHS="${1:-1}"
BATCH_SIZE="${2:-16}"
DATA="${DATA:-$HERE/data/df_piplus_target_sat7_train.root}"
MODEL="${MODEL:-$HERE/data/CNN_nadelhorn-nmse-5-flip_energy_combined_e0.keras}"
OUT="$HERE/results"

# Show which ROOT is used, so a wrong installation is noticed right away
python -c "import ROOT; print('ROOT', ROOT.__version__, 'from', ROOT.__file__)"

for f in "$DATA" "$MODEL"; do
  if [ ! -f "$f" ]; then
    echo "Missing $f: see the Data section of rdataloader-benchmark/README.md" >&2
    exit 1
  fi
done

# The training scripts save the trained model and its history in the current folder
mkdir -p "$OUT/models"
cd "$OUT/models"

for script in train_cnn train_cnn_root; do
  echo "=== $script: $EPOCHS epoch(s), batch size $BATCH_SIZE"
  start=$(date +%s.%N)
  python "$HERE/../$script.py" --model "$MODEL" --data "$DATA" -n "$EPOCHS" -b "$BATCH_SIZE" 2>&1 \
    | tee "$OUT/$script.txt"
  end=$(date +%s.%N)
  echo "wall_time_s $(echo "$end - $start" | bc)" | tee -a "$OUT/$script.txt"
done

python "$HERE/summarize.py" "$OUT" "$EPOCHS" "$BATCH_SIZE" > "$OUT/latest.json"
cat "$OUT/latest.json"
