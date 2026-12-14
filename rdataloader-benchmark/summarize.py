"""Turn the logs written by run.sh into results/latest.json for the dashboard.

    python summarize.py RESULTS_DIR EPOCHS BATCH_SIZE
"""

import datetime
import json
import pathlib
import platform
import re
import sys

ANSI = re.compile(r"\x1b\[[0-9;]*m")
# Last progress-bar line of an epoch, e.g. "10/10 ━━━━ 119s 11s/step - loss: ..."
EPOCH = re.compile(r"^(\d+)/\1 \S+ (\d+)s ")


def parse(log):
    lines = ANSI.sub("", log.read_text()).replace("\r", "\n").splitlines()
    epochs, steps = [], None
    for line in lines:
        m = EPOCH.match(line.strip())
        if m and "learning_rate" in line:  # the line printed once the epoch is complete
            steps = int(m.group(1))
            epochs.append(int(m.group(2)))
    wall = next(float(line.split()[1]) for line in lines if line.startswith("wall_time_s"))
    root = next((line.split()[1] for line in lines if line.startswith("ROOT ")), None)
    return {"steps_per_epoch": steps, "epoch_times_s": epochs, "wall_time_s": round(wall, 1)}, root


def main():
    results, epochs, batch_size = pathlib.Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    uproot, _ = parse(results / "train_cnn.txt")
    rdl, _ = parse(results / "train_cnn_root.txt")
    import ROOT  # noqa: E402, only for the version

    out = {
        "date": datetime.date.today().isoformat(),
        "root_version": ROOT.__version__,
        "machine": platform.processor() or platform.machine(),
        "epochs": epochs,
        "batch_size": batch_size,
        "results": {"uproot (train_cnn.py)": uproot, "RDataLoader (train_cnn_root.py)": rdl},
        "speedup": round(uproot["wall_time_s"] / rdl["wall_time_s"], 2),
    }
    json.dump(out, sys.stdout, indent=2)
    print()


if __name__ == "__main__":
    main()
