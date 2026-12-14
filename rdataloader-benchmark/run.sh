#!/usr/bin/env bash
# Run the AdvSND calopid RDataLoader benchmark. See README.md in this folder.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA="$HERE/data"
cd "$HERE/.."

# Show which ROOT is used, so a wrong installation is noticed right away
python -c "import ROOT; print('ROOT', ROOT.__version__, 'from', ROOT.__file__)"

if [ -z "$(ls -A "$DATA" | grep -v '^.gitignore$')" ]; then
  echo "No data in $DATA: see the Data section of rdataloader-benchmark/README.md" >&2
  exit 1
fi

# TODO: benchmark command(s)
