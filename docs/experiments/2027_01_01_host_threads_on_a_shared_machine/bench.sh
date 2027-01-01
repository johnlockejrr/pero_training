#!/bin/bash
# bench.sh CONFIG NAME GPU [VAR=VALUE ...] -- [overrides]: 500 training steps of CONFIG on GPU, then the median
# lines/s and data wait of the log lines after step 200. Extra environment variables (e.g. OMP_NUM_THREADS=1,
# or PYTHONPATH of another checkout) go before "--", config overrides after it.
set -u
CONFIG=$1; NAME=$2; GPU=$3; shift 3
ENVS=(); while [ $# -gt 0 ] && [ "$1" != "--" ]; do ENVS+=("$1"); shift; done; shift
mkdir -p bench && rm -rf "bench/$NAME"
env CUDA_VISIBLE_DEVICES="$GPU" "${ENVS[@]}" pero-training train -c "$CONFIG" --output "bench/$NAME" \
  -o training.steps=500 -o training.log_every=50 -o training.eval_every=100000 \
  -o training.checkpoint_every=100000 -o data.validation_lines=64 "$@" > "bench/$NAME.log" 2>&1
python3 - "bench/$NAME.log" "$NAME" <<'PY'
import re, statistics, sys
pattern = r"step (\d+) .*lines_per_s ([\d.]+) data_wait ([\d.]+)"
late = [m for m in re.finditer(pattern, open(sys.argv[1]).read()) if int(m[1]) > 200]
print(sys.argv[2], "lines/s", statistics.median(float(m[2]) for m in late),
      "data_wait", statistics.median(float(m[3]) for m in late))
PY
