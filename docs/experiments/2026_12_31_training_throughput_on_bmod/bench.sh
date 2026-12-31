#!/bin/bash
# bench.sh CONFIG OUTPUT [overrides...]: 300 training steps without validation or checkpoints; prints the median
# lines/s and seconds per step of the logged intervals after step 100, and the mean GPU utilization (nvidia-smi).
# Run main against a branch with the same command, e.g. with PYTHONPATH=<checkout of main>/src for main.
config=$1; out=$2; shift 2
rm -rf "$out"
nvidia-smi dmon -s u -d 1 > "$out.dmon" &
monitor=$!
uv run --no-sync pero-training train -c "$config" --output "$out" -o training.steps=300 \
  -o training.eval_every=100000 -o training.checkpoint_every=100000 -o training.log_every=50 "$@" > "$out.log" 2>&1
kill $monitor
python3 - "$out" <<'PY'
import json, statistics, sys
out = sys.argv[1]
log = [json.loads(line) for line in open(f"{out}/log.jsonl")]
train = [e for e in log if e.get("group") == "train" and e["step"] > 100]
util = [int(l.split()[1]) for l in open(f"{out}.dmon") if l.strip() and not l.startswith("#")]
util = util[len(util) // 3 :]  # after start-up
print(
    f"lines/s {statistics.median(e['lines_per_s'] for e in train):.0f}"
    f" s/step {statistics.median(e['seconds_per_step'] for e in train):.3f}"
    f" peak {max(e['peak_reserved_gb'] for e in train)} GB gpu {statistics.mean(util):.0f}%"
    f" losses {[round(e['loss'], 3) for e in log if e.get('group') == 'train']}"
)
PY
