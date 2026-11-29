#!/bin/sh
# Reruns Table 1 / Figure 1a of the paper: 9 settings x 3 arms (no gate, standard gate, gate + offset exp(-W/2)).
# 27 runs of 6-13 s each on a laptop CPU, about 5 minutes. Writes results_repro.jsonl, then prints the table.
# Step 0 rebuilds the offset tables from the training text, so the count step is checked too.
# The vocabulary-4096 setting needs data/v4096/train.bin (python3 data/prepare_v4096.py); it is skipped without it.
set -e
cd "$(dirname "$0")"
OUT=results_repro.jsonl
rm -f "$OUT"
mkdir -p runs/repro

python3 analysis/pf_tables.py 1024 data runs/repro/trW
HAVE4K=0
if [ -f data/v4096/train.bin ]; then python3 analysis/pf_tables.py 4096 data/v4096 runs/repro/trW4k; HAVE4K=1; fi

run() {  # run "<setting name>" <layers> <flags...>
  name=$1; L=$2; shift 2
  off=$(printf '0%.0s' $(seq "$L")); on=$(printf '1%.0s' $(seq "$L"))
  tab=runs/repro/trW_k05.npy
  case "$*" in *"--V 4096"*) tab=runs/repro/trW4k_k05.npy ;; esac
  for arm in nogate gate offset; do
    case $arm in
      nogate) g="--gates $off" ;;
      gate)   g="--gates $on" ;;
      offset) g="--gates $on --wvbias $tab" ;;
    esac
    nice -n 10 python3 train.py --L "$L" "$@" $g --tag "$name|$arm" --out "$OUT" > /dev/null
    echo "done: $name, $arm"
  done
}

run "2 layers, width 64, 450 steps"  2 --d 64  --steps 450 --init gpt2  --lr 0.01 --elr 0.03
run "4 layers, width 32, 450 steps"  4 --d 32  --steps 450 --init gpt2  --lr 0.01 --elr 0.03
run "2 layers, width 32, 800 steps"  2 --d 32  --steps 800 --init gpt2  --lr 0.01 --elr 0.03
run "2 layers, width 128, 250 steps" 2 --d 128 --steps 250 --init gpt2  --lr 0.01 --elr 0.03
run "8 layers, width 32, 250 steps"  8 --d 32  --steps 250 --init gpt2  --lr 0.01 --elr 0.03
run "8 layers, loud start, 150 steps" 8 --d 32 --steps 150 --init torch --lr 0.01 --elr 0.1
run "4 layers, width 64, loud start, 150 steps" 4 --d 64 --steps 150 --init torch --lr 0.02 --elr 0.1
run "context 256, 450 steps"         2 --d 32  --steps 450 --init gpt2  --lr 0.01 --elr 0.03 --T 256 --B 4
if [ $HAVE4K = 1 ]; then
run "vocabulary 4096, 450 steps"     2 --d 64  --steps 450 --init gpt2  --lr 0.01 --elr 0.03 --V 4096 --data data/v4096
else echo "skipped: vocabulary 4096 (run python3 data/prepare_v4096.py first)"; fi

python3 analysis/summarize_repro.py "$OUT"
