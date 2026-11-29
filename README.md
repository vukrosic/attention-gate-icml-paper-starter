# When One Word Is Enough to Predict the Next Word, Turning Attention Down Lowers the Loss

A starter for an ICML or other conference paper: a finished small-scale paper ([PAPER.pdf](PAPER.pdf)) with the code, data, logged runs and LaTeX source to rerun it and build on it. Every run takes 6-13 s on a laptop CPU.

[![Page 1 of the paper](figs/page1.webp)](PAPER.pdf)

## The finding

The attention output gate (Qiu et al. 2025) mostly sets one volume per word. That volume follows **W(w) = unigram loss − bigram loss of the next token after word w**, which plain counts on the training text give before training. Adding the fixed offset v(w) = exp(−W/2) to the gate, `gate = σ(z + logit v(w))`, adds no weights and lowers validation loss by **0.041 nats** on average over 9 settings (60k-558k parameters), against 0.025 for the standard gate. The lead grows with depth: +0.001 nats at 2 layers, +0.058 at 8.

## Run it

```bash
pip install -r requirements.txt
```

```bash
python3 train.py --L 4 --d 32 --steps 450 --init gpt2 --lr 0.01 --elr 0.03 --gates 1111 --wvbias runs/trW_k05.npy --tag try --out try.jsonl
```

That trains one 4-layer model with the offset in about 10 s. Drop `--wvbias` for the standard gate, or use `--gates 0000` for no gate. `python3 train.py -h` lists every flag.

Rerun the paper's main table (27 runs, about 5 minutes; the vocabulary-4096 row needs `python3 data/prepare_v4096.py` first, a 95 MB download):

```bash
./reproduce.sh
```

Rebuild the figures and the PDF:

```bash
python3 analysis/make_figs.py && sh paper/build.sh
```

## Files

- `train.py`: the model and training loop (RMSNorm, RoPE, QK-norm, SwiGLU, tied word tables; Muon on block matrices, Adam on tables). The offset is `--wvbias`.
- `analysis/`: `pf_tables.py` builds W and the offset table from the training split; `make_figs.py` draws the figures; `summarize_repro.py` prints the reproduce table.
- `data/`: FineWeb-Edu slice, vocabulary 1024. `data/v4096/` holds the vocabulary-4096 tokenizer and its build script.
- `runs/`: offset tables and the saved arrays the figures use.
- `paper/`, `figs/`: LaTeX source (ICML style) and figures.
- `notebook/`: the lab notebook. `RESULTS.md` has 13 rounds of tables, `results.jsonl` all 667 runs, `scripts/` the earlier analyses.

## Next steps to try

1. Skip attention for high-W words: force the gate to 0 above a threshold and drop their query and output compute.
2. Go deeper than 8 layers, where the lead is still growing.
3. Context-aware W (trigram, or per position) to recover the smaller gain at context 256.

## Data and licence

Text: FineWeb-Edu (ODC-By), `shard_00000.parquet` of `karpathy/fineweb-edu-100b-shuffle` at revision `4c8f30d6`. Code: MIT.
