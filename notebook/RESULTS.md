# Results: word-driven attention output gate (2026-11-29)

All runs on a laptop CPU, under 10 s each, FineWeb slice (1.7M tokens, vocab 1024, seq 64). Gain = no-gate baseline loss minus arm loss, each arm at its own best rates. Raw rows: `results.jsonl`.

## Round 1 — tuning both rates erases most of the earlier gain

Earlier runs (research/gate-muon) used Muon lr 0.08 and embedding lr 3e-3. Best rates found: Muon 0.01-0.02, embedding 0.1. At those rates (4 layers, width 64, 150 steps) the word gate's gain fell from +0.175 to +0.043 and the standard gate's from +0.060 to +0.015.

| Setting | Std gate | Constant gate | Word gate |
|---|---|---|---|
| 4L width 64, 150 steps | +0.015 | +0.012 | +0.043 |
| 4L width 128 | +0.033 | +0.036 | +0.038 |
| 8L width 32 | +0.053 | +0.061 | +0.062 |
| 4L width 64, 250 steps | +0.038 | +0.027 | +0.033 |
| 4L width 64, context 256 | +0.030 | +0.018 | +0.050 |
| Adam on matrices, 4L width 64 | +0.037 | +0.031 | +0.062 |

Takeaway: at tuned rates a constant per-channel gate (no input) gets about the same gain as the standard gate; the word gate leads by more than 0.02 in 3 of 6 rows. Mean word minus standard: +0.017.

## Round 2 — controls (4L width 64, Muon 0.02, embedding 0.1; baseline 4.8187)

| Arm | Gain |
|---|---|
| Word gate | +0.043 |
| Word gate, frozen random weights | +0.025 |
| Word gate, no gradient into the embedding | +0.022 |
| Word gate switched off at test time | -0.789 |
| Own gate table per token (+65k weights) | +0.075 |
| Wider MLP, same weights as the gate | -0.018 |
| Value residual | +0.023 |
| Value embeddings, 3 tables (+196k weights) | +0.112 |

## Round 3 — gates on top of value embeddings (tables in layers 2+)

| Setting | VE alone | VE + std gate | VE + word gate |
|---|---|---|---|
| 4L width 64 | 4.7070 | -0.003 | +0.027 |
| 4L width 128 | 4.6549 | +0.007 | +0.007 |
| 8L width 32 | 4.9064 | +0.005 | +0.037 |

Takeaway: with value embeddings the standard gate adds nothing; the word gate still adds +0.027 to +0.037 in 2 of 3 settings.

## Other corrections
- "Layer 1's gate is essential" was an artifact of the too-high Muon rate: at the tuned rate, gates in layers 2-8 only give +0.061 (8L width 32).
- No attention sink forms in any run (1-3% first-token attention, also at context 256), so Qiu et al.'s sink-removal mechanism cannot be tested here.

## Verdict
Word gate alone vs standard gate: Killed (mean lead +0.017, under 0.02 in 3 of 6 settings). Open thread: word gate on top of value embeddings (+0.03 in 2 of 3 settings where the standard gate adds 0).

## Round 6 (mechanism) — why does a switch that sees nothing help? (tags `knob`, `split`, `oinit`)

Gain = default-start no-switch baseline minus arm, Muon rate fixed per setting (8L width 32: 0.01; width 128: 0.01; 4L width 64: 0.02).

**Step 1 — learning is not needed (8L width 32).** Fixed 0.5 volume on the attention output, nothing learned: +0.058. Learned per-channel knob +0.059, frozen random knob +0.059, learned constant gate +0.061, standard gate +0.053. Fixed 0.25: +0.032; fixed 0.75: +0.038.

**Step 2 — the volume is exactly "smaller start + smaller learning rate" of the output matrix.** Muon and Adam ignore gradient size, so y·0.5·W_o trains the same as W_o started at half size with half the rate. Check: half start + half rate = 4.92860, fixed 0.5 volume = 4.9286 (identical).

**Step 3 — split the two parts.**

| Setting | Std switch | Fixed 0.5 volume | Half start only | Half rate only | Best start size (gain) |
|---|---|---|---|---|---|
| 8L width 32 | +0.053 | +0.058 | +0.048 | +0.000 | 0 (+0.062) |
| 4L width 128 | +0.033 | +0.007 | +0.022 | -0.009 | 0.25 (+0.030) |
| 4L width 64 | +0.015 | +0.019 | +0.021 | +0.004 | 0.5 (+0.021) |
| 4L width 64, 250 steps | +0.038 | +0.023 | +0.019 | +0.007 | 0.5 (+0.019) |

Takeaway: a smaller start for the attention output matrix gives 50-100%+ of the switch's gain in all 4 settings; the smaller learning rate gives nothing. The best start size moves by setting (0 to 0.5 of PyTorch default), and the curves are noisy (about 0.02 between neighbouring points).

**Step 4 — switch on top of the best start (8L width 32, zero start).** Standard switch +0.003, constant +0.001, word +0.000: nothing left. At width 128 a zero start is too small (-0.002), so there the switch on top of a zero start was not a fair test.

Open: switch on top of each setting's best start size; matching literature (GPT-2 scaled init, modded-nanogpt zero init, Qiu et al.'s explanation).

## Round 7 (mechanism) — the switch keeps the current word visible early (tags `mech`, `ratio`, `ratio2`, `vis`, `depth`, `stack`)

New logs in `train.py`: `rtrace` = attention write size / word size per step for the first 40% of training; `vis` = per layer input, share of positions whose nearest word in the tied table is the current word (every 10 steps); `o_keep` = how much of the start is still in the final output matrix. New knobs: `--escale` (word ×k in the residual), `--estd` (word table start size), `--minit` (MLP output start), `--oerase K` (remove the output-matrix start linearly over the first K steps), `--ostart eye|orth` (same-size start without randomness), `--selfk K` (attention forced onto its own token, fading out over K steps).

**Step 1 — at the start, attention writes 12× more than the word (8L width 32).** The ratio falls to about 1.4 by step 20. 55-60% of the random start is still in the output matrix after 150 steps.

**Step 2 — which levers help (8L width 32, lr 0.01, base 4.9993).**

| Lever | Gain | Ratio, steps 15-60 | Word visible, steps 10-40 |
|---|---|---|---|
| Output start 0 / 0.1 | +0.076 / +0.074 | 0.16 / 0.18 | 0.43 / 0.48 |
| Word ×3 in residual | +0.075 | 0.36 | 0.53 |
| Remove start over first 30 steps | +0.075 | 0.28 | 0.32 |
| Constant / word / standard switch | +0.074 / +0.075 / +0.066 | 0.51 | 0.30-0.34 |
| Output start 0.5 | +0.061 | 0.55 | 0.27 |
| Remove start over 75 steps | +0.043 | 0.63 | 0.23 |
| Attention forced on own token, 30 steps | +0.043 | 0.86 | 0.19 |
| Same-size identity / rotation start | +0.034 / +0.023 | 1.0 | 0.15-0.18 |
| Half rate on output matrix | +0.013 | 1.08 | 0.17 |
| Word table start ×3 (Adam erases it in a few steps) | +0.008 | 1.09 | 0.12 |
| MLP output start 0 | +0.003 | 1.28 | 0.13 |
| Baseline | 0 | 1.12 | 0.16 |
| Word ×0.5 / output start ×2 | -0.058 / -0.117 | 2.4-2.6 | 0.04-0.06 |

Rank correlation with gain over 26 runs: ratio -0.84, word visibility +0.79. The ratio at step 0 predicts worse (-0.58): changing only the step-0 size (bigger word table start) or only the rate does nothing.

Takeaway: every lever that keeps attention quieter than the word during the first ~40% of training gives the gain; the switch is one of them. At step 20 the baseline's layer-2 input finds the current word 35% of the time; with a small start, the switch or word ×3 it finds it 88-94%.

**Step 3 — other settings (best start, switch, word ×3, start-only, rate-only).**

| Setting | Base | Small start | Const switch | Word ×3 | Word start ×3 | Half rate |
|---|---|---|---|---|---|---|
| 4L width 64 | 4.8187 | +0.021 (0.5) | +0.012 | +0.034 | -0.028 | +0.004 |
| 4L width 128 | 4.7733 | +0.030 (0.25) | +0.036 | +0.014 | +0.007 | -0.009 |
| 4L width 64, 250 steps | 4.6038 | +0.019 (0.5) | +0.027 | +0.009 | -0.007 | +0.007 |

Start-only and rate-only never help (−0.028 to +0.007). Too quiet also hurts: zero start at width 128 −0.002.

**Step 4 — depth (width 32, best rate per arm).** Base: 2L 4.9437, 8L 4.9862, 12L 5.0019 (deeper plain models get worse). Gain of const switch / small start / word ×3: 2L +0.031 / +0.008 / +0.022; 8L +0.061 / +0.063 / +0.062; 12L +0.060 / +0.060 / +0.083. The gain grows with depth.

**Step 5 — do the fixes stack? (gain over base)**

| Setting | Switch | Small start | Word ×3 | Switch + start | Switch + word | Start + word |
|---|---|---|---|---|---|---|
| 2L width 32 | +0.015 | +0.008 | +0.002 | +0.013 | +0.007 | -0.002 |
| 4L width 64 | +0.014 | +0.021 | +0.034 | +0.009 | +0.031 | +0.008 |
| 4L width 128 | +0.033 | +0.030 | +0.014 | -0.004 | +0.003 | +0.023 |
| 8L width 32 | +0.066 | +0.074 | +0.075 | +0.067 | +0.107 | +0.091 |
| 12L width 32 | +0.072 | +0.051 | +0.081 | +0.072 | +0.086 | +0.108 |

Takeaway: switch + small start never beats the better one alone (5 of 5 settings; at width 128 it over-quiets, −0.037 vs the switch). Word ×3 adds +0.016 to +0.04 on top at 8-12 layers only, so it also does something else (it also triples the word's effective learning rate into the residual).

**Step 6 — start ratio in common init recipes at real widths, no training (`notebook/scripts/start_ratio.py`, context 1024).** Attention write / word at step 0: PyTorch default 2.0-2.8 at every width; GPT-2 (0.02, output 0.02/√(2L)) 0.03 at width 64 → 1.46 at 4096; plain 0.02 everywhere 0.23 → 10.1; word ×√d (Gemma-like) or N(0,1) word table ≈ 0.0. Prediction: the switch's gain from this mechanism grows with width under 0.02 init and is near zero in models that scale up the word.

## Round 8 — the switch's gain follows how loud attention starts (tags `width`, `loud`, `length`)

New knob: `--init gpt2` (every matrix N(0, 0.02), attention and MLP output matrices 0.02/√(2L), word table 0.02). Under it attention starts quiet at small width (attention / word at step 0: 0.06 at 8L width 32, vs 12 under PyTorch default).

**Step 1 — same width, only the start loudness changes (GPT-2 init, 8L width 32, Muon 0.01, word lr 0.03).** `--oinit k` multiplies the output start.

| Output start ×k | Attention / word at step 0 | Base | + standard switch | + constant switch |
|---|---|---|---|---|
| 1 (GPT-2 default) | 0.06 | 4.9024 | +0.015 | +0.008 |
| 2 | 0.13 | 4.9203 | +0.041 | |
| 4 | 0.31 | 4.9198 | +0.015 | +0.011 |
| 8 | 0.79 | 4.9421 | +0.051 | |
| 12 | 1.32 | 4.9823 | +0.077 | |
| 20 (≈ PyTorch default) | 2.4 | 5.0922 | +0.158 | +0.146 |
| 60 | 7.5 | 5.3445 | +0.216 | +0.119 |

Takeaway: the switch gives +0.01 on a quiet start and +0.15-0.22 on a loud one. The best model is the quiet start without a switch (4.9024) or with it (4.8875).

**Step 2 — Adam on the matrices (same bed).** Rate 0.001: quiet start base 5.0061, switch -0.005 (ratio in steps 15-60: 0.10); loud start base 5.0690, switch +0.059. Rate 0.003: quiet 4.9814, switch +0.034 (ratio 0.53, Adam lets attention grow loud during training); loud 5.0970, switch +0.138. The gain follows the ratio during training, not the optimizer or rate.

**Step 3 — width under GPT-2 init (2 layers, Muon 0.01, best word lr per width).** Ratio in steps 15-60 grows with width: 0.24, 0.44, 0.83, 1.45 at width 32, 64, 128, 256. Standard switch gain: -0.001, +0.017, +0.025, -0.007; constant +0.001, +0.013, +0.012, +0.013; zero start -0.011, +0.004, +0.022, -0.049. Rises from 0 at width 32, mixed at 256 (noise about 0.02).

**Step 4 — training length (GPT-2 init, 4L width 32).**

| Steps | Harm of loud start (×20) | Std switch, loud | Const switch, loud | Std switch, quiet | Const switch, quiet |
|---|---|---|---|---|---|
| 150 | 0.128 | +0.100 | +0.088 | +0.007 | +0.002 |
| 300 | 0.051 | +0.052 | +0.041 | +0.023 | +0.009 |
| 450 | 0.032 | +0.040 | +0.025 | +0.025 | +0.011 |

Takeaway: the switch has two parts. The start fix (loud minus quiet) is large in short runs and fades with training (0.128 → 0.032 harm). The lasting part, seen on a quiet start, grows to +0.025 by 450 steps, and about half of it needs the switch's input (std − const = +0.005, +0.014, +0.014). Limit: at real training lengths the start fix is probably small; the start ratio itself grows with width under 0.02 init (`notebook/scripts/start_ratio.py`).

## Round 9 — the lasting part of the switch is one volume number per word (tags `length2`, `gshape`, `wvol`, `wvfix`, `wvol-dump`, `scale1`)

New flags: `--gshape elem|head|tok` (gate outputs per token: one per channel, one per head, one in all), `--gsrc wvol` (a lookup table: one learned volume per word per layer, sigmoid of a 1024×1 table started at 0.5, Adam at `--glr`), `--wvwhere mlp` (same table on the MLP output), `--gfreeze 1` with wvol (frozen random table), `--wvfix file.npy` (frozen table from a file), `--dumpwv`, `--dumpg` (save tables / mean gate per word and per position), `rfull` (attention / word ratio every 25 steps over the whole run).

**Step 1 — on a quiet start the lasting part is not volume (GPT-2 init, 4L width 32, 450 steps, base 4.5462).** Standard switch +0.025, constant +0.011, learned scalar +0.007, fixed ×0.5 +0.007. The ratio late in training is not lower with the switch (0.40 vs 0.43 at step 425), so the extra +0.014 is input-dependent. At 2 layers the standard switch's gain grows with length: +0.015, +0.026, +0.044 at 300, 600, 900 steps (constant +0.011, +0.021, 0.000).

**Step 2 — one number per token is enough, and the word sets it.** Same bed: per channel +0.025, per head +0.016, **one per token +0.029**; one per token fed only the word +0.023, only the position +0.013 (= constant). 2L width 32, 800 steps: per channel +0.027, one per token +0.029, constant +0.008.

**Step 3 — a lookup table of one volume per word per layer replaces the switch.** Gain over the no-switch base:

| Setting | Standard switch | Word table | Constant switch |
|---|---|---|---|
| quiet, 4L w32, 450 steps | +0.025 | +0.028 | +0.011 |
| quiet, 2L w32, 800 steps | +0.027 | +0.020 | +0.008 |
| quiet, 2L w64, 450 steps | +0.038 | +0.039 | +0.015 |
| quiet, 2L w128, 250 steps | +0.024 | +0.020 | +0.004 |
| quiet, 8L w32, 250 steps | +0.010 | +0.031 | |
| quiet, 2L w32, context 256 | +0.004 | +0.003 | |
| loud (PyTorch init), 8L w32, 150 steps | +0.066 | +0.091 | +0.074 |
| loud (PyTorch init), 4L w64, 150 steps | +0.014 | +0.026 | |
| **mean of 8** | **+0.026** | **+0.032** | |

Table rate: one sweep at 4L w32 (0.01 / 0.03 / 0.1 → +0.013 / +0.028 / +0.022), 0.03 used everywhere. The table matches or beats the switch in 5 of 8 settings and is within 0.007 in the other 3. Weights: the switch costs d² per layer, the table one number per vocabulary word per layer. On a small output start (loud bed, ×0.1) the table still adds +0.016, while the switch adds -0.008.

**Step 4 — controls (2L w64, 450 steps, base 4.3523, learned table +0.039).**

| Arm | Gain |
|---|---|
| same table on the MLP output | -0.005 |
| frozen random table | -0.014 |
| frozen table copied from a finished learned run | +0.033 |
| frozen table from next-token entropy, volumes 0.1-0.9 | +0.015 |
| same, volumes 0.3-0.7 | +0.014 |
| entropy table shuffled over words | -0.026 |

The gain is specific to attention, needs the right numbers on the right words, and 85% of it is carried by the table's content alone.

**Step 5 — what the table learns (`notebook/scripts/word_volume.py`).** Word-start pieces get a low volume (' con' 0.10, ' rese' 0.12, ' incre' 0.13, ' differe' 0.11). Word-end pieces get a high volume ('ment' 0.93, 'ion' 0.93, 'er' 0.95, 'ally' 0.85). Mean volume: word starts 0.35-0.37, inside-word pieces 0.54-0.61. Rank correlation of volume with the entropy of the next token given the current token: +0.52 (both layers), and +0.41 to +0.47 within each group. A word whose next token it decides alone lets little in from context.

**Step 6 — the standard switch learns the same table (`notebook/scripts/gate_by_word.py`).** The mean of the switch per token, held out (per-word means from half the val set, scored on the other half), is explained by the current word:

| Model | Share explained by the word, per layer |
|---|---|
| 2L w64 quiet | 1.00 (layer 0 sees only the word), 0.98 |
| 4L w32 quiet | 0.99, 0.98, 0.96, 0.91 |
| 8L w32 quiet | 0.97, 0.96, 0.97, 0.94, 0.96, 0.96, 0.96, 0.93 |
| 8L w32 loud | 0.97, 0.95, 0.96, 0.96, 0.98, 0.95, 0.97, 0.95 |
| 2L w128 quiet | 0.98, 0.97 |
| 2L w32 context 256 | 1.00, 0.96 |

Position explains 0.00 everywhere. Rank correlation of the switch's per-word mean with the learned table: +0.65 and +0.76 (2L w64).

Takeaway: the switch's gain has two parts. The start fix (round 8) fades with training. The lasting part is a per-word attention volume. A table of one number per word per layer gives it at a tiny weight cost (mean +0.032 vs +0.026 over 8 settings). Limit: all runs are 2-8 layers, width ≤128, context ≤256, ≤900 steps. The word's share falls slightly in the deepest layer (0.91-0.95), and longer context or bigger models may make the switch more contextual.

**Step 7 — more scale checks (tags `scale2`, `vocab4k`).**
- Word share of the switch vs training length (2L w32, layer 1, held out): 0.96 at 150 steps, 0.99 at 800 steps. The spread of the switch over tokens grows from 0.025 to 0.105. Context 512: 0.98. Longer training makes the switch more word-driven, not less.
- Two-value rule, nothing learned (2L w64, vocab 1024): word-start pieces 0.35, inside-word pieces 0.6 → **+0.032** (learned table +0.039, frozen learned copy +0.033). Reversed (0.6 / 0.35) → -0.032.
- Vocab 4096 (FineWeb-Edu, 2L w64, 450 steps, base 5.4694): word table +0.029, standard switch +0.019, constant +0.018, two-value rule +0.020. The table still leads; the crude word-start rule only matches a constant here.

Running total over 9 settings (8 above + vocab 4096): word table mean +0.032, standard switch +0.025.

Not done: a check on Qiu et al.'s released 1B gated models. Left out of scope: no real-LLM tests; scale evidence comes only from knob series inside 10 s runs.

## Round 10 — a formula for the volume of each word (tag `law`, 69 runs)

**The law.** W(w) = unigram loss − bigram loss of the next token when the current word is w. It measures how much the word alone tells about the next token. Example: ' con' → W high (next piece is nearly fixed), 'ment' → W low.

  logit v(w) = a − b·W(w) − c·[w starts a word]

Fit once on the learned table of the 2-layer width-64 run: a = 0.78, b = 0.30, c = 0.56 ("law ×1"). "Law ×2" doubles b and c (a kept). The same frozen table goes into every layer of every setting; the gate has no learned weights.

**Step 1 — volume is a property of the word (`notebook/scripts/volume_law.py`).** Layer-mean tables from 5 quiet-start settings agree at rank 0.81-0.88 (loud 8-layer run: 0.52-0.60). Over 837 words seen ≥ 200 times, W is the strongest single correlate (rank −0.46 to −0.82 per layer). Next-token entropy (+0.12 to +0.60) and the word's own surprisal (−0.30 to −0.60) are weaker.

**Step 2 — fit vs ceiling (`notebook/scripts/volume_fit.py`, 5-fold held-out words).**

| Table | Tree ceiling R² | W alone | W + start | W + surprisal + start |
|---|---|---|---|---|
| L2 w64 | 0.74 | 0.58 | 0.68 | 0.68 |
| L2 w128 | 0.70 | 0.54 | 0.62 | 0.61 |
| L2 w32 800 steps | 0.68 | 0.52 | 0.58 | 0.58 |
| L4 w32 | 0.69 | 0.48 | 0.54 | 0.54 |
| L8 w32 | 0.72 | 0.51 | 0.55 | 0.55 |
| L8 loud | 0.39 | 0.32 | 0.32 | 0.32 |

Volume falls steadily with W: 0.65 → 0.27 across W octiles (L2 w64). Surprisal adds nothing once W and the start flag are in. The model's own context gain (bigram loss − model loss) is small (mean 0.04 nats) and weaker than W (`notebook/scripts/context_law.py`, `--dumpce`).

**Step 3 — the frozen law table vs learning (gain over no gate).**

| Setting | Standard switch | Learned table | Law ×1 | Law ×2 |
|---|---|---|---|---|
| L2 w64 450 | +0.038 | +0.039 | +0.041 | +0.036 |
| L4 w32 450 | +0.025 | +0.028 | +0.018 | +0.022 |
| L2 w32 800 | +0.027 | +0.020 | +0.024 | +0.031 |
| L2 w128 250 | +0.024 | +0.020 | +0.026 | +0.022 |
| L8 w32 quiet 250 | +0.010 | +0.031 | +0.041 | +0.065 |
| L8 w32 loud 150 | +0.066 | +0.091 | +0.084 | +0.082 |
| L4 w64 loud 150 | +0.014 | +0.026 | +0.027 | +0.030 |
| context 256 | +0.004 | +0.003 | +0.005 | +0.018 |
| vocab 4096 (zero-shot) | +0.019 | +0.029 | +0.030 | +0.032 |
| **mean** | **+0.025** | **+0.032** | **+0.033** | **+0.038** |

Law ×2 beats the standard switch in 8 of 9 settings, with zero gate weights. At vocab 4096 the law uses coefficients fit at vocab 1024 and only the new vocabulary's counts.

**Step 4 — controls (same mean volume as law ×2).**

| Setting | Constant | W only | Start only | Law ×2 | Law ×2, words shuffled |
|---|---|---|---|---|---|
| L8 w32 quiet | +0.014 | +0.060 | +0.039 | +0.065 | |
| vocab 4096 | +0.005 | +0.028 | +0.028 | +0.032 | −0.039 |

The gain comes from which word gets which volume. W carries most of it at 8 layers; at vocab 4096 W and the start flag overlap.

**Step 5 — contrast, depth, length.**
- Contrast at L8 quiet: ×1 +0.041, ×2 +0.065, ×3 +0.068, ×4 +0.058. At L2 w64: ×1-×4 all +0.037 to +0.048 (per-layer fit).
- Depth (w32, 250 steps): the law's lead grows with depth.

| Layers | Switch | Learned table | Law ×2 |
|---|---|---|---|
| 2 | −0.002 | +0.002 | +0.010 |
| 4 | +0.018 | +0.017 | +0.048 |
| 6 | +0.005 | +0.013 | +0.031 |
| 8 | +0.010 | +0.031 | +0.065 |

- Length (L4 w32): the law is a head start and learning catches up.

| Steps | Switch | Learned table | Law ×2 |
|---|---|---|---|
| 150 | +0.007 | +0.010 | +0.019 |
| 250 | +0.018 | +0.017 | +0.048 |
| 350 | +0.032 | +0.035 | +0.040 |
| 450 | +0.025 | +0.028 | +0.022 |

- Starting a learnable table at the law (`--wvtrain 1`): L8 quiet +0.072, L2 w64 +0.035, L4 450 +0.027, L2 800 +0.034. It never falls behind learning from zero and keeps the early lead.

**Step 6 — the standard switch follows the same law.** The rank correlation between the switch's per-word mean and W is −0.4 to −0.7 in early layers, and it builds with training: −0.06 at 150 steps → −0.65 at 800 (2 layers). The last 2 layers of 8-layer models flip sign (+0.16 to +0.44).

Takeaway: the gate learns to quiet attention after words that already predict the next token. Computing that volume from bigram counts gives the gate's whole gain from step 0, beats the learned gate early and in deep models, and transfers to a new vocabulary.

Run-time note: the 8-layer and vocab-4096 runs took 10.3-11.6 s.

## Round 11 — why, how and when the law helps (tag `why`, 52 runs)

Setting for the "why" probes: 8 layers, width 32, 250 steps, GPT-2 start (L8 quiet). Gain = no-gate base loss − arm loss.

**Step 1 — which words gain (`notebook/scripts/why_gain.py`, `--dumpce`).** Gain per token by W octile of the current word (W low = the word says little about the next token, W high = it nearly gives it away).

| W octile | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| median W (nats) | 0.38 | 0.78 | 1.05 | 1.37 | 1.84 | 2.43 | 3.41 | 4.60 |
| standard switch | −0.020 | +0.014 | +0.007 | +0.012 | +0.020 | +0.019 | −0.022 | +0.042 |
| learned table | +0.011 | +0.036 | +0.025 | +0.035 | +0.058 | +0.023 | −0.012 | +0.091 |
| law ×2 (frozen) | +0.037 | +0.090 | +0.067 | +0.043 | +0.080 | +0.046 | +0.058 | +0.144 |

The law gains in every octile, most per token at the highest-W words (+0.144). Inside-word pieces gain more than word starts (+0.076 vs +0.047 per token).

**Step 2 — where in depth the prediction forms (`notebook/scripts/why_lens.py`, `--dumpvis`).** Next-token loss read from the residual through the tied word table at each layer input, gain over base:

| Words | Arm | in 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|---|---|
| high W | switch | +0.18 | −0.94 | −0.64 | −0.27 | −0.05 | 0.00 | +0.02 | +0.02 | +0.04 |
| high W | learned | +0.30 | −0.58 | −0.48 | −0.12 | −0.05 | +0.01 | +0.06 | +0.04 | +0.05 |
| high W | law ×2 | +0.74 | −0.07 | +0.32 | +0.30 | +0.24 | +0.13 | +0.06 | +0.07 | +0.10 |
| low W | law ×2 | +0.03 | −0.73 | −0.98 | −0.89 | −0.38 | −0.19 | −0.12 | +0.08 | +0.11 |

With the law, words that predict the next token have their prediction ready by layer 2 and keep it, and the word table itself already points to the next token (+0.74 at the input). Words that say little have a worse readout in the middle layers (attention is still gathering context) and a better one at the end. The learned table and the switch do the second part but not the first. Word visibility (is the residual still the current word?) falls faster for high-W words under the law (0.35 vs 0.66 at layer 2), because the residual has turned into the next word.

**Step 3 — the trained model uses the gating at test time (`--wvtest`).** Swap the volume table after training, same weights:

| Trained with | Test with law ×2 | constant (same mean) | shuffled law | all open |
|---|---|---|---|---|
| law ×2 | 4.681 | 5.067 | 5.370 | 5.803 |
| constant | 4.738 | 4.732 | 4.751 | 4.932 |

The law-trained model loses 0.39 nats without its per-word volumes. The weights are built around the split, not just trained faster.

**Step 4 — how: add the law as a fixed offset to the standard gate (`--wvbias`).** Gate = sigmoid(standard gate input + logit v(w)), no new weights.

| Setting | Standard switch | Frozen law ×2 | Switch + law ×2 offset | Switch + constant offset | Switch + shuffled offset | Switch + exp(−W) offset |
|---|---|---|---|---|---|---|
| L2 w64 450 | +0.038 | +0.036 | +0.054 | +0.032 | +0.013 | +0.044 |
| L4 w32 450 | +0.025 | +0.022 | +0.042 | +0.036 | +0.018 | +0.046 |
| L2 w32 800 | +0.027 | +0.031 | +0.048 | +0.013 | | +0.028 |
| L2 w128 250 | +0.024 | +0.022 | +0.051 | +0.019 | | +0.008 |
| L8 w32 quiet 250 | +0.010 | +0.065 | +0.073 | +0.034 | +0.020 | +0.075 |
| L8 w32 loud 150 | +0.066 | +0.082 | +0.091 | +0.052 | | +0.091 |
| L4 w64 loud 150 | +0.014 | +0.030 | +0.028 | | | +0.033 |
| context 256 | +0.004 | +0.018 | +0.012 | | | +0.015 |
| vocab 4096 | +0.019 | +0.032 | +0.043 | +0.022 | | +0.040 |
| **mean** | **+0.025** | **+0.038** | **+0.049** | | | **+0.042** |

The offset beats the plain switch in 9 of 9 settings and does not fade with length (L4 450: +0.042 vs frozen law +0.022). The per-word part (law offset − constant offset) is +0.028 on average over 7 settings (+0.006 to +0.039). Shuffling the words makes it worse than a constant (law − shuffled +0.024 to +0.053). Law ×3 offset at L8 quiet: +0.075.

**Step 5 — a formula with no fitted constants: v(w) = exp(−W(w)).** That is bigram perplexity after the word divided by unigram perplexity: the share of next-token uncertainty the word leaves. Rank 0.88 with the fitted law; token mean 0.27 (law ×2 0.37). As an offset it gives mean +0.042 over 9 settings (beats the switch in 8 of 9; weak at width 128, +0.008) and ties law ×2 in the 4 settings where both ran (+0.051 vs +0.053). The other candidate, bigram loss / unigram loss (mean 0.73), gives +0.032 to +0.047.

**Step 6 — when: depth and steps saved.**

| Layers (w32, 250) | Switch | Switch + law offset | Switch + constant offset | Per-word part |
|---|---|---|---|---|
| 2 | −0.002 | +0.017 | −0.003 | +0.020 |
| 4 | +0.018 | +0.057 | +0.023 | +0.034 |
| 6 | +0.005 | +0.038 | +0.010 | +0.028 |
| 8 | +0.010 | +0.073 | +0.034 | +0.039 |

Steps for the no-gate base to reach the offset run's loss (L2 w32, interpolated from base runs at 250-800 steps): 250 → 271, 300 → 342, 400 → 454, 600 → 728 (1.08×, 1.14×, 1.13×, 1.21×). The saving holds or grows with length.

Takeaway: the law splits the work by word. After a word that predicts the next token, attention is turned down and the prediction is made from the word in the first two layers; after a word that says little, attention is turned up and the prediction is made late from context. The trained network depends on this split (−0.39 nats without it). The cheapest way to use it is a fixed per-word offset, logit exp(−W), added to the standard gate: no fitted constants, no new weights, +0.042 mean vs +0.025 for the gate alone, about 13-21% fewer steps, and no fade up to 800 steps.

Run-time note: the 8-layer and vocab-4096 runs took 10.1-12.1 s.

## Round 12 — gaps from the paper check: value embeddings, width, random formula search (tags `ve12`, `width12`, `rs12`, 53 runs)

Offset = fixed per-word logit added to the standard gate (`--wvbias`), as in round 11.

**Step 1 — on top of value embeddings (gain over value embeddings with no gate).**

| Setting | + standard switch | + switch + law ×2 offset | + switch + constant offset | Per-word part |
|---|---|---|---|---|
| L8 w32 quiet 250 | +0.005 | +0.066 | +0.010 | +0.057 |
| L4 w32 450 | +0.009 | +0.050 | +0.018 | +0.031 |
| L2 w64 450 | +0.042 | +0.051 | +0.024 | +0.027 |

Value embeddings do not absorb the law. The standard switch adds little on top of them (as in round 5); the law offset adds +0.050 to +0.066.

**Step 2 — width (4 layers, 200 steps, gain over no gate).**

| Width | Switch | Switch + law ×2 offset | Switch + constant offset | Per-word part |
|---|---|---|---|---|
| 32 | +0.006 | +0.029 | +0.011 | +0.018 |
| 64 | +0.030 | +0.052 | +0.023 | +0.029 |
| 128 | +0.012 | +0.045 | +0.017 | +0.028 |

The per-word part holds from width 32 to 128. Width 256 is over 10 s per run and was not run.

**Step 3 — random search over 23 offset formulas** (`notebook/scripts/rs_tables.py`): v = exp(−k · stat) · s^[word start], k ∈ {0.5-2}, s ∈ {0.5-1.5}, layers all / first half / all but last; stat = W (bigram), W3 (unigram − trigram loss), Wn (unigram loss − next-token entropy), W / unigram loss. L4 w32 250 (law ×2 offset there: +0.057).

| Statistic | Configs | Gain range | Mean gain |
|---|---|---|---|
| W (word alone, bigram) | 5 | +0.044 to +0.058 | +0.053 |
| W / unigram loss | 7 | +0.034 to +0.058 | +0.047 |
| Wn (entropy form) | 6 | +0.025 to +0.052 | +0.037 |
| W3 (word + previous word, trigram) | 5 | +0.022 to +0.039 | +0.032 |

At 6 layers: the 3 W configs give +0.038 to +0.041, the 3 W3 configs +0.020 to +0.023. Within W, k from 0.5 to 2 and the start factor change the gain by less than 0.015: the formula needs no tuning. No random formula beat law ×2.

Takeaway: the volume must come from what the current word alone says about the next token. Adding the previous word (trigram) halves the gain, as the mechanism predicts: when the previous word helps, attention is needed to fetch it, so attention should not be muted. The law survives value embeddings and holds across width 32-128.

**Literature check (2026-11-29, 5 extended web searches).** No paper sets an attention gate or attention volume from n-gram counts. Closest: Engram (DeepSeek, arXiv 2601.07372) adds hashed n-gram memory to the residual with a context gate; COUNT (arXiv 2610.20456) uses a frozen n-gram table; Nguyen 2024 (arXiv 2407.12034) shows full context pulls predictions away from bigram rules, which fits our mechanism; Qiu et al. 2025 and value-state gated attention (arXiv 2510.09017) learn their gates. Details in CARD.md.

Run-time note: the 8-layer value-embedding runs took 10.6-13.5 s and width-128 runs 11.1-12.5 s.

## Round 13 — scale series, a table from training text only, and the paper (tags `scale13`, `pf13`, `pf13b`, `pf13c`, 48 runs)

Offset = standard gate + fixed logit of v(w) added inside the sigmoid (`--wvbias`). Gain = no-gate base − arm.

**Step 1 — exponent (`scale13`, W from val text, `runs/pf_expW2*.npy`).** v = exp(−W/2) gives +0.037, +0.027, +0.042, +0.039, +0.068, +0.096, +0.027, +0.019, +0.049 in the 9 settings (mean +0.045; exp(−W) mean +0.042). exp(−W/2) never trails the gate by more than 0.001; exp(−W) trails it at width 128 (+0.008 vs +0.024). Steps (L2 w32): 250 → 4.7601, 300 → 4.706, 400 → 4.5954, 600 → 4.4852.

**Correction — leak.** `word_stats.py` measures W on `val.bin`, the evaluation text. New `notebook/scripts/pf_tables.py` builds W from the training split only (counts on the first 90%, losses on the last 10%). First version gave words seen < 5 times W = 0 (`pf13`, mean +0.040); final version gives them the mean W (`pf13b`, `runs/trW_k05.npy`, `runs/trW4k_k05.npy`).

| Setting | Gate | exp(−W/2), val W | train W, rare = 0 | **train W, rare = mean (paper)** |
|---|---|---|---|---|
| L2 w64 450 | +0.038 | +0.037 | +0.028 | +0.034 |
| L4 w32 450 | +0.025 | +0.027 | +0.020 | +0.033 |
| L2 w32 800 | +0.027 | +0.042 | +0.041 | +0.039 |
| L2 w128 250 | +0.024 | +0.039 | +0.031 | +0.031 |
| L8 w32 quiet 250 | +0.010 | +0.068 | +0.064 | +0.068 |
| L8 w32 loud 150 | +0.066 | +0.096 | +0.086 | +0.088 |
| L4 w64 loud 150 | +0.014 | +0.027 | +0.021 | +0.009 |
| context 256 | +0.004 | +0.019 | +0.016 | +0.011 |
| vocab 4096 | +0.019 | +0.049 | +0.054 | +0.054 |
| **mean** | **+0.025** | **+0.045** | **+0.040** | **+0.041** |

Rare-word handling alone moved single results by up to 0.011 (L4 w64 loud), so the run-to-run noise level is about 0.01.

**Step 2 — train-only table, steps, depth, value embeddings (`pf13c`).**
- Steps (L2 w32), offset vs switch: 250 4.7704 vs 4.7715, 300 4.7181 vs 4.7135, 400 4.6105 vs 4.6081, 600 4.4843 vs 4.4992, 800 4.3980 vs 4.4099. Tie up to 400 steps, lead 0.015 and 0.012 at 600 and 800.
- Depth (w32, 250 steps), gain: 2L −0.001, 4L +0.040, 6L +0.025, 8L +0.068; lead over the switch +0.001, +0.022, +0.020, +0.058.
- On top of value embeddings (gain over VE, no gate): L8 +0.051 (switch +0.005), L4 450 +0.020 (switch +0.009), L2 w64 +0.040 (switch +0.042).

**Correction — run.** The first context-256 run used B=16 (4× the tokens, +0.275, 28.7 s); it was deleted from results.jsonl and rerun with B=4.

**Paper.** `paper-conf/main.tex` → `PAPER.pdf` (ICML two-column, 7 pages, 4 figures from `notebook/scripts/make_figs.py`). Title: "When One Word Is Enough to Predict the Next Word, Turning Attention Down Lowers the Loss". Headline: train-only exp(−W/2) offset, mean +0.041 vs +0.025 over 9 settings (60k-558k parameters), lead grows with depth to +0.058 at 8 layers. All numbers in the text were checked against this file and results.jsonl.

Takeaway: with W counted on training text only, the offset keeps most of its gain (+0.041 vs +0.045 with val-measured W) and the depth trend holds. Limits: every model < 1M parameters and < 1M tokens; the exponent 1/2 was picked from 2 tried values; leads under 0.01 are not ordered.

Run-time note: 6.3-13.2 s per run.
