# M4 · RNA-FM fine-tuning — live handoff

Last update: **2026-12-20 00:20 EET**. Written so another agent can continue without
re-deriving anything. Read this top to bottom before touching Colab.

## 0. BLOCKER as of 00:20 — the Colab channel is dead, the GPU work is not

**`mcp__colab__run_code_cell` no longer executes anything.** A cell containing nothing but
`print("ping")` hung for the full 1800 s MCP silence limit and was aborted; so did a
filesystem-listing cell before it. `get_cells` afterwards shows `execution_count: null` and
empty outputs, i.e. **the cell never ran** — this is not the "kernel is still computing, we
only lost the channel" case the coordinator warned about. The runtime behind notebook
`ires-m4-rnafm` is disconnected.

Two attempts cost 60 minutes of wall clock (23:13 and 23:45). **Do not retry blindly** —
each failed attempt costs another 30 minutes. A human must first reopen
<https://colab.research.google.com/> on **account A** (`m0982110323@gmail.com`), reconnect
the `ires-m4-rnafm` runtime to an A100, and confirm it is alive; only then is
`open_colab_browser_connection` followed by a one-line `print` cell worth spending.

**Nothing trained is lost.** Every checkpoint and every per-fold OOF slice for seed 42 is in
Drive (section 3), and both assembled OOF matrices are already in `artifacts/` and already
independently validated. What is blocked is (a) downloading the ten `model.pt` files and
(b) running seeds 43/44.

## 1. What is done and verified

Independently re-run through `src/check_oof.py --all` at 23:55, numbers confirmed:

| file | protocol | verdict | total |
|---|---|---|---:|
| `artifacts/oof_rnafm_v2_cluster.npy` | cluster | **PASS** | **28.63** |
| `artifacts/oof_rnafm_v2_family.npy` | family | WARN | **17.37** |
| `artifacts/oof_rnafm_cluster.npy` (v1) | cluster | WARN | 19.80 |
| `artifacts/oof_rnafm_family.npy` (v1) | family | **FAIL** | 1.87 |

**v1 is dead — do not put it in any ensemble.** v2 is the branch.

v2 per-cell rho among actives: cluster `mtubes +0.747 / tcell +0.746 / hepa +0.476`;
fold spread 1.1 points. Family protocol `B1 5.73, B2 3.16, B3 0.00, B4 8.47`.

**Why this branch is worth its place, and it is not its own score.** 28.63 cluster does not
beat branch A (35.84) or M0. What it has is **retention across the family split: 61 %
against branch A's 53 %**, and `B2 3.16` against branch A's `2.83` — the only thing in the
project that scores *higher* on block 2 under the strict protocol than under nothing. That
is the property everything else lacks.

**Seeds: only 42 exists.** Rule 6 (mean ± std) is **not** satisfied for this branch. Seeds
43 and 44 are the top of the queue the moment the GPU is reachable; ~70 min for both.

## 2. The blend claim, and exactly how to recheck it

Reproduced from the files in `artifacts/` at 00:10 by
**`.venv/bin/python work/ft/blend_check.py`** — the script is the formula, read it rather
than this paragraph if they disagree.

Base is **branch A's 5-seed mean**, `nanmean` over `artifacts/oof_<protocol>_seed{42..46}.npy`
— *not* seed 42 alone; seed 42 alone gives 35.52 / 18.09 and the gain will not match.
Per column `c`, over rows finite in both:

```
z_A  = (A - mean(A)) / std(A)
z_M4 = (M4 - mean(M4)) / std(M4)
blend = ((1-w)*z_A + w*z_M4) * std(A) + mean(A)      # back onto branch A's own scale
```

Scale-matching in z-space is required because the two matrices have very different spreads;
mapping back onto A's location and scale keeps block 3 undisturbed (blocks 1/2/4 are
rank-based and indifferent to that last affine step). NaNs stay where A has them.

| protocol | w=0 (base) | 0.10 | 0.20 | 0.30 | **0.40** | 0.50 | 1.0 (M4 alone) |
|---|---:|---:|---:|---:|---:|---:|---:|
| cluster | 35.84 | 35.78 | 35.59 | 35.22 | 34.73 | 34.10 | 28.60 |
| family | 19.05 | 19.73 | 20.27 | 20.66 | **20.83** | 20.66 | 17.40 |

**family w = 0.40 → 20.83, +1.78 over branch A's 19.05** (B1 5.68→6.73, B2 2.83→2.95,
B4 10.55→11.15). The optimum is flat between w = 0.3 and w = 0.5, so the exact w does not
matter much.

**Correction to the earlier claim in this file.** The previous version said the cluster
blend was free (`w=0.10 → 36.46` against a 36.45 base). Against **branch A's 5-seed mean**
it is not free: 35.84 → 35.78, a loss of 0.06. The 36.45 base was M0's, and I cannot
reproduce it from any file in `artifacts/`. **Honest statement: the blend helps on the
family protocol and does nothing or slightly hurts on the cluster protocol.** Whoever owns
the ensemble should decide on the family number, which is the one that means anything.

## 3. Where the weights are — Drive file IDs, account A

Drive root: `My Drive/WinOmics_M4_v2/`, folder id `194nATRZZd56VnpyAAq07tI4Z7dP6EYMR`,
owner `m0982110323@gmail.com` (**account A** — account B belongs to the partner agent).
Each fold folder holds `model.pt` (138,280,143 bytes, identical size for all ten),
`oof.npy` and `done.json`; `done.json` is written last and is what the resume logic reads.

| fold | folder id | `model.pt` file id |
|---|---|---|
| `cluster_s42_f0` | `19pPbUADhdkERRKI4Zo3iKhkLL1fu5Vbd` | `13T8odf9J-MZTE0X_Y4hd5LIFfJQIqQmz` |
| `cluster_s42_f1` | `11Xe2Ix-TqREHlp0pGe2I9OpnATbQdZl0` | `1DEiO0OA9CWD2xfeEbN9iIxUfwbkTqVdf` |
| `cluster_s42_f2` | `1mw_MG2s7GDzVY9TscT9bPxALc_4cimb7` | `1iFGGbEfQRGvIBXtjWSTj16LOFoE2hi1g` |
| `cluster_s42_f3` | `1ght5wmfvZMLaN8adnoeuIJrHdMbmALCG` | `1Vro0NVhkRQqT1AheUGVrH5BaZgPccNfc` |
| `cluster_s42_f4` | `11tFb8QUv8WnrJqGPewr3ZVGiJO_L_7oV` | `1ZA1kpp_9jsr14EKNPO1qDLq8-YagoQRf` |
| `family_s42_f0` | `1BqKi02FwJ3Fop870VT-pm1WRrTvF4OSw` | `12kftvKQYBCOZIW6hpnKawt9UBHICOPIi` |
| `family_s42_f1` | `1xukfs_fRfIXZjf1HsnZVwADmHqwNNEz_` | `1aNbfOrIsfauOyrqyxPGqrT0TThrXbh-l` |
| `family_s42_f2` | `1lsb7cAgC_HqudyXDlTj54W0CFzLYHT07` | `1RSi4zzc5KkeHE4eaAiX9K9q_NoB7J6hP` |
| `family_s42_f3` | `1q-n2O8iMRJ8jHzMxMODyX4ytYVFnmKeW` | `1yKKDkaAgqGwImw5pj-Xs4RH2dOCwsTxl` |
| `family_s42_f4` | `1g7FSKdC1cJ0cBX6PDrPFcvtaSmES5PT_` | `1iCzEvwDS9ULDSS2KupmKWLGQFKPSJzXs` |

Other roots: `WinOmics_M4` (`1aOt3QmbxIsdO7goF9hidhCECEgDoTwUe`) is **v1, discard**;
`WinOmics_M4_v3` (`1A4sUYdAwROIS-BYUow42TOtgHKr6fehm`) is an empty scaffold, see §7.

**The `model.pt` files are NOT on local disk and cannot be fetched through this session.**
138 MB each, 1.38 GB total; the Drive MCP connector only returns content base64 through the
model's context, which is impossible at this size, and there are no Drive credentials on the
local machine. They need either a live Colab runtime (`cp` to `/content`, then down the
MCP channel) or a human with the browser open. `work/ft/checkpoints/<fold>/` currently holds
`oof.npy` and `done.json` only, which is why assembly worked and inference does not.

**Consequence, stated plainly: without those ten files this branch cannot enter
`predict.py`.** The OOF matrices are enough to decide whether to use the branch and to fit
a blend weight; they are not enough to score an unseen sequence.

## 4. Hyperparameters of record (v2), and why

`work/ft/train_v2.py`, which is the authority; this is the summary.

- **Full fine-tuning, partial unfreeze** — not LoRA. Embeddings and the bottom 8 of 12
  layers frozen; top 4 layers trained at `lr 3e-5`, head at `lr 5e-4`, cosine schedule with
  10 % warmup, 12 epochs, batch 8. Memory was never the constraint (A100 40 GB, RNA-FM is
  ~100 M params); the reason to freeze the bottom is 1,348 training sequences per fold and
  catastrophic forgetting, not VRAM.
- **Learnable ScalarMix over all 13 hidden states**, initialised toward the mid-late third.
  v1's last-layer mean pooling was one of the two things that broke it.
- **Pooling:** `[mean, max, attention, 5'-100 nt, 3'-100 nt]` concatenated with `log(length)`
  and GC content. Masked, because lengths run 300–1000 nt and padding to the maximum is not
  acceptable.
- **Loss:** per-cell *standardized* SmoothL1 + active-detection BCE + in-batch Pearson, per
  cell and across the pairwise differences `Δ_ij`. Standardizing per cell is what stopped
  hepa (and with it B2 and B4) from being drowned by the raw-MSE scale, which is the other
  thing that broke v1.
- **Checkpoint selection and early stopping on validation `B1+B2+B4`, never on MSE.**
- Cost: ~4.5 min per fold on the A100, ~45 min for all ten folds of one seed.

## 5. The 1024-token question — checked by hand, and it is fine, but only just

`RnaFmConfig.max_position_embeddings = **1026**`, not 1024. The longest sequence in the
training set is 1000 nt and tokenizes to **1002 tokens** (1000 + BOS + EOS), so the margin
is **24 positions**. Nothing is truncated, and no truncation happened silently — I printed
the tokenized length distribution and the config value rather than trusting the 1024 figure
in the architecture note.

This is still a real limitation for the **benchmark**, not for training: a benchmark
sequence longer than 1024 nt would be silently truncated by the tokenizer's default. The
brief says the benchmark is the same experiment (300–1000 nt), so the risk is low, but any
inference path built on this branch must assert the tokenized length rather than assume it.

## 6. Reproducing from a cold runtime

1. Data: the team's fork is **public** and already contains both inputs, so there is no need
   for the gzip+base64 cell-splitting the brief describes, and nothing is placed on any new
   host. In Colab:
   `!git clone --depth 1 https://github.com/MartyniukAleksei/KSEWinOmicsHackathon2026.git`
   Verify before using — these are the sha256 of the local files, and the git blob ids match
   `origin/main` exactly:
   - `Data/WinOmicsHack_YP_IRES_train.tsv` sha256
     `5eb21485d838469c171593ea2926b6aba85deff09c39d3cbe6f76fc9e8cd4884`, blob `600b0e37`
   - `artifacts/folds.npz` sha256
     `935a487c28b38603493f1576907ad17e3b7364c0a81795eee819aaeaf46b138f`, blob `4f531fa8`
2. Deps: `pip install -q multimolecule` (pulls `transformers`; torch is preinstalled).
   See §8 on the licence before this ships.
3. Mount Drive, point `M4_V2_OUT=/content/drive/MyDrive/WinOmics_M4_v2`, upload
   `work/ft/train_v2.py`, and launch **in the background** —
   `nohup python train_v2.py --seed 43 > /content/ft43.log 2>&1 &` — then poll with a cheap
   `!tail -40 /content/ft43.log` cell. Never put training in a synchronous cell: the MCP
   silence limit is 1800 s and a seed takes ~45 min.
4. Resume is automatic: a fold whose folder has `done.json` is skipped. Interrupted folds
   restart from the beginning of that fold, not from the beginning of the run.
5. Assemble: copy the fold folders into `work/ft/checkpoints/`, then
   `.venv/bin/python work/ft/assemble.py --checkpoint-dir work/ft/checkpoints --seeds 42 43 44`
   which writes `artifacts/oof_rnafm_<protocol>.npy` and refuses to write a matrix with a
   missing or mismatched fold.
6. Validate: `.venv/bin/python src/check_oof.py artifacts/oof_rnafm_v2_family.npy`.

## 7. What did not work — do not spend GPU time rediscovering these

- **v1 (19.80 / 1.87 FAIL).** Last-layer mean pooling; raw unstandardized MSE, which let the
  two rare cell types be ignored; the whole backbone unfrozen with no warmup for 4 epochs;
  early stopping on MSE. Family rho went *negative* on mtubes (−0.455) and tcell (−0.323).
  Every one of the four fixes in §4 is a response to this run.
- **Frozen RNA-FM embeddings + GBDT heads** (lane S4's M-C step): `oof_s4_midlate_*` scores
  24.63 cluster / 13.13 family, and `oof_s4_A_midlate_*` (added to branch A's features)
  35.17 / 19.64. Fine-tuning beats frozen embeddings alone by +4.00 cluster, which is the
  answer to the "frozen vs fine-tune" dispute in the architecture note — but note that
  *adding frozen embeddings to branch A* (19.64 family) is cheap and nearly as good as the
  blend, on CPU, with no AGPL dependency.
- **v3 was started and abandoned.** `work/ft/train_v3.py` exists and is untested: an
  active-enriched batch sampler, an explicit active-only Pearson loss, 16 epochs, and saved
  trunk embeddings for downstream stacking. It was parked in favour of the coordinator's
  ordering (weights first, then seeds 43/44) and then the channel died. **Do not launch v3
  before seeds 43/44 of v2** — a one-seed v2 that cannot be reported under rule 6 is a worse
  problem than a possible further gain, and the architecture freeze is 03:30.

## 8. Licence — flagged, not decided

`multimolecule`, which provides the RNA-FM weights and tokenizer, is **AGPL-3.0**, and that
is viral onto this repository if the branch ships inside `predict.py`. This is a team
decision and it is not mine to make. It needs to be made **before** the branch is wired in,
not after. The alternative is a permissive backbone, which at this hour means not using this
branch at all.

## 9. Next concrete action

A human reconnects the `ires-m4-rnafm` runtime on account A and confirms it is alive. Then,
in this order: (1) `cp` the ten `model.pt` files out of Drive and down to `work/ft/` before
starting anything new, because without them the branch cannot reach inference however good
the OOF looks; (2) launch seed 43 in the background, poll the log, assemble, update this
file; (3) seed 44 if the clock allows — freeze is 04:00 and each seed is ~45 min, so the
last safe launch is about 03:00. If the runtime cannot be revived, the branch ships as a
measured OOF result and a documented blend weight, with no weights and therefore no place in
`predict.py` — say so plainly rather than leaving the ensemble owner to discover it.
