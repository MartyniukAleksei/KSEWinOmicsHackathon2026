# M4 · Fine-tuning RNA-FM on our 1686 sequences

Snapshot, 20.12.2026 00:30 EET. Lane M4 (S4's GPU step), Colab A100-SXM4-40GB, account A,
notebook `ires-m4-rnafm`. Live handoff state, Drive file ids and reproduction commands are
in [`work/ft/STATE.md`](../../work/ft/STATE.md); this file is what the team should not have
to rediscover.

## The answer in four lines

Fine-tuning RNA-FM works, and it works in the place where nothing else of ours does: under
the **family-disjoint** protocol. It does not beat branch A on its own, on either protocol.
Blended into branch A it is worth **+1.78 points on the family protocol** and **nothing on
the cluster protocol**. One seed only, so it is not yet reportable under rule 6.

| | cluster | family | retention |
|---|---:|---:|---:|
| branch A (5-seed mean) | 35.84 | 19.05 | 53 % |
| **M4 v2, fine-tuned RNA-FM** (seed 42) | **28.63** | **17.37** | **61 %** |
| branch A + M4, z-matched, `w = 0.40` | 34.73 | **20.83** | — |
| branch A + M4, z-matched, `w = 0.10` | 35.78 | 19.73 | — |

M4 v2 also scores **B2 3.16 under the family protocol against branch A's 2.83** — it is the
only artefact in the project whose block 2 does not collapse when homology is removed.
Block 2 is the ρ-on-actives axis that drives 33 of the 75 points, so this is the number that
makes the branch interesting, not the 28.63.

Validated independently with `src/check_oof.py`: `oof_rnafm_v2_cluster.npy` **28.63 PASS**,
`oof_rnafm_v2_family.npy` **17.37 WARN**.

## The 1024-token limit: checked by hand, and it is not the problem we expected

The architecture note warns that RNA-FM's position limit is 1024 while our sequences run to
1000 nt, with BOS/EOS eating into the margin, and that truncation would be **silent**.

Measured directly rather than assumed: `RnaFmConfig.max_position_embeddings = **1026**`.
The longest training sequence is 1000 nt and tokenizes to **1002 tokens** (1000 + BOS +
EOS). Margin: **24 positions**. Nothing is truncated anywhere in the training set.

The caveat that survives: this is fine for *training*, and the benchmark is stated to be the
same experiment at 300–1000 nt, but a sequence over 1024 nt at inference would be truncated
by the tokenizer's default with no warning. Any inference path on this branch must assert
the tokenized length rather than trust it.

## What made the difference between a dead run and a live one

v1 scored **19.80 cluster / 1.87 family (FAIL)** — family ρ went *negative* on two of three
cell types (mtubes −0.455, tcell −0.323). v2 scores 28.63 / 17.37. Same backbone, same data,
same folds, same GPU. Four changes, all of them cheap, and the gap between them is 15.5
points on the strict protocol:

1. **Learnable ScalarMix over all 13 hidden states** instead of last-layer mean pooling.
   The last layer of a masked-LM is specialised for token reconstruction; the mid-late
   third carries the usable representation. (Our own frozen-embedding runs said the same:
   `oof_s4_midlate_*` 24.63 beats `oof_s4_last_*` 21.37.)
2. **Per-cell standardized SmoothL1** instead of raw MSE. Raw MSE lets the cell type with
   the widest target scale dominate the gradient; hepa, block 2 and block 4 were simply not
   being optimised.
3. **Partial unfreeze with warmup** — embeddings and the bottom 8 of 12 layers frozen, top 4
   at `lr 3e-5`, head at `5e-4`, cosine with 10 % warmup, 12 epochs. v1 unfroze everything
   with no warmup for 4 epochs on 1,348 sequences and forgot the pretraining.
4. **Checkpoint selection on validation `B1+B2+B4`, never on MSE.** The competition metric
   is rank-based; MSE-selected checkpoints were consistently not the best-ranking ones.

Auxiliary losses that are in v2 and were not ablated separately, so their individual value
is **unmeasured**: active-detection BCE, in-batch Pearson per cell, in-batch Pearson across
the pairwise differences `Δ_ij`. Honest status: the +8.83 is attributable to the four
changes above *as a package*, not apportioned.

## Memory was never the constraint; time was

The brief's LoRA-vs-full fork was resolved to full fine-tuning on the grounds that 40 GB is
ample for a ~100 M-parameter model at 1024 tokens and batch 8 — correct, and VRAM was never
close. The real budget was wall clock: **~4.5 min per fold, ~45 min per seed** for ten folds
(5 cluster + 5 family). LoRA was therefore never needed as a memory compromise and was not
run; whether it would have regularised better on 1,348 sequences per fold is **untested**.

## Frozen embeddings versus fine-tuning — the dispute, settled, with a caveat

The architecture note left this open. On our data:

| | cluster | family |
|---|---:|---:|
| frozen RNA-FM mid-late + GBDT head (`oof_s4_midlate_*`) | 24.63 | 13.13 |
| **fine-tuned RNA-FM (M4 v2)** | **28.63** | **17.37** |
| branch A + frozen RNA-FM features (`oof_s4_A_midlate_*`) | 35.17 | 19.64 |
| branch A + fine-tuned RNA-FM, `w = 0.40` | 34.73 | **20.83** |

Fine-tuning beats frozen embeddings by **+4.00 cluster / +4.24 family** as a standalone
model. But the honest comparison for the deliverable is the bottom two rows, and there the
margin is **+1.19 on family and −0.44 on cluster** — for a GPU night, an AGPL dependency and
1.4 GB of weights, against a CPU run with none of those. Anyone reading this later and
short of time should take the frozen-embedding route first.

## How the blend is defined

`work/ft/blend_check.py` is the formula and reproduces the table above from files in
`artifacts/`. Base is branch A's **5-seed mean**, not seed 42 alone. Per cell column, over
rows finite in both, mix in z-space and map back onto branch A's own location and scale:

```
blend = ((1-w)*z_A + w*z_M4) * std(A) + mean(A)
```

Scale-matching is necessary because the two matrices have very different spreads; the final
affine step keeps block 3 undisturbed, and blocks 1/2/4 are rank-based and indifferent to
it. The family optimum is flat between `w = 0.3` and `w = 0.5`.

A correction to an earlier claim of this lane's: the cluster blend was reported as free
(+0.01). Against branch A's 5-seed mean it is **−0.06 at `w = 0.10` and −1.11 at `w = 0.40`**.
The blend is a family-protocol instrument only.

## Where this stopped, and why

At 23:13 the Colab execution channel stopped running cells — a cell containing only
`print("ping")` hung for the full 1800 s MCP silence limit, twice, with
`execution_count: null` afterwards, meaning the cell never ran rather than ran unseen. Two
attempts cost an hour. The runtime needs a human to reconnect it.

Consequences, as of 00:30:

- **Seeds 43 and 44 were not run.** The branch has one seed and therefore cannot be reported
  as mean ± std. Rule 6 is not satisfied.
- **The ten `model.pt` files (138 MB each) are in Drive and not on local disk.** They cannot
  be pulled through the Drive connector at that size. Without them the branch has an OOF
  result but no path into `predict.py`, because the deliverable requires scoring sequences
  that did not exist when the artefacts were built.

## Licence — unresolved, and it blocks shipping this branch

`multimolecule`, the package that provides the RNA-FM weights and tokenizer, is
**AGPL-3.0**. If this branch ships inside `predict.py`, that licence propagates to the
repository we hand in. This was flagged at the start of the lane and is **not** a decision
for the lane to make. It must be settled before the branch is wired in. Declining it means
the branch does not ship, and the frozen-embedding route above becomes the fallback — note
that it uses the same weights and so may carry the same problem; the clean fallback is
branch A alone.
