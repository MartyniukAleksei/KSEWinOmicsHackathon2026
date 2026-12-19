# Plan C — External MPRA Pretraining (`GSE74277`) on `BranchCNN`

**Executed:** 20.12.2026, 00:23–01:12 EET (Antigravity, branch `feat/plan-c-pretrain`).  
**Verdict:** **Closed at seed-42 exit gate (negative transfer vs scratch `BranchCNN`).**  
All numbers below were independently recomputed by `src/check_oof.py` / `src/scoring.py` on shared `artifacts/folds.npz`.

---

## 1. External Dataset Audit & Licensing

- **Study:** Weingarten-Gabbay et al. (2016), *Science* — "Systematic discovery of cap-independent translation sequences in human and viral genomes" (DOI `10.1126/science.aad4939`, PMID `26816383`).
- **Accession verification:** `GSE74277` is confirmed as the exact GEO series for this study (FACS-seq bicistronic `pEF1-mRFP-oligo-eGFP` in **H1299** human lung carcinoma cells, not HEK293T). However, NCBI GEO `GSE74277` hosts only raw SRA reads (`SRP065210`, all 6 GSMs report `Sample_supplementary_file_1 = NONE`, `suppl/` is 404).
- **Processed table source & license:** Obtained `55k_oligos_sequence_and_expression_measurements.tab` (18.32 MB, `SHA256: d3cd755f3d484fcf1af3332b03da1a6e53c2696352934caccb336fb97c1ff945`) from the open mirror `SongLab-at-NUAA/DeepIRES` (**MIT License**), corresponding to the open-access analysis by the same authors (Gritsenko et al. 2017, *PLOS Comput Biol*, `PMC5630158`, **CC-BY 4.0**). Clean for commercial / pharma partner use.

### Cleaning & Leakage Audit (`work/pretrain/prepare_external.py`)

| Filter step | Rows | Notes |
|---|---:|---|
| Raw external table | 55,000 | All 212 nt = `18 nt 5' primer` (`CTAGGGCGCGCCAGTCCT`) + `174 nt variable core` + `20 nt 3' primer` (`CGACTCGGACCGATGGTGAG`) |
| Stripped to true variable insert | 55,000 | Exact `174 nt`, pure `{A, C, G, T}` |
| Measured `ires_activity` (non-NaN) | 46,424 | Detection floor at `206.29` (36,650 inactive floor, 9,774 active) |
| Drop cryptic DNA promoters (`promoter_activity > 0.2`) | −1,195 | Linear plasmid promoter false positives absent in circular RNA |
| Drop cryptic splicing (`splicing_score < -2.5`) | −594 | Aberrant RNA splicing false positives |
| **Sequence overlap with our 1,686 train sequences** | | |
| — Full-length exact match (`ext == train`) | 0 | Vacuously 0 due to length mismatch (`174 nt` vs `300–1000 nt`) |
| — Exact 174-nt substring inside YP train | 197 | Viral genome tiles (`High_Priority_Viruses_Blocks`, `IRESite_blocks`, `Viral_5UTR_Screen`) |
| — Shared 25-mer with YP train (includes scanning mutants of overlapping tiles) | 2,323 | **2,141** remaining after QC — **all dropped** to guarantee zero sequence leakage across `cluster` and `family` folds |
| **Final clean pretraining set** | **42,494** | **8,377 active (`19.7%`)**, 100% unique 174-nt cores; ViennaRNA `pf_fold` `punp` computed (`circ=0`, exact 0.0000 match to `artifacts/punp_train.npy`) |

Note: overlap against the withheld 430-sequence benchmark cannot be checked prior to benchmark release after the 11:00 repo freeze.

---

## 2. Stage 1 — External Pretraining (`work/pretrain/stage1_pretrain.py`)

- **Backbone:** Exact shared `BranchCNN` from `src/branch_cnn.py` (`in_ch = 5`: 4× one-hot ACGT + 1× ViennaRNA `p_unpaired`; 5 dilated residual blocks `d = 1, 2, 4, 8, 16`; `MaskedPool` + 5'/3' 100-nt windows + `[z(log2 L), z(GC)]`; `trunk`).
- **Split:** Strict **locus-grouped** 90/10 split (`38,372` train / `4,122` val, `734` val actives) so scanning mutants of the same IRES never straddle Stage-1 train/val.
- **Target & loss:** Monotone rank-normalized external activity (inactive floor `0.0`, actives mapped uniformly to `[0.5, 2.5]` by within-active rank) + binary active BCE + in-batch Pearson (all rows and within-active rows), active-enriched batches (`bs=128`, `min_active=24`), AdamW `lr=1.5e-3`, cosine schedule.
- **Result (best epoch 6, early stopped at epoch 14, 11m 37s on Apple M5 MPS):**
  - Held-out locus-grouped Spearman `ρ_all` = **`0.3149`** (**passed** the `> 0.30` Stage-1 gate; matches Gritsenko 2017's ~0.30 published ceiling).
  - Held-out within-active Spearman `ρ_act` = **`0.1249`** (on 734 actives).
  - Held-out Average Precision = **`0.4950`** (reg head) / **`0.5001`** (BCE head) vs baseline `π = 0.1781`.
  - Saved backbone (`artifacts/cnnpre/pretrain_backbone.pt`, 3.0 MB).

---

## 3. Stage 2 — Fine-Tuning on YP 1,686 (`src/branch_cnnpre.py`)

- **Recipe:** Replaced external head with dynamic `len(CELLS)` regression + `len(CELLS)` BCE + `len(PAIRS)` delta heads; froze `stem`, `stem_norm`, `blocks.0..2` for 5 epochs then unfroze at `lr/10` (`1e-4`), upper body at `5e-4`, heads at `3e-3`; fold-local scalar & target standardization; active-enriched sampling (`bs=32`, `min_rare=6`, `epochs=40`, `patience=10`, identical to scratch `BranchCNN`); checkpoint selected strictly by validation `B1 + B2 + B4`.
- **Saved local artifacts:** `artifacts/cnnpre/` (**18 MB** total, fp16 fold checkpoints + pretrained backbone), `artifacts/oof_cnnpre_cluster.npy`, `artifacts/oof_cnnpre_family.npy` (+ `.guid.npy` sidecars), wired into `src/predict.py` as `kind="cnnpre"` (`--self-test` PASSED; `artifacts/branches.json` untouched so default ensemble is not degraded).

### Results (`seed = 42`, `artifacts/folds.npz`, independently scored via `src/check_oof.py` / `src/scoring.py`)

| Model | Protocol | Total / 75 | B1 | B2 | B4 | Active `ρ` (mtubes / tcell / hepa) | Mean active `ρ` |
|---|---|---:|---:|---:|---:|---|---:|
| **Baseline `oof_best` / Branch A** | `cluster` | **36.45** | 13.52 | 6.79 | 16.14 | `+0.245 / +0.382 / +0.505` | **+0.377** |
| **Scratch `BranchCNN` (Plan B)** | `cluster` | 24.14 | 10.01 | 3.55 | 10.58 | `+0.166 / +0.309 / +0.116` | +0.197 |
| **Pretrained `BranchCNN` (Plan C)** | `cluster` | 21.21 | 9.41 | 2.36 | 9.45 | `+0.154 / +0.197 / +0.041` | +0.131 |
| Frozen Stage-1 H1299 emb + Ridge | `cluster` | 14.04 | 5.11 | 1.64 | 7.29 | — | — |
| **Baseline Branch A (seed 42)** | `family` | **16.97** | 4.91 | 2.72 | 9.34 | `+0.020 / -0.282 / +0.434` | +0.057 |
| **Scratch `BranchCNN` (Plan B)** | `family` | 4.87 | 1.02 | 2.87 | 0.99 | **`+0.207 / +0.235 / +0.036`** | **+0.159** |
| **Pretrained `BranchCNN` (Plan C)** | `family` | 0.80 | 0.00 | 0.80 | 0.00 | `+0.036 / +0.081 / +0.017` | +0.045 |
| Frozen Stage-1 H1299 emb + Ridge | `family` | 0.61 | 0.00 | 0.61 | 0.00 | — | — |

### Stacking check (z-matched blends)
- `cluster` (`oof_best + w * cnnpre`): `w = 0.05` gives `36.46` (`+0.01`, noise); `w = 0.10` gives `36.43`; `w = 0.20` drops to `36.12`.
- `family` (`branchA_s42 + w * cnnpre`): strictly negative across all weights (`16.87` at `w=0.05`, `16.64` at `w=0.10`, `15.84` at `w=0.20`), and per-column `tcell`-only blending also drops `family` total (`16.91` at `w=0.10`, `16.67` at `w=0.20`).

---

## 4. Diagnosis — Why External Pretraining Produced Negative Transfer

1. **Assay & length mismatch (174-nt linear plasmid vs 300–1000-nt circular RNA):** Weingarten-Gabbay 2016 measures short 174-nt fragments in a linear bicistronic plasmid (capturing local 18S rRNA complementarity and short recruitment motifs), whereas our active `mtubes`/`tcell` elements are ~740-nt Type I enteroviral IRESs whose activity depends on long-range multi-domain folding (Domains II–VI) in a circular RNA context.
2. **Cell-type mismatch (H1299 lung carcinoma vs myotube/T-cell/hepatocyte contrast):** The dominant structure of our dataset is the `hepa` vs `mtubes`/`tcell` anticorrelation (`-0.36 / -0.38`). A single-line H1299 screen carries almost no signal for this tissue-specific ITAF axis (frozen Stage-1 embeddings + Ridge score `0.61 / 75` under `family`).
3. **Lower-block lock-in:** Freezing `stem + blocks.0..2` for 5 epochs and capping them at `lr/10` locked local motif filters onto H1299 linear-oligo features, hurting both `cluster` (`-2.93`) and `family` (`-4.07`, active `tcell ρ`: `+0.081` vs `+0.235` scratch) relative to training the exact same `BranchCNN` from scratch.
4. **Fold-0 scale shift under `family`:** Under `family` CV, Fold 0 holds out all 706 Picornaviridae (leaving only 3 active `mtubes` in training, `target_mu ≈ -5.98` vs `-3.8` on Folds 1–4). Per-fold target unscaling shifts Fold 0 predictions below Folds 1–4, collapsing global `B1` and `B4` (`0.80` global vs `6.01` fold-weighted mean; same effect seen in scratch `BranchCNN`: `4.87` global vs `12.16` fold-weighted mean).

**Decision:** Per Plan C §5 exit criteria, we stop at seed 42, do **not** add `cnnpre` to the final ensemble, and record this clean negative result in `harness/presentation/limitations.md`.
