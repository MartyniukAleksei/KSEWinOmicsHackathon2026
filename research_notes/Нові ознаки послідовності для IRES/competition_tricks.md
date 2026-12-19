# Competition-validated feature engineering for RNA/nucleotide sequences (tabular + GBDT focus)

Scope note on sourcing: Kaggle discussion threads are JavaScript-rendered and could not be
fetched directly in this session. Where a claim needed a write-up thread, I substituted
(a) the peer-reviewed post-competition paper, (b) the organisers' own reconstruction of the
winning code, or (c) a community mirror of the solution summaries, and I say which. Where I
could read the **actual winning source code**, the feature definitions below are exact, not
paraphrased.

Anchor sources:
- OpenVaccine post-competition paper (Wayment-Steele et al.): https://pmc.ncbi.nlm.nih.gov/articles/PMC9771809/
- Organisers' reconstruction of the 1st-place "Nullrecurrent" code and of DegScore-XGB:
  https://github.com/eternagame/KaggleOpenVaccine (README table of all top write-up links:
  https://raw.githubusercontent.com/eternagame/KaggleOpenVaccine/main/README.md)
- Ribonanza solution summaries mirror: https://kaggle-solutions-quartz.pages.dev/competitions/Stanford-Ribonanza-RNA-Folding
- DREAM 2022 promoter challenge paper: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12339383/

---

## Q1. OpenVaccine: how did the top teams summarise the bpp matrix, and what gave the largest jump?

### Takeaway
The 1st-place solution's bpp summaries are readable in the organisers' reconstruction and are
far richer than "max and sum": they include unpaired probability, the top1-top2 margin, a
partner-reciprocity feature, and four features contrasting the MFE partner's probability with
the row/column maxima — all cheap, all per-position, all derivable from sequence alone. No
team's write-up that I could verify states a single largest jump; the paper's only quantified
ablation is that **ensembling gave only modest gains**, which argues the gain was in the input
representation plus pseudo-labelling, not in the blend.

### Cited findings
- Teams were given, as competition inputs, an N×N base-pair probability matrix from EternaFold,
  a ViennaRNA MFE dot-bracket structure, and a bpRNA loop-type string with classes
  stem (S), internal loop (I), bulge (B), hairpin (H), multiloop (M), external loop (X), end (E) —
  [OpenVaccine paper, Methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC9771809/)
- "A graph-based distance embedding was widely used"; the 1st-place Nullrecurrent model fed 1D
  and 2D features, including adjacency matrices derived from the secondary structure, into a
  multi-head attention network — [OpenVaccine paper, Results](https://pmc.ncbi.nlm.nih.gov/articles/PMC9771809/)
- Exact 1st-place bpp summary features, read from the winning inference code
  ([nullrecurrent_inference.py, ~lines 680-705](https://raw.githubusercontent.com/eternagame/KaggleOpenVaccine/main/scripts/nullrecurrent_inference.py)),
  with `probability` = the L×L bpp matrix and `pair_idx` = MFE partner index per position:
  - `BBP  = probability.max(-1)` — max pairing probability per position
  - `BBP1 = 1 - probability.sum(axis=1)` — **unpaired probability** (p_unp)
  - `BBP2 = srt[:,-1] - srt[:,-2]` where `srt = np.sort(probability)` — margin between the best
    and second-best partner (pairing confidence / structural ambiguity)
  - `BBP3 = m_lst[np.argmax(probability,axis=0)] - m_lst`, `m_lst = probability.max(axis=0)` —
    partner-reciprocity: how much better my best partner's own best partner is than me
  - `BBP4_0 = probability[i, pair_idx[i]]` — probability of the *MFE* pair
  - `BBP4_1 = row max - p_ij`, `BBP4_2 = partner's max - p_ij`, `BBP4_3 = partner's column sum - p_ij`
    — three "is the MFE pair the dominant pair?" contrasts
- Same file, structure-geometry features: `calc_dist_to_pair` / `calc_dist_to_single` give the
  distance along the sequence to the nearest paired and nearest unpaired base, entered as
  `1/(d+1)` and `sqrt(1/(d+1))` — [source](https://raw.githubusercontent.com/eternagame/KaggleOpenVaccine/main/scripts/nullrecurrent_inference.py)
- Same file, 2D: `get_distance_matrix_2d` does a BFS over the graph of backbone neighbours plus
  base pairs (capped at ~10 hops), converts to `1/(d+1)`, and stacks powers **1, 2 and 4** as
  three channels — the "graph distance embedding" the paper refers to
- The public bpps triplet that nearly every public kernel used, verified in many repos via code
  search (`gh search code bpps_nb`), e.g.
  [KoshiroSato/Kaggle-OpenVaccine.../py/functions.py](https://github.com/KoshiroSato/Kaggle-OpenVaccine-COVID-19_mRNA_Vaccine_Degradation_Prediction):
  `bpps_sum = bpps.sum(axis=1)`, `bpps_max = bpps.max(axis=1)`,
  `bpps_nb = (bpps > 0).sum(axis=0) / bpps.shape[0]` (fraction of possible partners with
  non-zero probability), then z-scored with constants baked in from the training set
  (`bpps_nb_mean = 0.077522`, `bpps_nb_std = 0.08914`)
- Pseudo-labelling ("one model's predictions serve as mock ground truth for another") was used
  by many teams including the 2nd-place solution; teams also generated random RNAs and
  featurised them with **five** secondary-structure algorithms through Arnie and trained on
  those — [OpenVaccine paper, Results](https://pmc.ncbi.nlm.nih.gov/articles/PMC9771809/)
- Quantified ensembling effect: averaging the top two models gave 0.2244 public / 0.33788 private
  vs 0.2276 / 0.3420 for the best single model — [OpenVaccine paper, Methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC9771809/)
- Top Kaggle entries beat the DegScore linear baseline by 37% (public) and 25% (private) MCRMSE
  — [OpenVaccine paper, Results](https://pmc.ncbi.nlm.nih.gov/articles/PMC9771809/)
- The 2nd-place solution used neural nets as base models with **XGBoost as a 2nd- and 3rd-level
  stacking learner** — [OpenVaccine paper, Fig. 3d](https://pmc.ncbi.nlm.nih.gov/articles/PMC9771809/)
- The organisers found **no correlation between EternaScore (structure-prediction confidence)
  and per-construct error**, i.e. input structure quality was generally not the limiting factor
  — [OpenVaccine paper, Results](https://pmc.ncbi.nlm.nih.gov/articles/PMC9771809/)

### Inferences
- The transferable part for us is the *vocabulary* of bpp summaries, not the architecture.
  BBP1 (p_unpaired), BBP2 (top1-top2 margin) and BBP3 (reciprocity) are per-position vectors;
  for a one-number-per-sequence target they must be aggregated (mean, std, quantiles,
  fraction above thresholds, max run-length) or binned into fractional-position windows.
  p_unpaired aggregates are the single most defensible addition: the paper reports ViennaRNA
  unpaired probability alone reached Spearman 0.25 on the independent mRNA test set, versus
  0.43-0.48 for the winning deep models, so it carries real standalone signal.
- BBP2 and BBP3 are the two features here that are *not* in any standard ViennaRNA feature list
  and that our 2117-feature baseline most plausibly lacks; both are one `np.sort` / `np.argmax`
  over the bpp matrix and cost essentially nothing once `RNAplfold`/`RNAfold -p` has run.
- Cost: the dominant cost is the partition function. For 300-1000 nt, `RNAfold -p` is O(L^3) and
  a full L×L matrix for 1000 nt is fine, but for a 45-minute / 270-sequence budget prefer
  `RNAplfold` with a window (e.g. W=150, L=100) which gives banded pair probabilities in
  near-linear time; all of BBP..BBP4 are computable from a banded matrix with the caveat that
  `sum(axis=1)` then means "within-window" pairing.

### Gaps
- I could not fetch any of the top write-up threads themselves (Kaggle renders them in JS;
  WebFetch returned only the page title for discussions 189620, 189241). So **no team's own
  statement of "the largest single jump" is quoted here.** Secondary summaries say the 1st-place
  used "a fairly standard model with data augmentation and pseudo-labelling"
  ([Towards Data Science](https://towardsdatascience.com/what-i-learned-from-stanfords-covid-mrna-vaccine-kaggle-competition-98d3f454eef/)),
  which is consistent with the paper but is an aggregator, not the source.
- No per-feature ablation numbers exist in any source I found for the BBP1..BBP4 family.

### What does NOT transfer (be explicit)
OpenVaccine had **per-position labels** (reactivity and degradation at each of the first 68-91
nucleotides) and sequences of fixed length 107/130. Every top solution is a per-position
sequence-to-sequence model, and its gains come from modelling local structure context at the
labelled nucleotide. We have **one number per sequence per cell type** and 300-1000 nt, so:
- the architectures (GRU/transformer/GNN over positions) do not transfer at our n=1686;
- the *features* transfer only after aggregation, which destroys most of their resolution;
- OpenVaccine's signal-to-noise-based sample weighting has no analogue unless our data ships
  a per-sequence quality/read-count column.

---

## Q2. Stanford Ribonanza 2023-24: any tabular tricks?

### Takeaway
No. Ribonanza was end-to-end deep learning top to bottom; the only recurring "feature" was the
bpp matrix, and it was consumed as an **attention bias**, which has no tabular analogue.

### Cited findings
- "Add signal to attention bias" using BPP features "was used by all the top 3 teams" —
  [solution summaries mirror](https://kaggle-solutions-quartz.pages.dev/competitions/Stanford-Ribonanza-RNA-Folding)
- 1st place: transformer with Dynamic Positional Bias ("to allow better generalization for longer
  input") plus a CNN over BPPM features; signal-to-noise used for sample selection and
  **weighting** — weight sampling by SN "proved itself to be more effective" than hard
  SN thresholds; shift augmentation and padding variants "didn't improve our model performance"
  — [mirror](https://kaggle-solutions-quartz.pages.dev/competitions/Stanford-Ribonanza-RNA-Folding)
- 2nd place: Squeezeformer + BPP Conv2D attention; BPP output fed into multi-head attention as
  learnable biases; GRU layer gave "minor improvements"; ALiBi "worked better" and is "claimed to
  generalize better over long sequences" —
  [code](https://github.com/hoyso48/Stanford---Ribonanza-RNA-Folding-2nd-place-solution),
  [write-up](https://www.kaggle.com/competitions/stanford-ribonanza-rna-folding/discussion/460316)
- 3rd place: AlphaFold-style twin-tower + Squeezeformer; "recycling from AlphaFold2 wasn't
  useful" — [OpenChemFold](https://github.com/GosUxD/OpenChemFold)
- Winning models were consolidated by the organisers into RibonanzaNet
  ([about page](https://ribonanza.stanford.edu/about)); official code collection:
  [DasLab/KaggleRibonanza](https://github.com/DasLab/KaggleRibonanza) — note that even here the
  `bpps_nb` normalisation constants from OpenVaccine survive
  (`bpp_nb_mean = 0.10559`, `bpp_nb_std = 0.096033`, in `src/models/k5_rlj/models/junseong/modules.py`),
  evidence the OpenVaccine bpp triplet carried across competitions.
- Training data scale: 2.1M RNA sequences — [NVIDIA/Das Lab case study](https://developer.nvidia.com/blog/stanford-das-lab-accelerates-rna-folding-research-with-nvidia-dgx-cloud)

### Inferences
- The scale difference (2.1M vs our 1686) is the whole story: at that n, learned representations
  beat hand-built features, and nothing in the Ribonanza top 3 is reimplementable or even
  advisable for us in four hours.
- The one idea that does port cheaply is **length-generalisation discipline**: the 1st place
  needed Dynamic Positional Bias and the 2nd ALiBi specifically because test sequences were
  longer than training. Our analogue is to make every feature length-normalised (densities,
  fractions, per-100-nt rates) rather than raw counts, since our 300-1000 nt range is a 3.3x
  spread.

### Gaps
- The 1st-place write-up's own text (and its author/team name) was not retrievable; the mirror
  does not attribute it, and I did not verify the mirror against the original thread.

---

## Q3. DREAM promoter/enhancer challenges and other nucleotide competitions: what tabular features recurred?

### Takeaway
None — and that is a finding worth stating plainly. In the one large, well-documented DNA
regulatory-sequence competition (Random Promoter DREAM 2022), **all top models were neural
networks**, and the training set was 6.7M sequences. There is no leaderboard-validated tabular
feature set for DNA activity prediction that I could find.

### Cited findings
- Random Promoter DREAM Challenge 2022: 12 weeks, public leaderboard phase plus private
  evaluation, 28 teams submitted final models; training data was **6,739,258 random promoter
  sequences** with mean expression values, measured in yeast —
  [Rafi et al., Nat Biotechnol 2024](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12339383/)
- "All top-performing models used neural networks, but diverged in architectures and novel
  training strategies, tailored to genomics sequence data"; the top solutions "exceeded
  performance of all previous state-of-the-art models for similar data" — same source
- The organisers' follow-up "Prix Fixe" framework recombined the components (first layers,
  trunks, heads, training schemes) of the top three models in all combinations and improved on
  each, and the recombined models also beat benchmarks on Drosophila and human data — same source
- Novozymes Enzyme Stability (protein, not nucleotide, but the closest Spearman-metric sequence
  competition): ~30,000 sequences with melting temperatures; "since only the Spearman Correlation
  Coefficient will be used for the evaluation, the correct prediction of the relative order is
  more important than the absolute values"; 1st place was a graph isomorphism network over a
  residue-contact graph with ESM-2 embeddings as node features, and the competition had a large
  shake-up — [solution mirror](https://kaggle-solutions-quartz.pages.dev/competitions/Novozymes-Enzyme-Stability-Prediction)
- Also in Novozymes, placed solutions mixed hand-built physics features with GBDTs: a 21st-place
  pipeline was ThermoNet predictions -> learned representations into XGBoost -> ensemble
  ([erdos_pine](https://github.com/eordog/erdos_pine)); others combined AlphaFold/experimental 3D
  features, amino-acid property tables, substitution matrices and transformer embeddings into
  XGBoost variants, scored by both RMSE and Spearman
  ([ML6 write-up](https://www.ml6.eu/blogpost/predicting-enzyme-heat-stability-during-christmas-break)).

### Inferences
- The absence of tabular winners in DREAM/Ribonanza is explained by n, not by the features being
  bad: both had millions of labels. At n=1686 the published evidence base simply does not exist,
  so our LightGBM baseline is a reasonable but essentially unvalidated-by-leaderboard choice.
- The Prix Fixe result is the most useful import from DREAM for us: **components recombine
  usefully across solutions**. The cheap analogue in four hours is to vary the feature *block*
  (k-mer block, thermodynamic block, embedding block) against the same model rather than tuning
  one monolithic matrix.
- Novozymes is the best precedent for "sequence + physics features + GBDT, judged on Spearman",
  and there the GBDTs placed mid-table while representation learning (ESM-2 embeddings) won.
  Transfer to us: a pretrained nucleotide LM embedding (e.g. a DNA/RNA foundation model) used as
  a feature block is the highest-value non-tabular addition, if one is already available locally.

### Gaps
- I found no Kaggle or DREAM competition on MPRA/IRES-like per-sequence activity with a small
  training set, which is exactly our regime. Nothing in the leaderboard literature matches
  n≈1700 nucleotide sequences with a per-sequence continuous target.
- The DREAM paper's per-team architecture details and scores were not retrieved (only the
  abstract-level findings above); the preprint
  (https://www.biorxiv.org/content/10.1101/2023.04.26.538471v1.full.pdf) would have them.

---

## Q4. Positional and windowing strategies for variable-length sequences

### Takeaway
The only directly readable, leaderboard-placed windowing recipe is **DegScore-XGB**: a ±20-nt
one-hot window of nucleotide identity *and* bpRNA loop type, fed to XGBoost. It was built for
per-position labels, so for us it is a template for *how to encode local structure context*, not
a drop-in.

### Cited findings
- DegScore-XGB feature construction, verbatim from the organisers' repo
  ([degscore_xgboost_inference.py](https://raw.githubusercontent.com/eternagame/KaggleOpenVaccine/main/scripts/degscore_xgboost_inference.py)):
  `feature_kernel = ['A','U','G','C','H','E','I','M','B','S','X']` (4 bases + 7 bpRNA loop types),
  one-hot per position, zero-padded, then for each position the flattened window
  `padded_arr[i-w : i+w+1]` with `encode_input(sequence, bprna_string, 20, 0)` — i.e. w=20, a
  41-position window × 11 channels = **451 features per position**
- Its XGBoost hyperparameters, as shipped:
  `XGBRegressor(n_estimators=8200, tree_method='hist', learning_rate=0.005, max_depth=7,
  subsample=0.8, colsample_bytree=0.9, reg_alpha=0.005)` — same file
- The bpRNA loop-type string is computed from the dot-bracket MFE structure by
  `write_bprna_string`, included in the same file, so it needs only ViennaRNA's MFE output —
  no bpRNA install
- Nullrecurrent's positional handling: structure geometry is entered as **inverse distances**
  (`1/(d+1)`, `sqrt(1/(d+1))` to the nearest paired/unpaired base; `1/(graph_d+1)` to powers
  1, 2, 4), never as raw positions — [nullrecurrent_inference.py](https://raw.githubusercontent.com/eternagame/KaggleOpenVaccine/main/scripts/nullrecurrent_inference.py)
- Ribonanza 1st place needed Dynamic Positional Bias explicitly because test sequences were
  longer than training ones; shift augmentation "didn't improve" —
  [mirror](https://kaggle-solutions-quartz.pages.dev/competitions/Stanford-Ribonanza-RNA-Folding)

### Inferences
- The reimplementable version for us: compute the MFE structure and the bpRNA loop-type string
  with `write_bprna_string` (copy it; ~50 lines, pure Python, no dependencies beyond the
  dot-bracket string), then build **loop-type composition features**: fraction of positions in
  each of S/I/B/H/M/X/E, plus counts and mean/max run-lengths of each class, plus the same
  restricted to fractional-position windows (e.g. 5' 10%, next 40%, last 10%) to capture the
  known positional asymmetry of regulatory elements. This is new information relative to a
  generic k-mer + MFE-energy feature block and costs one ViennaRNA MFE call per sequence.
- Fractional-position binning (deciles of the sequence) is the length-invariant way to keep the
  positional resolution that DegScore got from a fixed window; fixed-nt windows anchored at the
  **ends** (first/last 50 nt) are the other option and are arguably better for 5'UTR-like
  biology where the cap-proximal region is privileged.
- Honest flag: fractional-position aggregates as such are **folklore** — I found no leaderboard
  measurement of them in any of these competitions.

### Gaps
- No competition I examined had variable-length nucleotide inputs *with per-sequence labels*, so
  the binning question is genuinely unanswered by leaderboard evidence.

---

## Q5. Reverse complement / strand handling

### Takeaway
The 1st-place OpenVaccine solution does use reverse-sequence **test-time augmentation** — this is
verifiable in its code — but that is reverse, not reverse-complement, and it exploits the fact
that an RNA secondary structure is direction-symmetric under simultaneous reversal of sequence
and bpp matrix. For a single-stranded, 5'-to-3'-directional assay like IRES activity, reverse
complement augmentation is biologically wrong and I found no competition evidence for it.

### Cited findings
- Nullrecurrent defines `reverse_input(x) = x[:, ::-1, :]` and `reverse_BBP_3D(mat) = mat[:, ::-1, ::-1, :]`,
  and at inference averages the forward prediction with
  `model.predict([reverse_input(X_node), reverse_BBP_3D(As)])[:, ::-1, :]` — i.e. reversed-input
  TTA, un-reversed and averaged —
  [nullrecurrent_inference.py lines ~302-310 and ~875](https://raw.githubusercontent.com/eternagame/KaggleOpenVaccine/main/scripts/nullrecurrent_inference.py)
- Ribonanza 1st place: shift augmentation and padding variants "didn't improve our model
  performance"; no reverse-complement augmentation is mentioned for any of the top 3 —
  [mirror](https://kaggle-solutions-quartz.pages.dev/competitions/Stanford-Ribonanza-RNA-Folding)
- DREAM 2022 top models were NN-based with "novel training strategies tailored to genomics
  sequence data" — [Rafi et al.](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12339383/) — but
  the retrieved text does not say whether reverse-complement augmentation was among them.

### Inferences
- Reverse-complement augmentation is standard and well-justified for **double-stranded DNA
  regulatory elements** where the measured element can be inserted in either orientation. Our
  setting (IRES-like activity of an insert whose orientation is fixed by the construct, read in
  one direction by the ribosome) does not have that symmetry, so RC augmentation would inject
  label noise. Treat "RC augmentation always helps on DNA" as **folklore in our setting**.
- A defensible cheap compromise: make features that are strand-agnostic only where the biology is
  (e.g. canonicalising k-mers to the lexicographic minimum of k-mer and its reverse complement,
  halving the k-mer feature count) and test it as an A/B against the plain k-mer block. This
  halves a 2117-wide matrix's k-mer portion, which matters at n=1686 — but it is an untested
  idea here, not a leaderboard-validated one.
- Reverse-only (not complemented) TTA has no meaning for a tabular GBDT, since order-free
  aggregate features are already reversal-invariant except for the positional ones.

### Gaps
- I found no explicit statement from any placed solution in these competitions quantifying a gain
  or loss from reverse-complement augmentation.

---

## Q6. Target engineering for rank metrics (Spearman / AP)

### Takeaway
Weak evidence base. The only concrete leaderboard-adjacent practice I could verify is blending
**rank-normalised** predictions, and the source that documents it also calls the result overfit.
Rank-transforming the *target* before training is folklore as far as these competitions'
documented solutions go.

### Cited findings
- Novozymes: "only the relative order matters, since predicted tm values are used only to order
  predictions before Spearman's correlation is computed"; a widely-used public kernel "blended
  rank-normalized predictions with hand-tuned weights", which the summary's author says was
  overfit; the competition had a large shake-up —
  [mirror](https://kaggle-solutions-quartz.pages.dev/competitions/Novozymes-Enzyme-Stability-Prediction)
- OpenVaccine's metric was MCRMSE (not rank-based), and its winning models optimised MSE-family
  losses with NaN masking, sample weighting by signal-to-noise and a `loss_cap` that clips the
  target toward the prediction (`y_true_adj = np.minimum(np.maximum(y_true, y_pred-cap), y_pred+cap)`)
  to blunt the influence of noisy labels —
  [nullrecurrent_inference.py, `MCRMSE_NAN_sample_wgt`](https://raw.githubusercontent.com/eternagame/KaggleOpenVaccine/main/scripts/nullrecurrent_inference.py)

### Inferences
- The `loss_cap` trick is the most portable item in this section and is genuinely from a 1st-place
  solution: it is a soft Huberisation implemented by clipping the *label* into a band around the
  current prediction. For our RMSE term plus noisy activity assay, training one model with a
  capped/Huber loss and one with plain L2 and blending is cheap (minutes) and directly mirrors
  what the winner did.
- For the rank terms (AP, Spearman) specifically: rank-transforming the target before a squared
  loss is defensible because Spearman is exactly Pearson on ranks, so L2-on-ranks is the matched
  surrogate; a Gaussianising quantile transform of the target is the usual implementation. I
  must label this **folklore** — I found no leaderboard ablation for it in these competitions.
  Because we also carry one RMSE term, a rank-transformed model cannot replace the raw-scale
  model; the clean approach is two heads (raw target for the RMSE term, rank/quantile target for
  the ranking terms) which costs one extra LightGBM fit.
- When blending for a rank metric, blend ranks, not raw predictions — the Novozymes evidence is
  that this is common practice; the caution attached to it is about hand-tuned weights, not about
  rank-averaging itself.

### Gaps
- No quantified before/after for rank-transforming a regression target in any competition I
  could read. Anyone citing a number for this is citing folklore.

---

## Q7. Small n, wide feature matrix: what dimensionality reduction actually helped?

### Takeaway
I found **no leaderboard-validated feature-selection recipe** in these competitions, because the
competitions that documented their methods were all large-n deep learning. The honest answer is
that this question is not settled by the sources requested.

### Cited findings
- OpenVaccine's quantified ensembling gain was small (0.2276 -> 0.2244 public, 0.3420 -> 0.33788
  private for top-2 averaging), i.e. most of the signal was already in a single model —
  [OpenVaccine paper, Methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC9771809/)
- OpenVaccine and Ribonanza both used **sample weighting by signal-to-noise** rather than
  dropping low-quality samples: Ribonanza's 1st place says weight sampling by SN "proved itself
  to be more effective" than subsetting by SN thresholds —
  [mirror](https://kaggle-solutions-quartz.pages.dev/competitions/Stanford-Ribonanza-RNA-Folding)
- Pseudo-labelling on unlabelled/test sequences was widespread in OpenVaccine, including by the
  2nd-place team — [OpenVaccine paper, Results](https://pmc.ncbi.nlm.nih.gov/articles/PMC9771809/);
  one top-team-adopted public kernel pretrained an autoencoder on the unlabelled test sequences
  so that test sequences could be used during training
  ([solution summary page](https://sumansahoo16.github.io/OpenVaccine-COVID-19-mRNA-Vaccine-Degradation-Prediction))

### Inferences
- The strongest *structural* analogue to feature selection in these solutions is **semi-supervised
  use of the unlabelled test sequences**: an autoencoder or PCA fitted on features of train+test
  together, then the components used as features. This is legitimate under our constraint
  (it uses test *sequences*, never test targets, and never neighbouring sequences' training
  targets at inference), it was used by top OpenVaccine teams, and for a GBDT the cheap version is
  PCA/SVD on the k-mer block fitted on train+test and appended (or substituted) as 20-50 columns.
  Cost: seconds. Caveat: it changes the inference pipeline to require the full test batch at once
  — fine for a 270-sequence batch, fatal for true one-at-a-time inference. Check the rules.
- Equally supported by the above: prefer **weighting over dropping**. If our data has a quality
  or read-depth proxy, weight by it rather than filtering.
- Anything else in this area (LOFO, permutation-importance pruning, correlated-feature removal at
  |r|>0.95, target-based selection) is folklore relative to the requested sources. The repo
  already has `artifacts/oof_lofo_seed*.npy`, i.e. LOFO is already in flight here; nothing in the
  competition literature supports or contradicts it.

### Gaps
- No source found that measures a feature-selection method's leaderboard effect on nucleotide
  sequence data at small n. This is the weakest-evidenced of the key questions and should be
  presented as such.

---

## Q8. Multi-output structure: shared component plus per-target deviations?

### Takeaway
OpenVaccine's top solutions trained a **single multi-output model over the correlated targets**
rather than independent per-target models, and the organisers hypothesise that joint training on
the higher-signal target helped the others — but they explicitly flag that as untested.

### Cited findings
- The OpenVaccine targets (reactivity, deg_Mg_pH10, deg_Mg_50C, and the non-Mg variants) were
  predicted jointly by the winning models, with a per-target loss weighting vector in the code
  (`MCRMSE_NAN(y_true, y_pred, wgt=LOSS_WGTS, ...)`) —
  [nullrecurrent_inference.py](https://raw.githubusercontent.com/eternagame/KaggleOpenVaccine/main/scripts/nullrecurrent_inference.py)
- "The authors speculate that training jointly on SHAPE data, which has higher signal-to-noise,
  helped the models learn shared features. This is a hypothesis, not a tested result." —
  [OpenVaccine paper, Discussion](https://pmc.ncbi.nlm.nih.gov/articles/PMC9771809/)
- Stacking structure that did place: 2nd place used NN base models with XGBoost as a 2nd/3rd
  level learner over them — [OpenVaccine paper, Fig. 3d](https://pmc.ncbi.nlm.nih.gov/articles/PMC9771809/)

### Inferences
- A GBDT cannot share parameters across outputs, so the transferable version of "shared component
  plus deviations" is a **two-stage residual scheme**: (1) fit a model on the mean (or first
  principal component) of the three cell-type targets, (2) fit per-cell-type models on the
  residual from stage 1, (3) predict stage1 + stage2. This mirrors the joint-then-specialise
  structure and is cheap (4 LightGBM fits instead of 3). It is an inference from the above, not a
  leaderboard-validated recipe — mark it as such.
- The 2nd-place stacking structure supports a second cheap move: feed each cell type's
  out-of-fold prediction as a feature to the other two cell types' models. This uses only *our
  model's* predictions from the sequence, not neighbouring sequences' targets, so it satisfies
  the inference-time constraint. Cost: one extra round of fitting, ~minutes.
- Per-target loss weighting (LOSS_WGTS) is the trivially cheap knob that the winner actually used
  and is worth setting from the scoring breakdown's weights rather than left uniform.

### Gaps
- No competition source quantifies joint vs independent target modelling. The OpenVaccine paper
  states the joint-training benefit as an explicit speculation.

---

## Consolidated shortlist, ranked by (evidence x transfer) / cost

Each marked **[code-verified from a 1st-place solution]**, **[paper-reported]**, or **[folklore]**.

1. **bpp summary vocabulary beyond max/sum** — p_unpaired (`1 - row sum`), top1-top2 margin,
   partner reciprocity, MFE-pair-vs-row-max contrasts; aggregate each per-position vector into
   mean / std / q10 / q90 / fraction-above-threshold / longest-run. **[code-verified]** Cost:
   one partition-function call per sequence (use `RNAplfold` windowed for 1000 nt), seconds of code.
2. **bpRNA loop-type composition** (S/I/B/H/M/X/E fractions, counts, run-lengths), computed from
   the MFE dot-bracket with the organisers' 50-line `write_bprna_string`. **[code-verified as a
   placed-solution input]** Cost: one `RNAfold` MFE call, which we are probably already making.
3. **Inverse-distance structure geometry aggregated per sequence** — mean/std of
   `1/(dist to nearest paired base + 1)` and the unpaired counterpart. **[code-verified]** Cost: O(L).
4. **Label-capped / Huber loss variant blended with L2**, mirroring the winner's `loss_cap`.
   **[code-verified]** Cost: one extra fit.
5. **Semi-supervised PCA/autoencoder over train+test sequence features** (test sequences only,
   never test targets). **[paper-reported as used by top teams]** Cost: seconds; requires batch
   inference.
6. **Per-target loss weights matched to the scoring breakdown.** **[code-verified]** Cost: nil.
7. **Shared-mean-then-residual multi-output scheme, and OOF cross-feeding between cell types.**
   **[inference from placed solutions, not measured]** Cost: a few extra fits.
8. **Rank/quantile-transformed target as a second head for the ranking terms.** **[folklore]**
   Cost: one extra fit.
9. **Reverse-complement-canonicalised k-mers.** **[folklore, and biologically questionable here]**
   Cost: nil, but test it rather than assume it.
10. **Reverse-complement augmentation of training rows.** **Do not** — no competition evidence,
    and the assay is strand-directional. **[folklore]**

Not recommended despite winning elsewhere: BPP-as-attention-bias, Squeezeformer/transformer
stacks, Dynamic Positional Bias, AlphaFold-style twin towers, pseudo-labelling at scale — all
require n in the 10^5-10^6 range (Ribonanza: 2.1M sequences; DREAM: 6.7M) and far more than four
hours.
