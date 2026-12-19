# RNA secondary- and tertiary-structure descriptors computable from sequence alone, as tabular features for IRES activity

Scope note: this file covers structural feature families we are **not** already computing. Everything
proposed is derivable from the nucleotide sequence alone (no taxonomy, no homology search, no
alignment), as the inference contract requires.

**Measured cost baseline (this machine, this repo's venv).** All timings below were produced by
running ViennaRNA 2.8.0 from `/Users/heorhii/KSEWinOmicsHackathon2026/.venv/bin/python` on random
ACGU sequences of 300 / 600 / 1000 nt, single-threaded, benchmark script at
`/private/tmp/claude-503/s/030847302102/scratchpad/bench.py`. These are our own measurements, not
literature claims:

| Operation | 300 nt | 600 nt | 1000 nt |
|---|---|---|---|
| `mfe()` linear | 0.096 s | 0.402 s | 1.307 s |
| `pf()` linear | 0.173 s | 0.949 s | 3.655 s |
| `pf()` circular (`md.circ=1`) | 0.205 s | 1.072 s | 4.269 s |
| `pf()` + `mean_bp_distance` + `centroid` + `MEA` + `positional_entropy` | 0.158 s | 0.951 s | 3.811 s |
| `pf()` circular + diversity + centroid + MEA | 0.191 s | 0.962 s | 3.863 s |
| `pf()` + `pbacktrack(100)` | 0.175 s | 0.975 s | 3.607 s |
| `pf()` circular + `pbacktrack(100)` | 0.202 s | 1.024 s | 4.090 s |
| `subopt(100)` (1 kcal/mol band) | 0.088 s | 1.113 s | 4.000 s |
| `heat_capacity(20,60,1.0,2)` | 3.908 s | 24.0 s | **91.4 s** |
| `pfl_fold_up(seq, 30, 80, 40)` | 0.022 s | 0.047 s | 0.085 s |
| `pfl_fold_up(seq, 10, 70, 30)` | 0.013 s | 0.028 s | 0.050 s |
| `pfl_fold(seq, 80, 40, 1e-5)` (local BPP) | 0.019 s | 0.040 s | 0.070 s |

The single most important cost finding: **the partition function is the entire cost, and we already
pay it.** Diversity, centroid, MEA, positional entropy and stochastic sampling are all effectively
free once `fc.pf()` has run (the rows with and without them are within noise of each other). The one
genuinely prohibitive item is `heat_capacity`.

Budget arithmetic for the stated 45 min / ~270 sequence inference budget: at 1000 nt, 270 × 4.3 s ≈
19 min for one circular `pf()` pass. `heat_capacity` alone would be 270 × 91 s ≈ **6.9 hours** —
rule it out. All `pfl_fold*` work is ≈ 23 s total for 270 sequences — essentially free.

---

## Q1. Loop-type annotation: what bpRNA and forgi produce, how to vectorise it, and what it costs

### Takeaway
forgi is the right tool and it is cheap: measured **0.042 s per 1000 nt sequence** to go from a
dot-bracket string to a per-nucleotide loop-type string, on top of a fold we already compute. But
the published evidence is actively discouraging — IRESpy explicitly tested loop/bulge/hairpin
statistics and reports none had significant predictive value, so treat this as a low-prior-of-success
but very low-cost experiment.

### Cited Findings
- forgi represents an RNA as a `BulgeGraph` in which stems, single-stranded regions, interior loops
  and hairpins are graph nodes; the graph holds both sequence and secondary structure — [forgi 2.0, F1000Research / PMC6480952](https://pmc.ncbi.nlm.nih.gov/articles/PMC6480952)
- forgi's tutorial describes the secondary structure as five element types, naming each element
  (e.g. `s0` for stem 0), and ships `rnaConvert.py -T element_string`, which maps each nucleotide
  position to its element type (stem, hairpin, multiloop, …) — [forgi graph tutorial](https://viennarna.github.io/forgi/graph_tutorial.html)
- forgi reads dot-bracket strings directly (as well as PDB/mmCIF), so no 3D input is needed — [F1000Research 8:287 v1](https://f1000research.com/articles/8-287/v1)
- `pip install forgi` includes compiled code and can fail to build on some platforms; the README
  documents the Ubuntu fix (gcc, g++, python3-dev) — [forgi GitHub](https://github.com/ViennaRNA/forgi)
- bpRNA (Danaee et al., *Nucleic Acids Research* 2018) parses RNA structures, pseudoknots included,
  into a description of all loops, stems and related features. Its outputs are a multi-bracket
  dot-bracket representation, a **structure array** giving a single-character identifier for each
  nucleotide's structure type, and a **structure type file** with detailed per-feature records — [bpRNA, PubMed 29746666](https://pubmed.ncbi.nlm.nih.gov/29746666/); [bpRNA preprint full text](https://www.biorxiv.org/content/10.1101/271759.full.pdf)
- bpRNA's single-letter codes include S for stems, H for hairpin loops, B for bulges and X for
  external loops; external loops are similar to multiloop branches except that they do not form a
  closed cycle connected by common flanking base pairs — [bpRNA help page](https://bprna.cgrb.oregonstate.edu/help.php)
- In bpRNA, strands participating in pseudoknots are labelled in the structure array by their
  loop-type in the structure that results from removing the pseudoknots; PK base pairs are selected
  by dynamic programming and the remaining segments defined as pseudoknots — [bpRNA preprint](https://www.biorxiv.org/content/10.1101/271759.full.pdf)
- IRESpy's authors state that loop, bulge and hairpin statistics were studied in prior work but
  "none were found to have significant predictive value," and they are absent from the final model — [IRESpy, PMC6664791](https://pmc.ncbi.nlm.nih.gov/articles/PMC6664791/)

### Direct verification (our own run, not literature)
Installed forgi 2.2.3 into a scratch directory (project venv untouched) and ran it on a folded
1000 nt sequence:

```python
import forgi.graph.bulge_graph as fgb, RNA
db, mfe = RNA.fold(seq)                       # or our existing circular fold
bg = fgb.BulgeGraph.from_dotbracket(db)
es = bg.to_element_string(with_numbers=False) # one char per nucleotide
```

- Measured: **0.0418 s** per call at 1000 nt (mean of 5), including graph construction.
- Element alphabet actually returned: `s` stem, `h` hairpin loop, `i` interior loop / bulge,
  `m` multiloop segment, `f` 5' unpaired tail, `t` 3' unpaired tail.
- On the test sequence: 73 stems, 44 interior-loop elements, 20 hairpins, 37 multiloop segments,
  1 `f`, 1 `t`.

### Suggested fixed-length vectorisation (≈ 35–45 columns, safe for n=1686)
1. **Composition (6 cols):** fraction of nucleotides in each of `s h i m f t`.
2. **Element counts (6 cols):** number of elements of each type, plus counts normalised by length.
3. **Element size statistics (≈ 18 cols):** mean / max / std of element length for stems, hairpins,
   interior loops and multiloop segments.
4. **Stem topology (≈ 6 cols):** longest stem, number of stems ≥ 5 bp, mean stem length, number of
   helices per 100 nt, multiloop branch-degree mean and max (from `bg.defines` / `bg.edges`).
5. **Asymmetry (2 cols):** for interior loops, mean |left − right| strand-length difference — this
   separates true bulges (asymmetric) from symmetric internal loops, which bpRNA distinguishes as
   B vs I but forgi lumps into `i`.

This stays well under 50 columns. Resist the temptation to emit per-position one-hot element
encodings — that is a 6 × L matrix and would be hundreds to thousands of columns against 1686
training rows.

### Inferences
- bpRNA is a Perl script operating on `.ct`/dot-bracket files; forgi is a Python library importable
  in-process. For a 1–3 hour implementation window, forgi is the clearly better choice — the only
  thing bpRNA adds that forgi does not is the explicit bulge-vs-internal-loop (B vs I) and the
  pseudoknot labelling, and the asymmetry feature above recovers most of the former.
- Because our assay is circular, note a real pitfall: forgi parses a plain dot-bracket with no
  notion of circularity, so it will always report an `f` and a `t` element at the ends of a circular
  fold's dot-bracket, which are artefacts of linear representation rather than real exterior tails.
  Either drop the `f`/`t` features in the circular variant, or rotate the sequence so the
  representation's seam falls inside a long unpaired run.

### Gaps
- No published quantitative figure for how much loop-type composition features add to any IRES or
  translation-initiation model. IRESpy's negative statement is qualitative ("no significant
  predictive value") and gives no numbers.
- I did not find the complete bpRNA letter table in retrievable text (the search returned S, H, B, X
  but not the internal-loop and multiloop letters), so the full code set is unconfirmed here.

---

## Q2. Pseudoknots: which predictors are practical, what they cost, and whether a PK call is informative

### Takeaway
The biology is strong — the HCV-like type III IRES pseudoknot is a well-characterised functional
element — but the tooling is the weakest link in this entire catalogue: the classical IPknot is
cubic-time and its own authors call it difficult to use beyond 1000 bases, which is exactly our
upper length. I would not spend tonight's 1–3 hours here.

### Cited Findings
- IPknot's expected-accuracy scoring uses base-pairing probabilities that take cubic time in
  sequence length, so its authors say it is "difficult to use for secondary structure prediction of
  sequences that exceed 1000 bases," even with a threshold-cut technique — [IPknot / LinearPartition-IPknot discussion, PMC8769711](https://pmc.ncbi.nlm.nih.gov/articles/PMC8769711); original [IPknot, Bioinformatics 2011, PMC3117384](https://pmc.ncbi.nlm.nih.gov/articles/PMC3117384)
- The newer IPknot variant replaces the BPP computation with LinearPartition, which is O(|x|) in
  both time and space, and "enables us to predict the secondary structure of sequences much longer
  than 1000 bases" — [PMC8769711](https://pmc.ncbi.nlm.nih.gov/articles/PMC8769711)
- The IPknot web server limits input to at most 1500 nt, and notes results return very quickly for
  sequences under 400 nt — [IPknot server, NAR Web Server issue](https://academic.oup.com/nar/article/40/W1/W29/1073833)
- Berry et al. (2010) report that the entirety of the HCV IRES pseudoknot element positions the
  initiation codon in the mRNA binding cleft of the 40S ribosomal subunit — [PubMed 20584896](https://pubmed.ncbi.nlm.nih.gov/20584896/)
- Lytle et al. (2002) report that stem-loops II and III and the pseudoknot of the HCV IRES are
  involved in the initial 40S binding step — [PMC112129](https://pmc.ncbi.nlm.nih.gov/articles/PMC112129)
- The pseudoknot and stem-loops IIId and IIIe are described as essential for IRES function, with the
  basal half of domain III and domain IV mapped to the 40S interaction — [PMC1370315](https://pmc.ncbi.nlm.nih.gov/articles/PMC1370315)
- A structural study reports that SII of the HCV IRES pseudoknot domain is not necessary for
  IRES–40S binding but is absolutely required for efficient translation activity — [PMC3209822](https://pmc.ncbi.nlm.nih.gov/articles/PMC3209822)
- Gritsenko et al. explicitly name poor in-silico handling of pseudoknots as one reason their
  structural features failed to predict IRES activity — [Gritsenko et al. 2017, PMC5630158](https://pmc.ncbi.nlm.nih.gov/articles/PMC5630158)

### Inferences
- The functional evidence is about *one specific, conserved, sequence-identifiable* pseudoknot in
  HCV-like IRESs. A generic "does a PK get predicted anywhere in this 300–1000 nt insert" flag is a
  very different quantity and there is no evidence it tracks IRES strength. Our library is unlikely
  to be dominated by HCV-like viral IRESs, and we are banned from homology search, so the one
  well-evidenced use of a PK call is also the one we cannot do.
- IPknot is not pip-installable as a Python library and would need a subprocess per sequence; at our
  length ceiling the classical version is borderline by its authors' own admission. This is a
  >1–3 hour task with a poor expected payoff.
- A cheaper proxy that stays inside ViennaRNA and that I would do instead: take the base-pair
  probability matrix we already compute and count **crossing pair candidates** — pairs (i,j) and
  (k,l) with i<k<j<l whose probabilities both exceed a threshold. ViennaRNA's MFE structure is
  nested by construction, but the *ensemble* BPP matrix is not, so crossing high-probability pairs
  are a legitimate pseudoknot-propensity signal computable with zero additional folding cost. This
  is my own construction; I found no publication validating it for IRES prediction, so label it
  speculative.

### Gaps
- No benchmark giving IPknot wall-clock seconds at 1000 nt was retrievable; the papers' timing
  tables were not in the fetched text. Cost is therefore characterised only asymptotically.
- No study was found that measures whether a predicted-pseudoknot indicator correlates with
  quantitative IRES activity in a high-throughput assay.

---

## Q3. Accessibility profiles: RNAplfold / RNAup opening energies and how to summarise them

### Takeaway
This is the best cost-to-value item in the catalogue: `pfl_fold_up` costs **0.085 s at 1000 nt**
(≈ 23 s for all 270 inference sequences) and accessibility/opening energy is the structural quantity
with the strongest published link to translation initiation of anything in this document — though
that evidence is largely bacterial and cap-dependent, not IRES-specific.

### Cited Findings
- A study computing accessibility with the partition-function method implemented in RNAplfold found
  its strongest signal in the opening energies of translation initiation sites, specifically
  positions **−30 to +18** relative to the start, correlating negatively with protein abundance at
  **Spearman Rs = −0.65**; this became the TIsigner tool — [PMC7641306](https://pmc.ncbi.nlm.nih.gov/articles/PMC7641306)
- Defining accessibility as the probability that no base in a region forms a base pair, around the
  start codon, one analysis found accessibility correlated with protein abundance at
  **Spearman ρ = 0.709** versus **0.554** for minimum free energy on the same dataset, and noted the
  result depended on the structural model used — [PMC8519471](https://pmc.ncbi.nlm.nih.gov/articles/PMC8519471)
- Work on synthetic GFP mRNAs found the correlation between protein abundance and predicted folding
  free energy is highest when the region includes **more than 30 nucleotides downstream** of the
  start codon — [PMC3964316](https://pmc.ncbi.nlm.nih.gov/articles/PMC3964316)
- In a eukaryotic in-vivo translation-efficiency study, accessibility was higher for highly
  translated mRNAs and lower for weakly translated mRNAs, but the authors conclude mRNA intrinsic
  structure is not a main driver of translation globally — [PMC5159526](https://pmc.ncbi.nlm.nih.gov/articles/PMC5159526)
- A review notes the relationships between mRNA folding and translation appear complex and involve
  opposite effects — [PMC6690192](https://pmc.ncbi.nlm.nih.gov/articles/PMC6690192/figure/F2)
- Gritsenko et al. did compute features "which captured local RNA accessibility and base pairing
  between regions of the RNA" on the Weingarten-Gabbay IRES library, and report these were weakly
  predictive alone with **R² below 0.02**, and did not improve on k-mer features — [PMC5630158](https://pmc.ncbi.nlm.nih.gov/articles/PMC5630158)

### Exact API (verified present in the installed ViennaRNA 2.8.0)
Confirmed available in `/Users/heorhii/KSEWinOmicsHackathon2026/.venv`: `RNA.pfl_fold`,
`RNA.pfl_fold_up`, `RNA.pfl_fold_cb`, `RNA.pfl_fold_up_cb`, and the flags `RNA.PROBS_WINDOW_BPP`,
`RNA.PROBS_WINDOW_UP`, `RNA.PROBS_WINDOW_UP_SPLIT`, `RNA.PROBS_WINDOW_PF`,
`RNA.PROBS_WINDOW_STACKP`; `fold_compound.probs_window` also exists.

```python
# unpaired probabilities for all windows up to size u, computed with
# max pair span L inside sliding window W  -> returns list[list[float]]
up = RNA.pfl_fold_up(seq, 30, 80, 40)   # measured 0.085 s at 1000 nt
# up[i][k] = probability that the k-mer ending at position i is unpaired
# opening energy = -RT * ln(up[i][k]),  RT = 0.6163 kcal/mol at 37 C
```

`RNA.pfl_fold(seq, W, L, cutoff)` returns the local base-pair probability list (measured 0.070 s at
1000 nt). Use `fc.probs_window(ulength, RNA.PROBS_WINDOW_UP, callback)` if you want the callback
form, which is the only way to combine window-based accessibility with a non-default model detail
set.

### Suggested summarisation (≈ 40–60 columns)
- Compute opening energy `dG_open[i][k] = -RT ln up[i][k]` for `k ∈ {5, 10, 20, 30}` (4 window sizes).
- Per `k`: mean, std, min, max, and 10th/25th/50th/75th/90th percentiles of `dG_open` across all `i`
  → 9 × 4 = 36 columns.
- Per `k`: the same mean over the 5' 60 nt, the core, and the 3' 60 nt → 3 × 4 = 12 columns. (Keep
  these even though we already have unpaired *probability* in 5'/3' windows: opening energy is
  log-scaled and far more sensitive in the strongly-paired tail, which is where the biology lives.)
- **Most accessible stretch:** for each `k`, the maximum of a sliding mean of `up` — a direct
  "is there a long single-stranded landing pad" feature.
- **AUG-anchored accessibility:** for each in-frame or any AUG in the insert, the mean `dG_open`
  over −30..+18 around it (the exact window the TIsigner result identifies), then aggregate over
  AUGs by min / mean / value-at-last-AUG. This is the single feature most directly motivated by the
  published numbers above.

### Inferences
- Opening energy is a monotone transform of the unpaired probability we already compute globally,
  so the *new* information is (a) the locality (window W/L restricts pair span, giving a genuinely
  different, more local structural picture than global folding), (b) the window-size sweep over `k`,
  and (c) the AUG anchoring. Features (b) and (c) are the ones worth building.
- Honest caveat the team should carry: the two strong correlations above (−0.65, 0.709) are for
  **cap-dependent initiation efficiency**, mostly in bacteria, not for IRES strength. The one study
  that measured accessibility features against a real high-throughput IRES library — Gritsenko —
  got R² < 0.02. Expect accessibility to help modestly at best.

### Gaps
- `pfl_fold_up` has no circular variant in ViennaRNA. For a circular assay the standard workaround is
  to concatenate the sequence with itself (or prepend/append L nt from the other end), compute on the
  doubled sequence, and read off the central copy. I found no documentation endorsing this, so it is
  our own construction; it at least removes the artificial end effects at the seam.

---

## Q4. Ensemble properties beyond the defect

### Takeaway
Ensemble diversity, centroid-vs-MFE agreement, MEA, positional entropy and stochastic sampling are
**all free given a partition function we already compute** — the measured 300/600/1000 nt timings with
and without them are indistinguishable. This is the highest-value-per-hour item tonight. `RNAheat` is
the one item to rule out: 91 s per 1000 nt sequence, ≈ 6.9 hours for the inference set.

### Cited Findings
- The ensemble mean base-pair distance can be computed from the pair probabilities as a sum over
  p_ij(1 − p_ij); the ViennaRNA Python example calls `mean_bp_distance()` after the partition
  function and prints it as "ensemble diversity" alongside the MFE structure's frequency — [ViennaRNA Python examples](https://www.tbi.univie.ac.at/RNA/ViennaRNA/doc/html/examples/python.html); [thermodynamics reference](https://www.tbi.univie.ac.at/RNA/ViennaRNA/doc/html/partfunc/thermodynamics.html)
- `fc.centroid()` is called after `fc.pf()` and returns a structure plus a distance; the same example
  computes an MEA structure with `fc.MEA()` and evaluates structures with `eval_structure` — [ViennaRNA Python examples](https://www.tbi.univie.ac.at/RNA/ViennaRNA/doc/html/examples/python.html)
- `heat_capacity()` is a `fold_compound` method whose optional arguments `T_min, T_max, T_increment,
  mpoints` default to 0.0, 100.0, 1.0 and 2; it is computed from the partition function by numeric
  differentiation and returns temperature (°C) / specific heat (kcal/(mol·K)) pairs — [thermodynamics reference](https://www.tbi.univie.ac.at/RNA/ViennaRNA/doc/html/partfunc/thermodynamics.html)
- `pbacktrack()` samples structures from the ensemble; examples call `fc.pbacktrack(100)` and can pass
  `RNA.PBACKTRACK_NON_REDUNDANT` for non-redundant samples, with a resume option taking a memory
  object from a previous call — [ViennaRNA Python examples](https://www.tbi.univie.ac.at/RNA/ViennaRNA/doc/html/examples/python.html)
- IRESpy's one surviving global structural feature is **QMFE**, a length-independent ratio of the
  predicted MFE to the MFE of randomised sequences (randomised with uShuffle, which preserves
  dinucleotide composition, e.g. 2000 iterations); the raw MFE itself was *excluded* for being
  correlated with sequence length — [IRESpy, PMC6664791](https://pmc.ncbi.nlm.nih.gov/articles/PMC6664791/)
- In IRESpy's combined model the structural features `U..`, `G(((` and QMFE rank above most global
  k-mers; a structural-features-only XGBoost (33 features) reached test **AUC 0.741**, global k-mers
  only 0.771, global k-mers + structural 0.775, and the full model 0.793 — [IRESpy, PMC6664791](https://pmc.ncbi.nlm.nih.gov/articles/PMC6664791/)

### What to implement (all verified present on `fold_compound` in the installed 2.8.0)
Confirmed by introspection: `pf`, `mean_bp_distance`, `ensemble_defect`, `centroid`, `MEA`,
`heat_capacity`, `pbacktrack`, `subopt`, `positional_entropy`, `probs_window`.

1. **Ensemble diversity** — `fc.mean_bp_distance()`, and `diversity / length`. Linear and circular.
   Free.
2. **Centroid vs MFE agreement** — `cs, dist = fc.centroid()`; features: the centroid distance
   itself, base-pair-level Hamming distance between centroid and MFE dot-brackets, difference in
   paired fraction, and `fc.eval_structure(cs) - mfe`. Free.
3. **MEA vs MFE agreement** — `fc.MEA()` with γ ∈ {1.0}; same three comparison features. Free.
4. **Positional entropy profile** — `fc.positional_entropy()` returns a per-position vector. We
   already have *positional Shannon entropy derived from the BPP matrix*, but this is ViennaRNA's own
   native computation; summarise as mean/std/quantiles plus 5'/core/3' means, and crucially the
   **length of the longest low-entropy run** (a proxy for "one big rigid domain" vs "diffuse
   structure"). ~15 columns. Free.
5. **Stochastic sampling** — `fc.pbacktrack(100, RNA.PBACKTRACK_NON_REDUNDANT)`. Measured at no
   measurable cost over `pf()` alone. Features: number of distinct structures in 100 samples, Shannon
   entropy of the sample multiset, mean pairwise base-pair distance among samples, mean distance from
   each sample to the MFE, std of per-sample free energy, and the fraction of samples within 1
   kcal/mol of the MFE. ~8 columns. This is the cleanest available measure of "is this a single
   well-defined fold or a smear", which is precisely the distinction Weingarten-Gabbay's two classes
   of element turn on.
6. **QMFE (z-score / p-value of the MFE)** — our strongest literature-backed single new scalar, and
   the only global structural feature that survived in IRESpy. Implement as: shuffle the sequence
   preserving dinucleotide composition (uShuffle, or `altschulEriksonDinuclShuffle`), fold N shuffles,
   and emit both the z-score `(MFE - mean_shuffled) / std_shuffled` and the empirical p-value. **Cost
   is N × an MFE fold**: at 1000 nt, `mfe()` is 1.307 s, so N=20 is 26 s/sequence → **2 hours for 270
   sequences. Expensive — flag clearly.** Mitigation: use N=10 and the much cheaper linear `mfe()`
   (not `pf()`), i.e. 13 s × 270 ≈ 1 hour, or precompute a length- and GC-conditioned null from a
   one-off larger simulation and score new sequences against that table at zero inference cost. The
   second option is what I would do, and it reduces the feature to a lookup.
7. **RNAsubopt band statistics** — `fc.subopt(100)` (100 = 1 kcal/mol in dacal/mol) costs 4.0 s at
   1000 nt, which *doubles* our per-sequence budget and returns an unbounded number of structures.
   Stochastic sampling (item 5) gives strictly more usable information for free. **Skip subopt.**
8. **RNAheat / melting profile** — `fc.heat_capacity(20.0, 60.0, 1.0, 2)` measured at **91.4 s per
   1000 nt sequence**, ≈ 6.9 hours for the inference set. **Rule out.** If the melting-behaviour idea
   is attractive, the cheap substitute is to run `pf()` at two or three temperatures via
   `md.temperature` (37, 45, 55 °C) and take deltas of MFE, EFE and paired fraction — that is 2–3×
   the `pf()` cost, i.e. 40–60 min for 270 sequences, still above budget but within reach if run
   offline for training and cached.

### Inferences
- Items 1–5 together add roughly 35–45 columns at essentially zero marginal compute, because they all
  ride on the partition function already in our pipeline. Implementing them is mostly plumbing and fits
  comfortably in 1–3 hours. Do these first.
- Circular versions are free too — the circular `pf()` with diversity, centroid and MEA measured
  3.863 s at 1000 nt against 4.269 s for the bare circular `pf()` (within run-to-run noise). Since the
  assay is circular, emit circular variants and circular-minus-linear deltas for every one of these,
  mirroring what we already do for MFE.
- IRESpy's numbers set a sober expectation: structure-only features reached AUC 0.741, but *adding*
  them to k-mers moved AUC from 0.771 to only 0.775. That is a +0.004 gain for an entire structural
  feature family. Structural features here are largely redundant with composition.

### Gaps
- No published evidence at all on whether ensemble diversity, centroid-vs-MFE agreement, or sampling
  dispersion predicts IRES activity. These are **plausible but unmeasured** for this task. Their case
  rests entirely on being free.
- The ViennaRNA documentation pages under `tbi.univie.ac.at/RNA/ViennaRNA/refman/` returned HTTP 404
  during this research; the `doc/html/` paths worked. API details above were therefore verified
  directly against the installed 2.8.0 library rather than taken from docs alone.

---

## Q5. Structural domain / module detection relevant to IRES

### Takeaway
Domain-level detection (picornaviral II/IV/V/VI, HCV domain II, the Yn-Xm-AUG motif) is essentially
a homology problem, and homology search is explicitly off the table at inference. What remains
legitimate is *sequence-motif* detection, which is cheap, plus GNRA-tetraloop scanning conditioned on
predicted hairpin context — and for these the evidence is structural-biology evidence about specific
viruses, not quantitative evidence about assay strength.

### Cited Findings
- Weingarten-Gabbay et al. (*Science* 2016) report that **two classes of functional elements** drive
  cap-independent translation: (i) highly structured elements and (ii) unstructured elements acting
  through a short sequence motif; they also find many 5′UTRs can attract the ribosome by Watson–Crick
  base pairing with the 18S rRNA — [Weingarten-Gabbay et al. 2016](https://www.wisdom.weizmann.ac.il/~eran/gabbay_science_2016.pdf)
- Gritsenko et al. identify pyrimidine-rich sequence features resembling known ITAF binding motifs as
  predictive across human and viral IRESs, and report that **positions of ITAF binding sites relative
  to the AUG** are important determinants of activity; validation on hundreds of fully designed
  synthetic oligos confirmed a positive relationship between the number of short IRES elements and
  activity — [PMC5630158](https://pmc.ncbi.nlm.nih.gov/articles/PMC5630158)
- For HCV, the basal half of domain III (including the pseudoknot and stem-loops IIId/IIIe) carries
  the major 40S binding site, while apical domain III binds eIF3 — [PMC1370315](https://pmc.ncbi.nlm.nih.gov/articles/PMC1370315); [PMC2905755](https://pmc.ncbi.nlm.nih.gov/articles/PMC2905755)
- Stem-loop IIId was classically held to be required for 40S/IRES complex formation, but
  translationally deficient loop-IIId mutants still bind the 40S subunit, so IIId may be needed for a
  later rearrangement rather than binding itself — [PMC4756818](https://pmc.ncbi.nlm.nih.gov/articles/PMC4756818)
- Gritsenko et al. note their 174 nt test sequences may have been too short to form complex
  structures, that IRESs may form dynamic structures altered by ITAF binding, and that in-silico
  prediction handles pseudoknots poorly — [PMC5630158](https://pmc.ncbi.nlm.nih.gov/articles/PMC5630158)

### What is actually implementable tonight (1–3 h, all sequence-only)
- **Yn-Xm-AUG (the type II picornaviral signature):** scan for a pyrimidine tract (≥ 8 of 10
  pyrimidines), then a spacer of ~15–25 nt, then an AUG. Emit: whether any such arrangement exists,
  how many, the best tract purity, the spacer length of the best hit, and its distance from the
  insert end. ~6 columns, negligible cost. This is the one "domain" element reducible to a regex, and
  the Gritsenko result on pyrimidine-rich features and AUG-relative position is the closest thing to
  direct support it has.
- **Polypyrimidine tract statistics independent of AUG:** longest pyrimidine run, number of runs ≥ 8,
  total pyrimidine fraction in each third. ~8 columns. Cheap and the best-supported motif family in
  this entire document.
- **GNRA tetraloop, structure-conditioned:** regex `G[ACGU][AG]A` is trivially cheap but almost
  meaningless alone (expected ~L/64 hits by chance). The informative version requires the fold: count
  GNRA matches **that sit in a predicted hairpin loop of exactly 4 nt**, which is a one-line
  intersection with the forgi `h` elements from Q1. Emit count, count per 100 nt, and whether the
  enclosing stem is ≥ 5 bp. ~4 columns, free given Q1.
- **18S rRNA complementarity:** Weingarten-Gabbay's Watson–Crick/18S finding is tempting, but
  computing it requires the 18S sequence — which is a fixed constant, not a database lookup or an
  alignment of our sequence against a corpus, so it arguably stays within the inference contract.
  Confirm with the team whether a hard-coded 18S constant counts as "no homology search" before
  building it.

### Inferences
- Detecting "domain V of an EMCV-like IRES" from a 300–1000 nt insert with no taxonomy and no
  homology search is not an evening's work and probably is not possible at all; these domains are
  defined by covariation models (Rfam CMs), which is exactly the homology machinery we are barred
  from. I recommend dropping domain detection entirely and spending the time on Q3 and Q4.
- The Weingarten-Gabbay two-class finding (structured vs short-motif) is the most actionable
  conceptual result for us: it argues for features that *measure how structured* a sequence is
  (Q4's ensemble dispersion, QMFE) in combination with motif counts, rather than features that try to
  identify which known IRES family a sequence belongs to.

### Gaps
- I found no quantitative, published effect size for GNRA-tetraloop presence on IRES strength in any
  high-throughput assay. Treat as speculative.
- The "55,000 oligo" figure often cited for the Weingarten-Gabbay library was not confirmed by any
  source retrieved here; do not quote a library size.

---

## Q6. Which of the above have published quantitative evidence, and which are speculative

### Takeaway
Honest summary: **no structural feature family in this document has strong published quantitative
evidence of predicting IRES activity.** The two studies that actually measured it on high-throughput
IRES data found structure features weakly predictive (R² < 0.02 standalone in Gritsenko) and nearly
redundant with k-mers (+0.004 AUC in IRESpy). The accessibility evidence is strong but comes from
cap-dependent initiation in other systems. Proceed because the compute is free, not because the
literature promises a win.

### Evidence tiering

**Tier 1 — measured on an actual high-throughput IRES library (weak, but real, results):**
- Accessibility and inter-region base-pairing features: **R² < 0.02** standalone, no improvement over
  k-mers alone, on the Weingarten-Gabbay library — [Gritsenko et al. 2017, PMC5630158](https://pmc.ncbi.nlm.nih.gov/articles/PMC5630158). Their k-mer baseline for comparison: test **R² = 0.18, Pearson r = 0.429, Spearman ρ = 0.297, AUC-ROC = 0.77, AUC-PR = 0.40**.
- QMFE (MFE z-score vs dinucleotide-shuffled controls) and paired/unpaired triplet features: in the
  top-ranked features of IRESpy's combined model; structural-only model **AUC 0.741**, but adding
  structure to k-mers moved AUC only **0.771 → 0.775** — [IRESpy, PMC6664791](https://pmc.ncbi.nlm.nih.gov/articles/PMC6664791/)
- Loop / bulge / hairpin statistics: explicitly tested in prior work and reported to have **no
  significant predictive value**; excluded from IRESpy's final model — [IRESpy, PMC6664791](https://pmc.ncbi.nlm.nih.gov/articles/PMC6664791/)
- Raw MFE: excluded by IRESpy for being confounded with sequence length — [IRESpy, PMC6664791](https://pmc.ncbi.nlm.nih.gov/articles/PMC6664791/). **Directly relevant to us: our inserts span 300–1000 nt, so any raw energy feature is partly a length feature. Length-normalised and shuffle-normalised versions are the defensible ones.**

**Tier 2 — strong quantitative evidence for translation initiation, but not for IRES:**
- Start-codon-proximal opening energy, positions −30..+18: **Spearman −0.65** with protein abundance — [PMC7641306](https://pmc.ncbi.nlm.nih.gov/articles/PMC7641306)
- Start-region accessibility vs MFE: **ρ = 0.709 vs 0.554** — [PMC8519471](https://pmc.ncbi.nlm.nih.gov/articles/PMC8519471)
- Window should extend **>30 nt downstream** of the start — [PMC3964316](https://pmc.ncbi.nlm.nih.gov/articles/PMC3964316)
- Counter-evidence in eukaryotes: structure is "not a main driver of translation globally" — [PMC5159526](https://pmc.ncbi.nlm.nih.gov/articles/PMC5159526); relationships are complex with opposite effects — [PMC6690192](https://pmc.ncbi.nlm.nih.gov/articles/PMC6690192/figure/F2)

**Tier 3 — strong mechanistic/structural biology, no quantitative link to assay strength:**
- HCV pseudoknot positions the initiation codon in the 40S mRNA cleft — [PubMed 20584896](https://pubmed.ncbi.nlm.nih.gov/20584896/); SII required for efficient translation but not for 40S binding — [PMC3209822](https://pmc.ncbi.nlm.nih.gov/articles/PMC3209822); stem-loops II/III and the PK in initial 40S binding — [PMC112129](https://pmc.ncbi.nlm.nih.gov/articles/PMC112129)
- Two classes of cap-independent elements, structured vs short-motif — [Weingarten-Gabbay et al. 2016](https://www.wisdom.weizmann.ac.il/~eran/gabbay_science_2016.pdf)

**Tier 4 — plausible but, as far as this research found, entirely unmeasured for IRES activity:**
- Ensemble diversity / mean base-pair distance
- Centroid-vs-MFE and MEA-vs-MFE agreement
- Stochastic-sampling dispersion statistics
- ViennaRNA native positional entropy profile summaries
- Crossing-base-pair pseudoknot propensity from the BPP matrix (my own construction)
- Melting-profile features
- Structure-conditioned GNRA tetraloop counts
- Circular-context versions of any of the above (no literature exists on circRNA-context structural
  features for IRES activity that this research surfaced)

### Column-count risk against n = 1686
With 1686 training examples, the recommended set totals roughly:
forgi loop-type ≈ 40, accessibility ≈ 55, ensemble ≈ 40, motif ≈ 18 → **≈ 150 new columns**, doubled
if every one gets a circular variant plus a circular-minus-linear delta → **up to ~400**. That is
roughly a 1:4 column-to-row ratio, which is where tree ensembles start to overfit noticeably and
where a single shared folding artefact can be laundered into apparent signal. Concrete mitigations:
emit the families behind separate flags so each can be ablated independently; prefer circular-only
plus delta over shipping linear, circular and delta for everything; and gate each family on its own
LOFO/OOF result rather than adding all 150 at once.

### Gaps
- I found no study that measures structural features against **circular** RNA IRES activity
  specifically. Every quantitative result cited here is from linear reporter constructs. Since our
  assay is circular, the transfer of even the weak published effects is unverified.
- Gritsenko's exact structural feature definitions live in supplementary S1 Text, which was not
  retrievable; so I cannot say precisely which accessibility parameterisation produced the R² < 0.02,
  and it is possible a better parameterisation does better.
- IRESpy's methods are internally inconsistent about whether PMFE came from UNAfold-3.9 or RNAfold,
  and the paper does not reconcile this — [IRESpy, PMC6664791](https://pmc.ncbi.nlm.nih.gov/articles/PMC6664791/). The QMFE formula is garbled in the retrievable page text, so our implementation should follow the stated *description* (ratio/rank of real MFE against dinucleotide-preserving shuffles) rather than attempting to reproduce the printed equation.
