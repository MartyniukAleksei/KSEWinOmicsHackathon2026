# Feature sets of published IRES predictors, and our gap list

Scope note: all performances below come from **linear bicistronic reporter assays** unless the
entry says otherwise. Two entries (DeepCIP, IRESeek) use the circular arm of the
Weingarten-Gabbay screen, which is the closest to our assay, but still at a single fixed insert
length of 174 nt in one cell line, not 300–1000 nt in three cell types.

## IRESpy: exact feature set, performance, training set

### Takeaway
IRESpy is XGBoost on 5,780 features that are **all k-mer counts** (340 global for k = 1–4 plus
5,440 local k-mers in 20-nt windows with 10-nt overlap), with an optional 33-feature structural
block: one QMFE (dinucleotide-shuffle-normalised MFE) plus 32 sequence/structure triplets. Test
AUC 0.793 on 173-nt inserts from the Weingarten-Gabbay linear bicistronic screen.

### Cited Findings
- Sequence features are tabulated k-mer word frequencies; k = 1–4 gives 4 + 16 + 64 + 256 = 340 global features, each count divided by sequence length — [IRESpy, BMC Bioinformatics 2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC6664791/)
- Local k-mers are computed in **20-base windows with 10-base overlap starting at the 5′ end**, giving 5,440 local features; global + local = 5,780 — [IRESpy](https://pmc.ncbi.nlm.nih.gov/articles/PMC6664791/)
- **QMFE** = predicted MFE of the sequence normalised against MFE of randomised sequences, as an empirical p-value QMFE = (n+1)/(N+1), where N is the number of randomisations and n the number of shuffles with MFE ≤ the original. Randomisation is **dinucleotide-preserving via uShuffle, ~2,000 iterations**; PMFE computed with UNAfold-3.9 (methods also mention RNAfold) — [IRESpy](https://pmc.ncbi.nlm.nih.gov/articles/PMC6664791/)
- **Triplet (hybrid sequence/structure) features**: each base labelled paired "(" or unpaired "." in the predicted structure; 8 possible 3-position structure patterns × 4 identities of the centre base = **32 triplet features**, normalised by total triplet count — [IRESpy](https://pmc.ncbi.nlm.nih.gov/articles/PMC6664791/)
- Training set: Weingarten-Gabbay et al. native sequences, 20,872 subsequences, 2,129 IRES (activity > 600) vs 18,743 non-IRES (~1:8.6); **all share a 173-base insert length**; 90/10 train/validation split — [IRESpy](https://pmc.ncbi.nlm.nih.gov/articles/PMC6664791/)
- Independent test set: 116 IRES from IRESite (52 viral, 64 cellular) vs 51 housekeeping-gene 5′UTRs; plus 202 highly structured non-IRES RNAs (rRNA, group I/II introns, RNase P, tmRNA, tRNA) at <40% identity — [IRESpy](https://pmc.ncbi.nlm.nih.gov/articles/PMC6664791/)
- Performance: full k-mer model test AUC **0.793** (train 0.947); global k-mers only 0.771; global k-mers + structure 0.775; **structure alone (33 features) 0.741** — [IRESpy](https://pmc.ncbi.nlm.nih.gov/articles/PMC6664791/)
- SHAP top features are U-rich k-mers: U, UU, UUU, UUUU, CU, UGU — higher frequency pushes toward IRES; GA frequency pushes away. Local features U_121–U_161 also support IRES calls — [IRESpy](https://pmc.ncbi.nlm.nih.gov/articles/PMC6664791/)
- Structural features that rank highly: triplets "U..", "G(((", "U...", "A...", "A..(" and QMFE, which the authors say outrank most global k-mers — [IRESpy](https://pmc.ncbi.nlm.nih.gov/articles/PMC6664791/)
- A later evaluation reports IRESpy at 77.8% accuracy on its own independent sets but says it "has poor prediction ability" on independently constructed test sets — [DeepIRES, Brief Bioinform 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11375421/)

### Inferences
- The only structural quantity IRESpy found competitive with k-mers is **QMFE**, i.e. MFE *normalised against a dinucleotide-shuffled background*, not raw MFE. Raw MFE and raw MFE/nt (which we have in the 14 ViennaRNA fields) are not the same feature and empirically carry less signal.
- Structure contributed almost nothing on top of k-mers (0.771 → 0.775 AUC). The honest reading is that sequence composition dominates and the structural block is a ~0.004 AUC effect in their hands.
- Their local k-mer grid (20 nt / 10 nt overlap across the whole insert) is far finer than our two 120-nt end windows, and their own SHAP picks out windows in the middle-to-3′ region (U_121–U_161 of a 173-nt insert, i.e. the last ~30%).

### Gaps
- Table 1 (accuracy/Sn/Sp/precision/MCC vs IRESPred) is an image and its values could not be read.
- No public code repository or license for IRESpy was found; the tool is distributed as a Shiny app (irespy.shinyapps.io). Feature-extraction source is therefore not readable — it would have to be reimplemented from the paper text (which is sufficient for everything above).
- The paper is internally inconsistent about validation vs testing AUC, and about tree depth (Results: 1,281 trees, depth 6; Methods: max_depth = 5).

## IRESfinder: feature representation

### Takeaway
IRESfinder is a logistic regression on **19 "framed" k-mer features** trained only on the human
portion of the Weingarten-Gabbay screen. No primary paper text was retrievable; all details are
second-hand, and the exact framed-k-mer construction is unconfirmed.

### Cited Findings
- "IRESfinder selects human IRESs as training datasets; it is based on a logistic regression (LR) model with 19 framed features" — [DeepIRES](https://pmc.ncbi.nlm.nih.gov/articles/PMC11375421/)
- "IRESfinder ... uses only the human genome part of the Weingarten-Gabbay et al. dataset and implements a logit model with framed kmer features to predict cellular IRES" — [IRESpy](https://pmc.ncbi.nlm.nih.gov/articles/PMC6664791/)
- Criticised as trained only on cellular IRES and, being a transformed linear model, unlikely to capture non-linear relationships — [IRESpy](https://pmc.ncbi.nlm.nih.gov/articles/PMC6664791/)
- DeepIRES reports IRESfinder works only for human IRES and did not perform well on independent testing datasets — [DeepIRES](https://pmc.ncbi.nlm.nih.gov/articles/PMC11375421/)
- In the IRESeek circRNA benchmark IRESfinder scores **AUROC 0.4492**, i.e. below chance on circRNA IRES — [IRESeek, NAR Genom Bioinform 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12754787/)
- Repository `xiaofengsong/IRESfinder` is a Python package for identifying IRES in eukaryotic cells; its GitHub license field is **null — no license specified** — [GitHub API](https://api.github.com/repos/xiaofengsong/IRESfinder)

### Inferences
- "Framed k-mer" in this literature means k-mer counts computed **in reading frame / in fixed positional frames relative to an anchor**, which is a positional k-mer variant of the same family as IRESpy's local k-mers and Gritsenko's windows. With only 19 features it is a heavily pre-selected subset, so there is no large new feature family here — the idea is positional framing, which we are missing.
- Its below-chance AUROC on circRNA means IRESfinder's specific 19 features should not be treated as transferable to our setting even if we could recover them.

### Gaps
- The primary IRESfinder paper (Zhao et al., J Genet Genomics 2018) could not be retrieved; the identity of the 19 features, the frame definition, and the k values remain unknown from sources read. Reading `xiaofengsong/IRESfinder` source directly would settle it.
- No license on the repo means vendoring it is legally unsafe for a pharma partner (no license = all rights reserved).

## DeepCIP: the one tool in our exact context (circRNA IRES)

### Takeaway
DeepCIP is a two-branch model on **174-nt windows**: one-hot sequence into an S-LSTM, plus a GCN
over an RNAplfold base-pair-probability graph, fused and ensembled. AUROC 0.723 / AUPRC 0.697 on
its circRNA independent test set. The repo ships checkpoints but its core is **compiled `.so`
binaries with no license file** — practically a black box we cannot vendor.

### Cited Findings
- Input: one-hot (A/T/U/C/G) L×4 matrix with **L = 174**; k-mers appear only in the XGBoost baseline, not in DeepCIP itself — [DeepCIP preprint](https://www.biorxiv.org/content/10.1101/2022.10.03.510726v2.full)
- Structure branch: **RNAplfold (ViennaRNA 2.5.1) with W = 150, c = 1e-3, --noLP**; graph has covalent backbone edges of weight 1 and hydrogen-bond edges weighted by pairing probability — [DeepCIP preprint](https://www.biorxiv.org/content/10.1101/2022.10.03.510726v2.full)
- Sequence branch: S-LSTM, window size 3, 9 time steps, with a sentence-level node for the whole sequence. Structure branch: 3 stacked GCN layers + global sum pooling. Fusion: concatenate, sigmoid — [DeepCIP preprint](https://www.biorxiv.org/content/10.1101/2022.10.03.510726v2.full)
- Ensemble of three fusion models trained on different negative-downsampled subsets, equal-weight soft voting, threshold 0.5 — [DeepCIP preprint](https://www.biorxiv.org/content/10.1101/2022.10.03.510726v2.full)
- Data: 4,582 circIRES oligos before filtering; negatives are eGFP(−) oligos with linear IRESs (1,639) excluded from negatives, filtered on promoter activity ≥ 0.2 and splicing ≤ −2.5; after filtering **4,531 positives / 9,616 negatives**. Independent test 582 positives (100% BLAST match to CircAtlas or Viruscircbase) + 582 random negatives; training 3,949 / 9,034, downsampled into three balanced subsets — [DeepCIP preprint](https://www.biorxiv.org/content/10.1101/2022.10.03.510726v2.full)
- Ground-truth set: 10 human + 4 Drosophila experimentally verified circRNA IRESs; at threshold 0.5 DeepCIP flags **6/10 human and 1/4 Drosophila** — [DeepCIP preprint](https://www.biorxiv.org/content/10.1101/2022.10.03.510726v2.full)
- Performance: **AUROC 0.723, AUPRC 0.697** on the independent test set; ACC 0.646, SP 0.512, SN 0.780, precision 0.615, MCC 0.303 — [DeepCIP preprint](https://www.biorxiv.org/content/10.1101/2022.10.03.510726v2.full)
- The authors explicitly note the training data are **all 174 nt, so real circRNA IRESs of other lengths are not covered** — [DeepCIP preprint](https://www.biorxiv.org/content/10.1101/2022.10.03.510726v2.full)
- CLI: mode 1 uses a **default window size 174 with step 50**; mode 2 lets you select a circRNA region; output is a CSV of scores against a `-c` threshold (default 0.5) — [DeepCIP README](https://github.com/zjupgx/DeepCIP)
- Repo file tree: `DeepCIP.py`, `compiles/*.so` (GCN, S_LSTM, create_graph_data, dataset, fusion_gnn, utils — **compiled binaries, not source**), nine `.ckpt` checkpoints under `model/`, `utils/rna_onehot.npy`, `utils/rna_vocab_dict1.npy`, and the processed train/test FASTA + label `.npy` files. **No LICENSE file** — [GitHub API tree](https://api.github.com/repos/zjupgx/DeepCIP/git/trees/main?recursive=1)
- A later group states DeepCIP lacks "publicly available implementation and reproducible training code," which they say hinders comparison and progress — [IRESeek](https://pmc.ncbi.nlm.nih.gov/articles/PMC12754787/)

### Inferences
- **DeepCIP is a black box for our purposes.** Its model code is shipped as `.so`, so there is no readable feature extraction and no clean way to tap penultimate-layer embeddings; and with no license file the default is all-rights-reserved, which is a hard stop for a pharma partner. Its *output score* could be used as a single feature by running the CLI over each insert in 174-nt windows and aggregating (max / mean / top-k), but that is a dependency on an unlicensed binary and should be treated as a last resort rather than a feature source. Given it already failed on our-style sequences (AUROC 0.72, SP 0.51) and we have RNA-FM showing no gain, expected value is low.
- The two reusable ideas from DeepCIP are licence-free because they are just ViennaRNA calls we can make ourselves: (a) **RNAplfold W=150 c=1e-3 --noLP** local pair probabilities as the structural representation of choice for circRNA IRES, and (b) **174-nt sliding windows at step 50** as the way to handle length mismatch.
- `process_data/seq/*.fa` plus `process_data/label/*.npy` in the repo are the labelled 174-nt circRNA screen sequences. These are *labels from a different assay*, not features; they could serve as an external positive set for motif discovery, but using them as labels would be assay-mismatched.

### Gaps
- `rna_vocab_dict1.npy` suggests a tokenisation vocabulary beyond plain one-hot; the preprint says one-hot and the search snippet mentioned word2vec. Sources conflict on whether a learned k-mer embedding is used. Not resolvable without reading the `.so` or the published version.
- The published version (Comput Biol Med 2023, PMID 37542919) is paywalled and was not read; numbers above are from the preprint and may differ.

## DeepIRES: architecture, inputs, performance

### Takeaway
DeepIRES is one-hot in, dilated CNN + BiGRU + self-attention, on **fixed 174-nt** inputs, trained
on the linear arm of the same screen. Internal test AUROC 0.868, but it scores **0.584 AUROC on
the circRNA benchmark** — i.e. near-useless in our context.

### Cited Findings
- Input: one-hot, L×4 with **L fixed at 174 nt**; no learned k-mer embedding (k-mer features k = 1–4, 340 dims, were used only for the conventional ML baselines) — [DeepIRES](https://pmc.ncbi.nlm.nih.gov/articles/PMC11375421/)
- Architecture: two residual blocks each with two dilated 1D convolutions of different kernel sizes (dilation 1 then 2), BN + dropout + ReLU, skip connections; BiGRU; self-attention; dense sigmoid — [DeepIRES](https://pmc.ncbi.nlm.nih.gov/articles/PMC11375421/)
- Training data: Weingarten-Gabbay ~55,000 designed sequences, synthetic removed, promoter activity > 0.2 and splicing < −2.5 removed, CD-HIT-EST at 0.8; final **18,527 sequences (1,917 positive at activity > 600 / 16,610 negative, ~1:9)**, 90/10 split with 10-fold CV — [DeepIRES](https://pmc.ncbi.nlm.nih.gov/articles/PMC11375421/)
- Performance: 10-fold CV balanced ACC 0.763, AUROC 0.843, MCC 0.377, F1 0.430, AUPR 0.546; internal balanced test Sn 72.12%, Sp 82.81%, ACC 77.46%, MCC 0.5531, F1 0.7618, **AUROC 0.8680** — [DeepIRES](https://pmc.ncbi.nlm.nih.gov/articles/PMC11375421/)
- Independent sets: 52 IRES / 52 non-IRES (40 pairs from IRESfinder's set, rest from Wellensiek et al. 2013), plus core and 5′UTR sets of 13/13 each. On 40 newly validated IRESs from 2020–2022 literature DeepIRES identified 35, vs 17 for IRESpy and 16 for IRESfinder — [DeepIRES](https://pmc.ncbi.nlm.nih.gov/articles/PMC11375421/)
- On the circRNA benchmark DeepIRES scores **AUROC 0.5838** — [IRESeek](https://pmc.ncbi.nlm.nih.gov/articles/PMC12754787/)

### Inferences
- DeepIRES contributes **no engineered features at all** — it is one-hot end-to-end. Its only transferable lesson is negative: a deep model trained on the linear 174-nt arm does not transfer to circRNA, which is consistent with our own finding that frozen RNA-FM embeddings bought no rank correlation among actives.

### Gaps
- No absolute AUROC/AUPRC on the independent sets (only relative gains over IRESfinder/IRESpy); final hyperparameters are in Table S1, not read.
- DeepIRES license/repo not confirmed; a GitHub search surfaced only `a96123155/IRES_Prediction_Design` (GPL-3.0), which is a different project — [GitHub search](https://api.github.com/search/repositories?q=IRESpy+OR+DeepIRES+IRES+prediction)

## IRESPred and other older tools (PRETA, VIPS, IRSS)

### Takeaway
IRESPred's 35 features are **8 UTR/structure features + 27 RPISeq ribosomal-protein interaction
probabilities** — the only tool here with a non-k-mer feature family. It is trained on 189
IRESite positives vs 189 housekeeping/CDS negatives, reports 75.5% accuracy with no AUC, and the
numbers are selection-biased. **No tool called PRETA was found in this literature.**

### Cited Findings
- IRESPred's 8 general features: UTR length; number of upstream AUGs; counts of hairpin, external, internal, multi- and total loops in the predicted secondary structure; folding energy — all from **RNAfold 2.1.8 (ViennaRNA)** — [IRESPred, Sci Rep 2016](https://pmc.ncbi.nlm.nih.gov/articles/PMC4893748)
- The remaining 27 features are one predicted interaction probability per UTR for each of 27 **small-subunit ribosomal proteins**, computed with the standalone **RPISeq** tool (predicts RNA-protein interaction from sequence alone), human ribosomal proteins only — [IRESPred](https://pmc.ncbi.nlm.nih.gov/articles/PMC4893748)
- Classifier: SVM (LibSVM 3.12), parameters by swarm optimisation + 10-fold CV. **The paper describes no k-mer or GC-content features.** — [IRESPred](https://pmc.ncbi.nlm.nih.gov/articles/PMC4893748)
- Training data: 189 IRESite positives (58 human, 58 other eukaryotic, 73 viral; cellular = full 5′UTRs from GenBank, viral cut by IRESite coordinates) vs 189 negatives (97 housekeeping 5′UTRs, 46 cellular CDS, 46 viral CDS); 378 sequences in five random balanced 50/50 splits — [IRESPred](https://pmc.ncbi.nlm.nih.gov/articles/PMC4893748)
- Performance (deployed Model 1, its own test set): ACC 75.51%, Sn 75.75%, Sp 75.25%, precision 75.75%, MCC 0.51; **AUC not reported**; CV accuracy for the same model only 63.54%. Model selection was on test-set results, so headline figures are optimistic — [IRESPred](https://pmc.ncbi.nlm.nih.gov/articles/PMC4893748)
- Web server limited to max 10 sequences per run — [DeepIRES](https://pmc.ncbi.nlm.nih.gov/articles/PMC11375421/)
- VIPS predicts secondary structure then **aligns it to known IRES structures with RNA Align**; viral only. IRSS likewise uses RNALfold structure alignment. Both web servers are no longer available — [IRESpy](https://pmc.ncbi.nlm.nih.gov/articles/PMC6664791/); [DeepIRES](https://pmc.ncbi.nlm.nih.gov/articles/PMC11375421/)
- IRESPred scored 70.89% accuracy on its study data vs 51.87% for VIPS — [IRESPred](https://pmc.ncbi.nlm.nih.gov/articles/PMC4893748)

### Inferences
- VIPS/IRSS are **structure-homology** methods: they align the folded candidate to a library of known IRES structures. That is a database lookup at inference and is therefore out of scope for us under the "no homology search at inference" constraint.
- IRESPred's loop-type counts (hairpin / internal / multi / external / total) and upstream-AUG count are cheap, license-free ViennaRNA-derived features we should confirm we have. Its RPISeq block is sequence-derivable in principle (RPISeq scores RNA-protein pairs from sequence features alone, and the 27 ribosomal protein sequences are a fixed constant, not a lookup per query), but it means vendoring RPISeq, whose license was not established, and the 27 outputs are likely near-collinear functions of our existing nucleotide composition.

### Gaps
- The identity of the 27 SSRPs is in Table S6, not read.
- **No tool named PRETA appears anywhere in the IRES prediction literature searched.** Two independent searches returned nothing. Either the name is wrong, it belongs to a different field, or it is very obscure. Flagging this rather than guessing.
- IRESPred sequence length distributions are not reported, so the length mismatch with our inserts cannot be quantified for this tool.

## IRESbase, IRESite, and whether they can supply motifs or a positive set

### Takeaway
IRESite is ~125–189 curated IRESs with deep per-experiment annotation; IRESbase is larger (1,328
entries) and uniquely annotates **circRNA hosts** (2,191 circRNAs contain at least part of an
IRES element). Both can supply a **training-time** positive set for motif discovery, but any
inference-time use would be a homology search and is ruled out.

### Cited Findings
- IRESbase contains **1,328 IRES entries (774 eukaryotic, 554 viral)**, curated as *functional minimal IRES elements* from literature, with host linear and circular RNA annotation; **2,191 circRNAs and 168 lncRNAs contain at least one entire or partial IRES element**. Per-circRNA records give circBase/circRNADb/circAtlas IDs, genomic location, strand, gene symbol, best transcript, IRESbase ID and the IRES alignment result; search, browse, download and submission are supported — [IRESbase, Genomics Proteomics Bioinformatics 2020](https://academic.oup.com/gpb/article/18/2/129/7229793)
- IRESite is a manually annotated database of experimentally verified IRES structures presenting up to **92 biologically relevant aspects of every experiment**; one source reports 125 IRESs from 43 viruses and 70 eukaryotic mRNAs — [IRESite](https://pubmed.ncbi.nlm.nih.gov/19917642/)
- IRESpy drew 116 IRES (52 viral, 64 cellular) from IRESite; IRESPred drew 189 (114 web portal + 75 supplementary) — [IRESpy](https://pmc.ncbi.nlm.nih.gov/articles/PMC6664791/); [IRESPred](https://pmc.ncbi.nlm.nih.gov/articles/PMC4893748)

### Inferences
- The useful, constraint-compliant use is: take IRESbase's **minimal IRES elements** (especially the circRNA-annotated subset), run de-novo motif discovery over them offline, and ship the resulting **fixed PWMs / k-mer motif list as constants**. Counting a fixed motif in a query sequence at inference is pure string matching — no taxonomy, no database, no homology search. This is the legitimate "motifs, not labels" path the task asks about.
- The databases are far too small (hundreds of elements) to train on directly, and all published tools that touched them used them only as held-out test positives, not training sets.

### Gaps
- IRESbase's download license/terms were not checked. Before shipping motifs derived from it, confirm redistribution terms — note that *derived PWMs* are generally a much weaker claim than redistributing the sequences.
- Rfam IRES families (the task's third suggested source) were not reached within the call budget. Rfam CM-based detection would in any case be a homology search at inference and therefore out of scope; its value would be the same offline-motif-source role as IRESbase.

## Sequence length: what they trained on vs our 300–1000 nt inserts

### Takeaway
**Every modern tool here is trained at a single fixed length of 173–174 nt**, which is the
Weingarten-Gabbay oligo design (164 nt variable + 10 nt barcode). Our inserts are 2–6× longer
and variable-length, which is the single largest mismatch; DeepCIP's own authors flag it, and
their CLI's 174-nt / step-50 sliding window is the field's only answer to it.

### Cited Findings
- IRESpy: "All sequences share a 173-base insert length" — [IRESpy](https://pmc.ncbi.nlm.nih.gov/articles/PMC6664791/)
- Gritsenko et al.: tested sequences limited to 174 nt; synthetic oligos were 164 nt variable + 10 nt barcode — [Gritsenko, PLoS Comput Biol 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5630158/)
- DeepIRES: L fixed at 174 nt — [DeepIRES](https://pmc.ncbi.nlm.nih.gov/articles/PMC11375421/)
- DeepCIP: L = 174; authors note training data are all 174 nt so real circRNA IRESs of other lengths are not covered; CLI default window 174, step 50 — [DeepCIP preprint](https://www.biorxiv.org/content/10.1101/2022.10.03.510726v2.full); [DeepCIP README](https://github.com/zjupgx/DeepCIP)
- IRESeek: benchmark of 4,531 positives / 9,616 negatives, **all 174 nt** — [IRESeek](https://pmc.ncbi.nlm.nih.gov/articles/PMC12754787/)
- IRESPred is the exception, using full 5′UTRs and IRESite-coordinate-cut viral IRESs, but reports no length distribution — [IRESPred](https://pmc.ncbi.nlm.nih.gov/articles/PMC4893748)
- IRESbase curates *minimal* IRES elements, i.e. the functional core rather than a fixed-length window — [IRESbase](https://academic.oup.com/gpb/article/18/2/129/7229793)

### Inferences
- Because the functional element is a sub-segment (IRESbase's "minimal element"), a 300–1000 nt insert is mostly non-functional padding. **Global k-mer fractions over the whole insert dilute the signal roughly in proportion to length** — a 174-nt element inside a 1,000-nt insert contributes ~17% of the composition. This predicts that windowed/aggregated features should beat global ones on our data, and that our existing global k-mer block is systematically weaker on long inserts than on short ones.
- The convergent, license-free transfer recipe is: slide a **174-nt window at step ~50** across each insert (wrapping across the backsplice junction, since the molecule is circular), compute per-window features, and aggregate with **max / top-k mean / argmax position** rather than mean alone. Max-style aggregation matches the biology (one good element anywhere is enough) and is what DeepCIP's CLI effectively does with its score.
- Insert length itself is almost certainly a confound in our assay (circularisation efficiency, stability) in a way it never was for these tools, since theirs was length-constant. Any length-interacting feature we add should be checked for being a proxy for length.

## Features that recur across several independent groups

### Takeaway
Three things recur across independent groups: **(1) U-rich / pyrimidine-rich k-mer counts as the
dominant positive signal; (2) positional k-mer counts in ~20-nt windows rather than global
composition; (3) structure as base-pairing *probabilities* (RNAplfold/BPP) rather than a single
MFE number — and in every case structure adds little on top of sequence composition.**

### Cited Findings
- Poly-U k-mers positively associated with activity **across groups** (hnRNP C-type motifs); pyrimidine (C/U-rich) tracts positive (possible PCBP/PTB sites); poly-A and purine tracts mostly negative — [Gritsenko](https://pmc.ncbi.nlm.nih.gov/articles/PMC5630158/)
- Independently, IRESpy's SHAP top features are U, UU, UUU, UUUU, CU, UGU (positive) and GA (negative) — [IRESpy](https://pmc.ncbi.nlm.nih.gov/articles/PMC6664791/)
- Synthetic TEV pyrimidine element **UACUCCC** in 1–8 copies: activity increased with copy number (ANOVA p < 0.003) — [Gritsenko](https://pmc.ncbi.nlm.nih.gov/articles/PMC5630158/)
- Gritsenko: all k-mers of length k ≤ 5 counted, both globally and **in 20-nt sliding windows with 10-nt overlap relative to the start AUG**; final interpretable models used k = 4, with 3-mers and 4-mers performing best — [Gritsenko](https://pmc.ncbi.nlm.nih.gov/articles/PMC5630158/)
- IRESpy independently chose **20-base windows with 10-base overlap** — [IRESpy](https://pmc.ncbi.nlm.nih.gov/articles/PMC6664791/)
- Gritsenko positional islands: strongest effects ~**50 nt upstream of the AUG** (U1–3 and pyrimidine k-mers), and around −50 and −150 nt for other k-mers; retrovirus-specific C-rich k-mers with islands near −50 and −200; **CAG** preferred immediately upstream of the start codon — [Gritsenko](https://pmc.ncbi.nlm.nih.gov/articles/PMC5630158/)
- **Count features consistently outperformed presence features** (counts capped at 1) across groups — [Gritsenko](https://pmc.ncbi.nlm.nih.gov/articles/PMC5630158/)
- Gritsenko on structure: local accessibility and base-pairing features were **weakly predictive alone (R² < 0.02) and did not improve models beyond k-mers** — [Gritsenko](https://pmc.ncbi.nlm.nih.gov/articles/PMC5630158/)
- IRESpy on structure: global k-mers 0.771 → + structure 0.775 AUC — [IRESpy](https://pmc.ncbi.nlm.nih.gov/articles/PMC6664791/)
- DeepCIP and IRESeek both represent structure as a **base-pair-probability graph** (RNAplfold / RNAfold BPP), and both report structure helping — DeepCIP: "adding structural information to sequence data improved accuracy"; IRESeek adds BPfold base-pair motif energy on top — [DeepCIP preprint](https://www.biorxiv.org/content/10.1101/2022.10.03.510726v2.full); [IRESeek](https://pmc.ncbi.nlm.nih.gov/articles/PMC12754787/)
- Gritsenko's combined model on the linear assay: R² 0.18, Pearson r 0.429, **Spearman ρ 0.297**, AUC-ROC 0.77, AUC-PR 0.40 — [Gritsenko](https://pmc.ncbi.nlm.nih.gov/articles/PMC5630158/)

### Inferences
- The strongest convergence in the whole field is **positional pyrimidine/poly-U content measured in ~20-nt windows**, found independently by Gritsenko (random-forest importance) and IRESpy (SHAP). That is the best bet on the list.
- The field disagrees about structure, but the disagreement splits cleanly by assay: the two **linear**-assay studies found structure near-useless, while both **circular**-assay studies (DeepCIP, IRESeek) report structure helping. Since ours is a circular assay, the circRNA evidence is the relevant one and argues for keeping and extending the structure block — specifically as BPP/accessibility profiles, which is the form both circRNA tools use.
- Gritsenko's **Spearman ρ = 0.297** on a continuous linear-assay target is a useful external anchor for what rank correlation is achievable from composition features alone on this kind of data. Our reported plateau in rank correlation among actives is not obviously far from the published ceiling.
- Gritsenko's anchoring to the **start AUG** has a direct analogue in our construct: the insert's 3′ end abuts the reporter start codon. Their single strongest positional signal sits ~50 nt upstream of the AUG — i.e. inside the last 50 nt of our insert. Our 120-nt end windows cover that region but at far coarser resolution than 20-nt bins.

### Gaps
- Gritsenko's structural feature definitions are in S1 Text, which was not read, so the exact accessibility computation (RNAplfold `-u` value, window) is unknown.
- Weingarten-Gabbay et al. 2016 (the source screen) was not read directly; its own feature-level conclusions (e.g. about short elements and structure near the 3′ end) are known here only second-hand through Gritsenko and are not cited above for that reason.

## GAP LIST: features published tools use that we do not have

Ordered by expected value. "Recurs" = independently converged on by ≥2 groups.

1. **Fine-grained positional k-mer grid across the whole insert** — 20-nt windows with 10-nt overlap, k = 3–4, counts normalised. *Recurs: IRESpy (5,440 local features), Gritsenko (positional islands), and IRESfinder's "framed" features are the same idea.* We only have 120-nt windows at the two ends, which is both coarser and blind to the middle. For a 1,000-nt insert this is the difference between ~200 windows and 2. **Highest-value gap.** Pure ACGT string computation.
2. **Windowed features anchored to the 3′ end at 20-nt resolution, and a dedicated "last 50 nt" block** — Gritsenko's single strongest signal is ~50 nt upstream of the start AUG, which in our construct is the insert's 3′ terminus. Our 120-nt end window blurs it.
3. **174-nt sliding-window scan at step 50 with max / top-k aggregation** — the field's only published answer to length mismatch (DeepCIP CLI default). Recast every existing feature block as per-window + aggregated. This is a restructuring of what we already compute, not a new primitive, and it directly addresses the dilution problem our 300–1000 nt inserts have against the field's 174-nt training length.
4. **QMFE — dinucleotide-shuffle-normalised folding energy** (uShuffle, ~2,000 dinucleotide-preserving shuffles, empirical p = (n+1)/(N+1)). IRESpy's one structural feature that outranked most global k-mers. We have raw MFE fields; we do **not** have the shuffle-normalised version, and these are different quantities. Compute it on the circular fold too. Cost: ~2,000 extra folds per sequence — budget with a smaller N (e.g. 100–200) or a z-score instead of an empirical p.
5. **32 sequence/structure triplet features** — centre base identity × the 8 paired/unpaired patterns of a 3-nt window on the MFE structure, normalised by triplet count. IRESpy. We have BPP positional statistics but (per the brief) not this paired/unpaired-pattern × base cross-tabulation. Nearly free once the MFE structure string exists. Worth computing on both the linear and circular folds.
6. **RNAplfold local pair probabilities with the circRNA-tool parameters: `-W 150 -c 1e-3 --noLP`**, plus local unpaired-stretch accessibility (`-u`). *Recurs: DeepCIP (RNAplfold) and IRESeek (RNAfold BPP + BPfold BPE).* Both circular-assay tools build their structure representation this way; our BPP positional statistics may or may not use these parameters — **check and align**. Also derive per-window mean/min accessibility rather than only global statistics.
7. **Explicit pyrimidine-tract features**: longest U-run, longest pyrimidine (C/U) run, number of U-runs ≥ 5, total pyrimidine-tract nucleotides, and the **distance from the nearest long pyrimidine tract to the 3′ end**. *Recurs: Gritsenko (poly-U, pyrimidine tracts, TEV copy-number dose response) and IRESpy (U, UU, UUU, UUUU, CU).* Some of this may hide in our 59 composition/motif fields as plain U-fraction — **a run-length maximum is not a composition fraction**, so verify specifically.
8. **Named motif copy counts as a dose**: UACUCCC (TEV pyrimidine element), UGU, CU-repeat, and the purine/poly-A counter-features. Gritsenko showed activity scaling with copy number, so use counts, not presence — and more generally **prefer counts over binary presence everywhere**, which Gritsenko tested directly.
9. **Loop-type counts from the MFE structure**: hairpin, internal, bulge, multi-, external and total loop counts (RNAfold). IRESPred. Confirm whether our 14 ViennaRNA linear fields already include these; if they are only energies and pair counts, this is a real gap. Also meaningful on the circular fold.
10. **Upstream-AUG count** and, by extension, uORF count/length and Kozak-context score of the reporter start. IRESPred uses number of upstream AUGs. Likely already in our 59 fields — **verify**.
11. **De-novo motifs mined offline from IRESbase minimal IRES elements (circRNA subset)**, shipped as fixed PWMs and scanned as constants. Constraint-compliant: no lookup at inference. Lower confidence — no published tool does exactly this, so it is our idea applied to their resource.
12. **RPISeq ribosomal-protein interaction probabilities (27 features)** — IRESPred's distinctive block. *Low priority:* requires vendoring RPISeq under an unverified license, the outputs are probably collinear with nucleotide composition, and IRESPred's own numbers are selection-biased with no AUC.

### Explicitly NOT usable
- **DeepCIP as a feature extractor.** Core modules are compiled `.so` with **no LICENSE file** (= all rights reserved) — unvendorable for a pharma partner. Usable only as a black box producing one score per window; its output could be a single aggregated feature, but given its own AUROC of 0.723 / specificity 0.512 and our null result with frozen RNA-FM, expect little. Same license problem for `xiaofengsong/IRESfinder` (license field null).
- **VIPS / IRSS** — structure alignment against a library of known IRES structures = homology search at inference. Out of scope. Servers are also defunct.
- **Any Rfam covariance-model or BLAST-based feature** — homology search at inference. Out of scope. Rfam/IRESbase are usable only offline as motif sources.

### Assay-mismatch warning for the report writer
IRESpy (AUC 0.793), DeepIRES (AUROC 0.868), IRESfinder, IRESPred (ACC 75.5%) and Gritsenko
(ρ 0.297, AUC 0.77) are all **linear bicistronic reporter, 173–174 nt fixed insert, binary
IRES/non-IRES at an activity threshold of 600**. Only DeepCIP (AUROC 0.723 / AUPRC 0.697) and
IRESeek (AUROC 0.7223) are circular-RNA assays, and both are still 174 nt, single cell context,
and binary. **No published predictor has been trained or evaluated on 300–1000 nt circular
inserts with continuous activity in multiple cell types.** None of the quoted numbers is a
target we should expect to match, and the two tools reporting the highest numbers (DeepIRES,
IRESpy) are the ones that collapse on circRNA data (AUROC 0.584 and ~0.72 respectively).
