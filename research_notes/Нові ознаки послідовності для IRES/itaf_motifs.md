# RNA-binding-protein (ITAF) motifs relevant to IRES activity, with cell-type specificity for myotubes / CD8+ T cells / hepatocytes

Scope note: motifs below are written **in the DNA alphabet (T, not U)** as Python-compatible
regexes or IUPAC consensus, because our sequences are ACGT strings. Where a source states the
motif in RNA, the RNA form is quoted and the DNA translation is given alongside. Nothing in this
file is a PWM we downloaded — the ATtRACT bulk download is currently unreachable (see Gaps), so
all motifs here are consensus/regex form.

A standing caveat for every row: our sequences are **viral genome fragments**, and a host RBP
motif is only informative if it actually occurs there. Several motifs below (poly-C, pyrimidine
tracts, poly-U) are generic enough that they will fire on most picornaviral 5'UTRs; the
*discriminating* features are more likely the cell-type-restricted ones (miRNA seed sites,
liver-only RBPs) and the *relative density/position* of the generic ones, not their presence.

---

## Q1. Published binding motifs for the brief's ITAFs (PCBP1/2, PTBP1, La/SSB, hnRNP A1, DAP5/eIF4G2)

### Takeaway

PCBP1/2 and PTBP1 have usable sequence motifs (multi-patch poly-C; C-biased pyrimidine tracts
including a functional (CCT)n repeat), hnRNP A1 has a clean SELEX consensus (TAGGGA/T, core YAG),
La/SSB has only a weak poly-U/3'-UUU-OH preference, and DAP5/eIF4G2 has **no sequence motif at
all** — it is recruited protein–protein and structurally, so it cannot be turned into a
sequence feature.

### Cited Findings

- **PCBP2 / αCP (hnRNP E2).** The SELEX-optimal target of the αCP-2KL isoform "contained three
  short C-patches within an exposed single-stranded conformation", and secondary structure (not
  just sequence) is part of an optimized αCP-binding site — [SELEX/structure study, PMC549569](https://pmc.ncbi.nlm.nih.gov/articles/PMC549569);
  only KH1 and KH3 of αCP1/αCP2 independently bind poly(C) RNA with high affinity and specificity — [same source](https://pmc.ncbi.nlm.nih.gov/articles/PMC549569).
  In a DNA-binding study of αCP2, mutating three of the C-triplet repeats caused an ~80% loss of
  binding — [PMC4432725](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4432725/).
- **PCBP2 has a measured effect on IRES activity**: adding only one ITAF, PCBP2, was sufficient to
  stimulate 48S complex formation on the poliovirus IRES, where it binds stem–loop IV — [Andreev et al., type I IRES review, PMC9778869](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9778869/).
  PCBP2's KH3 is critical for binding the cadicivirus IRES while KH1 is essential for promoting
  initiation — [search synthesis over PMC1172062 / PMC7192611 family of papers](https://pmc.ncbi.nlm.nih.gov/articles/PMC7192611).
- **PCBP1 (hnRNP E1)** with hnRNP K binds the DICE element in the 15-lipoxygenase 3'UTR and
  inhibits 80S assembly, blocking *both* cap-dependent and IRES-mediated translation — [Ostareck et al., Cell 1997, via affinage record](https://affinage.wi.mit.edu/api/gene/PCBP1).
  So PCBP-family binding is not uniformly activating.
- **PTBP1 (PTB, hnRNP I).** SELEX gives a pyrimidine-rich consensus "with a slight bias toward C
  residues interspersed with U and G"; in the EMCV IRES the pyrimidine tracts are mostly embedded
  in hairpin and internal loops rather than extended single-stranded runs — [search synthesis, PMC1370870 / PMC2595138](https://pmc.ncbi.nlm.nih.gov/articles/PMC1370870).
  PTBP1 was originally defined as binding polypyrimidine tracts on hnRNA and is nuclease-hypersensitive
  within hnRNP complexes, i.e. it binds exposed regions — [Ghetti et al., NAR 1992, via affinage record](https://affinage.wi.mit.edu/api/gene/PTBP1).
- **PTBP1 motif with direct IRES evidence:** a **(CCU)n repeat inside a polypyrimidine-rich tract**
  was identified as the motif that *mediates PTB-dependent internal ribosome entry*; the authors
  note this CCU motif "varies considerably" from the SELEX site — [Mitchell et al., Genes Dev 19:1556 (2005)](https://genesdev.cshlp.org/content/19/13/1556.abstract).
  This is the single best-evidenced sequence→IRES-activity link in the whole ITAF literature.
- **hnRNP A1.** The consensus high-affinity site is **UAGGGA/U**, from SELEX on random RNA pools;
  both RBDs act as one composite; the highest-affinity "winner" contains a duplication of the site
  separated by two nucleotides and binds with Kd ≈ 1 nM — [Burd & Dreyfuss, EMBO J 1994, via affinage record](https://affinage.wi.mit.edu/api/gene/HNRNPA1);
  the consensus resembles vertebrate 5' and 3' splice-site consensus sequences — [same](https://affinage.wi.mit.edu/api/gene/HNRNPA1).
  A 2008 review writes the same site as **UAGGGU** — [PMC2635527 Table 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC2635527/table/tbl2).
  Jain et al. (PNAS 2017) argue the real determinant is a shorter **5'-YAG-3'** motif, with
  affinity controlled by position in a loop and by spacing between two motifs — [Jain et al. 2017 PNAS](https://harris.chem.ufl.edu/wp-content/uploads/sites/69/2018/03/2017-Jain-et-al-PNAS-1.pdf).
  hnRNP A1 acts as an ITAF on XIAP, FGF2, c-myc, BCL-XL, cyclin D1, APAF-1, HIF1α and others, and
  is listed as both activator and inhibitor depending on the IRES — [Godet et al., IJMS 2019, Table 1](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6412753/).
- **La autoantigen (SSB).** La and PTB were the first two host IRES-binding factors identified,
  soon after the discovery of the picornaviral IRESs — [Godet et al. 2019](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6412753/).
  Godet's Table 1 lists La as acting on XIAP, Bip and RRBP1 as both activator and inhibitor —
  [same](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6412753/). No consensus sequence is given.
- **DAP5 / eIF4G2 (p97, NAT1, eIF4GII)** is an activator ITAF for Bcl-2, Bcl-XL, BAX, APAF-1,
  DAP5 itself, Δ40p53, CDK1, HIAP2, c-myc and XIAP — [Godet et al. 2019, Table 1](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6412753/).
  The review gives **no RNA consensus sequence for any ITAF in Table 1**; only PTB ("unpaired
  oligopyrimidine tracts"), Unr ("purine-rich loop") and eEF1A2 (tRNA-like element) get even a
  qualitative binding description — [same](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6412753/).

### Inferences

- Implementable forms (DNA alphabet). I give each a short feature name so rows can be coded directly.

| # | Feature | Protein | Regex (DNA) / IUPAC | Evidence class |
|---|---|---|---|---|
| M01 | `pcbp_c5` | PCBP1/2 | `C{5,}` | measured effect on IRES (PCBP2→48S on PV IRES) + SELEX poly-C |
| M02 | `pcbp_c4` | PCBP1/2 | `C{4}` (count overlapping) | same |
| M03 | `pcbp_tripatch` | PCBP1/2 | `C{3,}[ACGT]{1,10}C{3,}[ACGT]{1,10}C{3,}` (three C-patches, SELEX architecture) | SELEX structure |
| M04 | `pcbp_cccucc` | PCBP1/2 | `CCCTCC` and `CCTCCC` (C-patch pair with single pyrimidine spacer) | inferred from C-patch architecture — weaker |
| M05 | `ptb_ccu_repeat` | PTBP1 | `(CCT){2,}` and `(CCT){3,}` | **measured**: motif mediating PTB-dependent internal ribosome entry |
| M06 | `ptb_pytract8` | PTBP1 | `[CT]{8,}` | SELEX pyrimidine-rich |
| M07 | `ptb_ucuu` | PTBP1 | `TCTT` / `CTTC` / `TCTTC` | SELEX C-biased pyrimidine |
| M08 | `ptb_cucucu` | PTBP1 | `(CT){3,}` | SELEX C/U alternation |
| M09 | `hnrnpa1_uagggw` | HNRNPA1 | `TAGGG[AT]` | SELEX, Kd ~1 nM |
| M10 | `hnrnpa1_dimer` | HNRNPA1 | `TAGGG[AT][ACGT]{2}TAGGG[AT]` (the "winner" spacing) | SELEX highest-affinity |
| M11 | `hnrnpa1_yag` | HNRNPA1 | `[CT]AG` (dense; count per 100 nt) | PNAS 2017 refinement |

- DAP5/eIF4G2 should **not** get a motif feature. Any "DAP5 feature" would be fabricated. If a
  DAP5 proxy is wanted it has to be structural (e.g. presence of a long structured 5' domain),
  not sequence-motif.
- La/SSB likewise has no defensible consensus from the sources I could verify; see Gaps.

### Gaps

- I could not retrieve the actual Thisted/αCP SELEX consensus string (e.g. whether the C-patches
  are 4C or 5C and what the spacer length distribution is). The "three C-patches" description is
  the strongest verified statement.
- La/SSB: the commonly cited preferences (3'-terminal UUU-OH; general poly-U) were not confirmed
  by any source I fetched in this session. Do not cite a La motif without checking Wolin & Cedervall.
- No PWM file was obtained for any protein: the ATtRACT bulk download
  (`attract.cnic.es/attract/static/ATtRACT.zip`) returns **403 Forbidden** ("blacklisted by a
  DNSBL server"), so PWMs would have to come from CISBP-RNA, RBPDB or oRNAment instead. ATtRACT
  itself covers 370 RBPs and 1,583 consensus motifs of length 4–12, each with a position
  probability matrix and a quality score — [ATtRACT paper, PMC4823821](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4823821/);
  [ATtRACT documentation](https://attract.cnic.es/documentation).

---

## Q2. Additional documented ITAFs and their motifs (hnRNP C, unr/CSDE1, ITAF45/MCT-1, nucleolin, Gemin5, DHX9, SRp20, HuR, Ebp1, …)

### Takeaway

Godet et al.'s Table 1 enumerates ~50 cellular ITAFs, confirming that hnRNP C, unr/CSDE1,
nucleolin, Gemin5, RHA/DHX9, HuR, hnRNP K/L/M/Q, YB1, PSF/SFPQ, eS25/RPS25 and others are all
documented IRES factors; of these only **CSDE1/unr** and **SRSF3** have a crisply published,
database-grade consensus that I could verify, and CSDE1's own authors warn that the SELEX
consensus is **not predictive** of actual binding.

### Cited Findings

- Godet et al. Table 1 (verified by fetch) lists as ITAFs, with effect: **hnRNP C** (p53, IGF1R,
  unr, c-myc, XIAP; activator), **hnRNP D/JKTBP1** (NRF), **hnRNP E/PCBP1** (c-myc, BAG1),
  **hnRNP K** (c-myc; "myoblast differentiation"; sumoylated form activates c-myc IRES in
  Burkitt's lymphoma cells), **hnRNP L** (Cat-1, p53, LINE-1), **hnRNP M** (FGF1; "myoblast
  differentiation, muscle regeneration"), **hnRNP Q/NSAP1/SYNCRIP** (p53, rev-erb-α, Period1,
  Bip, FMRP), **HuR/ELAVL1** (IGF1R, caspase-2, Bcl-XL, XIAP, p27kip, thrombomodulin;
  activator *and* inhibitor), **La** (XIAP, Bip, RRBP1), **nucleolin** (p53, VEGFD, LINE-1;
  activator and inhibitor), **p54nrb/NONO** (c-myc, L-myc, N-myc, APAF1, FGF1; "myoblast
  differentiation, muscle regeneration"), **PSF/SFPQ**, **RHA/NDH II** (p53), **YB1/YBX1**
  (c-myc, L-myc, N-myc, p16INK4), **CUGBP1/CELF1** (SHMT-1, p27kip), **Gemin5** (TXNIP;
  activator/inhibitor, and the text states Gemin5 **inhibits the FMDV and HCV IRESs**),
  **eS25/RPS25** (APAF-1, BAG1, c-myc, L-myc, Myb, p53, Set7), **eS19/RPS19** and **uL5/RPL11**
  (erythroid differentiation), **eEF1A2** (utrophin A IRES; muscle regeneration), **RBM4**
  (activates viral IRESs, interacts with eIF4A), **G3BP1** (inhibits FMDV IRES), **nPTB**
  (neuronal PTB variant), **4E-BP1**, **PDCD4**, **Mdm2**, **NF45**, **Annexin A2**, **FUS**,
  **GRSF1**, **FBP3**, **RACK1**, **PINK1**, **VASH1**, **SMAR1**, **TCP80**, **hnRNP H2**,
  **hnRNP R** — [Godet et al., IJMS 2019, Table 1](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6412753/).
  Note: **ITAF45/MCT-1 (MCTS1) and Ebp1/PA2G4 do not appear in that table**; they were also not
  returned by my searches as ITAFs, so I have no citation for them here (see Gaps).
- A widely cited target table maps cellular IRESs to ITAFs, e.g. "XIAP — anti-apoptotic —
  hnRNPA1, hnRNPC1/C2, HuR, La, mdm2, PTB" — [PMC2783899 Table 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC2783899/table/T2);
  and "FGF-2 — tissue/cell specific — hnRNP A1" — [PMC3431537 Table 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC3431537/table/T1).
- **CSDE1/unr.** Original SELEX (Triqueneaux et al. 1999) selected purine-rich sequences with a
  conserved core **AAGUA/G** or **AACG** downstream of a purine stretch; RNAs containing the
  consensus bound Unr with Kd ≈ 1 × 10⁻⁸ M, and both the purine stretch and the core contributed
  to affinity — [search synthesis over PMC148403 / original SELEX](https://pmc.ncbi.nlm.nih.gov/articles/PMC148403).
  A 2018 Sci Rep paper restates these as **[A/G]5AAGUA[A/G]** and **[A/G]7AAC[A/G]**, warns that
  "the presence of a consensus Csde1 binding site as determined by SELEX in transcripts is not
  predictive for Csde1 binding", and reports an iCLIP-derived 6-nt motif **[C/G/U]AAG[A/U/G]A** —
  [Sci Rep 2018, doi:10.1038/s41598-018-20518-7](https://doi.org/10.1038/s41598-018-20518-7).
  Unr's IRES binding site on APAF1 is described as a "purine-rich loop" — [Godet et al. 2019](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6412753/).
- **SRSF3 / SRp20.** Reported ESE consensus **5'-C[ACU][AU]C[ACU][AC]C-3'**; the only SR–RNA
  structure used the SELEX-derived **CAUC** tetramer, and only the 5' cytosine is read out
  sequence-specifically, which the authors offer as the reason SELEX has produced many different
  SRSF3 consensus sequences — [NAR 39:9413 (2011) and associated structure work](https://academic.oup.com/nar/article/39/21/9413/1103011).
  SRp20 also binds a 22-nt element from histone H2a to drive intronless-mRNA export — [Huang & Steitz, Mol Cell 2001, via affinage](https://affinage.wi.mit.edu/api/gene/SRSF3).
  My own check: the frequently quoted "CUCKUCY" does **not** match the published
  C[ACU][AU]C[ACU][AC]C pattern at position 3, so the two should not be treated as the same
  element — do not use CUCKUCY without finding its primary source.
- **HuR/ELAVL1** selectively binds AU-rich elements (AREs) in 3'UTRs and stabilizes targets,
  antagonizing ARE-mediated decay — [CMLS 2001 review, via affinage](https://affinage.wi.mit.edu/api/gene/ELAVL1).
  In RNAcompete benchmarking, the ELAVL1/HuR recognition element "agreed perfectly with prior
  CLIP-derived motifs" — [Genome Biology 2013 commentary on Ray et al.](https://genomebiology.biomedcentral.com/track/pdf/10.1186/gb-2013-14-8-130).
- **RNAcompete / CISBP-RNA provenance**, if PWMs are pulled later: Ray et al. 2013 (Nature
  499:172-177) covers 205 genes across 24 eukaryotes; of 52 proteins compared to in-vivo CLIP
  data, 35 were highly similar, 6 partially and 11 dissimilar; the designed pool presents motifs
  in predominantly unstructured context, restricting results to short, mostly unpaired motifs —
  [Genome Biology 2013 commentary](https://genomebiology.biomedcentral.com/track/pdf/10.1186/gb-2013-14-8-130).
  That last caveat matters for IRESs, which are highly structured.

### Inferences

| # | Feature | Protein | Regex (DNA) | Evidence class |
|---|---|---|---|---|
| M12 | `unr_selex_core` | CSDE1/unr | `[AG]{5}AAGTA[AG]` | SELEX, Kd 10 nM; authors say non-predictive |
| M13 | `unr_selex_alt` | CSDE1/unr | `[AG]{7}AAC[AG]` | SELEX |
| M14 | `unr_iclip` | CSDE1/unr | `[CGT]AAG[AGT]A` | iCLIP (in vivo) — prefer this one |
| M15 | `unr_purine_loop` | CSDE1/unr | `[AG]{8,}` (purine run) | qualitative ("purine-rich loop" on APAF1 IRES) |
| M16 | `srsf3_ese` | SRSF3 | `C[ACT][AT]C[ACT][AC]C` | SELEX/ESE |
| M17 | `srsf3_catc` | SRSF3 | `CATC` | SELEX core, structure-confirmed |
| M18 | `hur_are` | ELAVL1 | `ATTTA`, `TATTTAT`, `[AT]TTTA[AT]{2}` | ARE binding well replicated; exact PWM unverified here |
| M19 | `hnrnpc_utract` | HNRNPC | `T{5,}` | **motif not verified in this session** — see Gaps |
| M20 | `hnrnpl_ca_repeat` | HNRNPL | `(CA){4,}`, `CACACA` | **not verified in this session** — see Gaps |

- Nucleolin, Gemin5, RHA/DHX9, PSF/SFPQ, p54nrb, hnRNP K, hnRNP M, eS25 and eEF1A2 are all
  documented ITAFs but I found **no verified linear consensus** for any of them. For a motif table
  meant to be defensible, these should either be omitted or entered as structural/compositional
  proxies (G-richness, GC content, predicted MFE) rather than invented regexes.
- Gemin5 is interesting in the opposite direction: it is reported to *inhibit* the FMDV and HCV
  IRESs, so if a Gemin5 feature were ever built it should be expected to carry a negative
  coefficient.

### Gaps

- **ITAF45/MCT-1 (MCTS1)** and **Ebp1/PA2G4** — I found no citation establishing them as ITAFs,
  and no motif. (ITAF45 is classically described in the FMDV IRES literature as a 45-kDa
  initiation factor; I could not verify that in this session.)
- **hnRNP C** poly-U tract (iCLIP, König et al. 2010) and **hnRNP L** CA-repeat are both standard
  in the field but neither was confirmed by a source I fetched. Marked M19/M20 as unverified.
- **Nucleolin**: the often-quoted "UCCCGA" nucleolin recognition element and the G-quadruplex
  preference were not confirmed — one search returned nothing linking nucleolin to UCCCGA. Treat
  as unsourced.
- No eCLIP-derived ENCODE motif set was retrieved; Van Nostrand et al.'s per-RBP eCLIP motifs
  would be the right source for PTBP1, HNRNPC, PCBP1/2, SRSF3, ELAVL1, CSDE1 in vivo motifs.

---

## Q3. Tissue / cell-type expression of these proteins (skeletal muscle, CD8+ T cells, liver)

### Takeaway

I pulled Human Protein Atlas consensus **nTPM** values directly from the HPA API for every ITAF
named in the brief plus candidate tissue-restricted RBPs. The headline result: almost every
classical ITAF is "Low tissue specificity / Detected in all", so ITAF *identity* will not
discriminate our three cell types — but the **quantitative** nTPM differences are large and
systematic, and three liver-restricted RBPs (A1CF, RBM47, ESRP2) and three muscle-restricted ones
(RBM24, RBM38, YBX1/CSDE1) are effectively absent from the other two cell types.

### Cited Findings

All values below are from the [Human Protein Atlas](https://www.proteinatlas.org/) API
(`search_download.php`, columns `t_RNA_liver`, `t_RNA_skeletal_muscle`,
`blood_RNA_naive_CD8_T-cell`, `blood_RNA_memory_CD8_T-cell`), retrieved 2026-12-20. Units are
nTPM. Column order: **liver / skeletal muscle / naive CD8 T / memory CD8 T**.

**Classical ITAFs**

| Gene | Liver | Sk. muscle | naive CD8 T | memory CD8 T | HPA specificity call |
|---|---|---|---|---|---|
| PCBP1 | 287.9 | **754.8** | 69.3 | 71.4 | Low tissue specificity |
| PCBP2 | 475.8 | 450.8 | 35.7 | 42.0 | Low tissue specificity |
| PCBP3 | 1.3 | 0.4 | 0.0 | 0.1 | — |
| PCBP4 | 20.0 | **147.5** | 10.9 | 3.7 | — |
| PTBP1 | **111.5** | 30.6 | 30.0 | 26.2 | Low tissue specificity |
| PTBP2 | 6.1 | 9.4 | 0.8 | 0.9 | Low tissue specificity |
| PTBP3 | 14.5 | 5.3 | 8.8 | 7.3 | Low tissue specificity |
| SSB (La) | 64.0 | 61.6 | **92.2** | **97.5** | Low tissue specificity |
| HNRNPA1 | 259.5 | 320.9 | 658.1 | **813.2** | Low tissue specificity |
| EIF4G2 (DAP5) | 265.8 | **424.5** | 249.8 | 213.5 | Low tissue specificity |
| HNRNPC | 313.0 | 276.3 | 451.9 | **480.5** | Low tissue specificity |
| CSDE1 (unr) | 210.5 | **1250.0** | 172.3 | 180.1 | **Tissue enhanced: skeletal muscle 1250.0** |
| MCTS1 | 19.1 | 12.5 | 4.4 | 4.3 | Low tissue specificity |
| NCL | 204.4 | 347.8 | 122.0 | 114.8 | Low tissue specificity |
| GEMIN5 | 5.6 | 11.6 | 2.2 | 3.5 | Low tissue specificity |
| DHX9 (RHA) | 34.5 | 27.2 | 21.1 | 23.7 | Low tissue specificity |
| SRSF3 (SRp20) | 70.3 | 71.9 | **154.7** | 141.2 | Low tissue specificity |
| ELAVL1 (HuR) | 27.1 | 34.8 | 26.3 | 16.6 | Low tissue specificity |
| PA2G4 (Ebp1) | 68.1 | **142.5** | 141.3 | 131.5 | Low tissue specificity |
| HNRNPK | 334.9 | 300.3 | 387.4 | 355.6 | Low tissue specificity |
| HNRNPD | 119.9 | 153.6 | 18.8 | 18.4 | Low tissue specificity |
| SYNCRIP (hnRNP Q) | 42.6 | 52.5 | 11.5 | 9.9 | Low tissue specificity |
| HNRNPL | 92.4 | 121.6 | **1.7** | **1.6** | Low tissue specificity |
| RBM4 | 80.2 | 94.9 | 149.8 | 150.2 | Low tissue specificity |
| CELF1 (CUGBP1) | 47.8 | 61.9 | 14.4 | 11.7 | Low tissue specificity |
| YBX1 (YB1) | 289.6 | **1910.6** | 43.2 | 46.0 | **Tissue enhanced: skeletal muscle 1910.6** |
| KHDRBS1 | 47.3 | 43.0 | 8.2 | 9.5 | Low tissue specificity |
| TIA1 / TIAL1 | 31.0 / 19.6 | 23.1 / 40.3 | 5.8 / 3.7 | 5.6 / 4.8 | Low tissue specificity |
| ZFP36L1 | 239.7 | 90.3 | 150.4 | 162.8 | Low tissue specificity |
| SERBP1 | 122.9 | 315.5 | 100.8 | 105.9 | Low tissue specificity |
| EIF4A1 | 301.4 | 261.7 | 497.3 | 489.5 | Low tissue specificity |
| EIF3D | 82.3 | 153.4 | 381.1 | **457.0** | Low tissue specificity |
| RPS25 (eS25) | 1480.3 | **3801.1** | 2785.8 | 3674.9 | Low tissue specificity |
| DDX3X | 122.0 | 118.8 | 26.3 | 25.4 | Low tissue specificity |

**Tissue-restricted candidate RBPs**

| Gene | Liver | Sk. muscle | naive CD8 T | memory CD8 T | HPA specificity call |
|---|---|---|---|---|---|
| **A1CF** | **143.1** | 0.0 | 0.0 | 0.0 | **Tissue enriched: liver 143.1** |
| **RBM47** | **32.3** | 0.4 | 0.0 | 0.0 | Low tissue specificity / detected in many |
| **ESRP2** | **45.3** | 0.2 | 0.0 | 0.0 | Low tissue specificity / detected in many |
| MBNL2 | 89.5 | 39.5 | 16.3 | 15.4 | Low tissue specificity |
| **RBM24** | 1.1 | **293.2** | 0.1 | 0.0 | — |
| **RBM38** | 14.1 | **261.1** | 7.9 | 10.4 | — |
| RBM20 | 0.1 | 14.6 | 0.0 | 0.0 | — |
| MBNL1 | 44.1 | **176.8** | 62.8 | 67.0 | Low tissue specificity |
| MSI2 | 8.0 | 56.8 | 0.7 | 0.7 | Low tissue specificity |
| **CELF2** | 4.0 | 16.3 | **60.5** | **52.9** | Low tissue specificity |
| ZC3H12A (Regnase-1) | 22.9 | 10.8 | 1.9 | 1.5 | Low tissue specificity |
| RC3H1 (Roquin) | 5.5 | 9.9 | 1.3 | 1.3 | Low tissue specificity |
| ZFP36L2 | 85.5 | 61.2 | 62.8 | 34.0 | Low tissue specificity |
| IGF2BP1 | — | — | — | — | **Group enriched: placenta 5.1, testis 4.5** |
| ELAVL2 | — | — | — | — | **Group enriched: brain 22.3, testis 40.3** |
| APOBEC1 | — | — | — | — | **Tissue enriched: intestine 27.3** |

- Godet et al.'s own tissue statements, for cross-checking: muscle-linked ITAFs are **hnRNP M,
  p54nrb/NONO and eEF1A2** (myoblast differentiation / muscle regeneration / utrophin A IRES);
  erythroid: eS19 and uL5; brain: nPTB and 4E-BP2; lymphocyte: only a Burkitt's-lymphoma cell-line
  context for sumoylated hnRNP K; **liver: no ITAF at all**, with miR-122 the only liver-specific
  factor named and it is described as acting on the viral 5'UTR rather than as a cellular ITAF —
  [Godet et al., IJMS 2019](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6412753/).

### Inferences

- The three largest, cleanest cell-type contrasts among sequence-motif-bearing RBPs are:
  1. **CSDE1/unr and YBX1 in skeletal muscle** (1250 and 1911 nTPM, both "tissue enhanced",
     ~5–45× over CD8 T cells). CSDE1 is the only muscle-enriched protein in this list that has a
     real published motif (M12–M15), and it is a documented ITAF (APAF1 purine-rich loop, and
     *unr* is itself an IRES target of PTB and hnRNP C).
  2. **HNRNPL essentially absent from CD8 T cells** (1.7 vs 92 liver / 122 muscle; a 50–70× drop).
     If the CA-repeat motif is real, CA-repeat density is a candidate liver+muscle-vs-T-cell
     discriminator — but the motif itself is unverified here.
  3. **A1CF / RBM47 / ESRP2 liver-only** (143 / 32 / 45 nTPM liver vs ≈0 in both muscle and CD8
     T cells). These are the only genuinely binary tissue switches found.
- **PTBP1 is 3.6× higher in liver than skeletal muscle** (111.5 vs 30.6) and ~4× over CD8 T cells.
  That is a non-obvious, directly usable prediction: pyrimidine-tract / (CCT)n density should
  push *toward* hepatocyte activity and away from myotube and T-cell activity — which is exactly
  the sign structure of our anticorrelated targets. Of all the rows here this is the one I would
  implement first, because the motif (M05) has measured IRES effect **and** the expression
  contrast runs the right way.
- **HNRNPA1, HNRNPC, SRSF3, EIF3D, EIF4A1 are all highest in CD8 T cells** (1.5–3× over liver and
  muscle). Since myotubes and T-cells correlate +0.74 in our targets, a T-cell-high/liver-low
  group like {TAGGGW, T-tracts, CATC} is a candidate for the myotube+T-cell vs hepatocyte axis —
  though HNRNPA1/C are high in muscle too, so they discriminate mainly against liver.
- Three caveats that must be stated in any writeup: (a) HPA **blood** nTPM come from the blood
  immune-cell atlas while **tissue** nTPM come from the consensus tissue dataset, so
  cross-dataset comparisons are approximate — within-column comparisons are safer than
  across-column; (b) "liver" and "skeletal muscle" are whole tissues, not purified hepatocytes and
  differentiated myotubes — myotubes in particular are an in-vitro differentiated state whose RBP
  profile (e.g. PTBP1 down, PTBP2/RBM24 up on differentiation) differs from adult muscle tissue;
  (c) protein-level abundance was not checked at all, only RNA.

### Gaps

- HPA single-cell hepatocyte values: the `cell_RNA_hepatocytes` column name I tried is not valid
  in the API, so I have whole-liver tissue values only. A follow-up should use HPA single-cell
  type data for hepatocytes specifically.
- No myotube-specific (differentiated C2C12/LHCN-M2) RBP expression data was retrieved; adult
  skeletal muscle tissue is a proxy and a mediocre one.
- GTEx was not queried separately; HPA consensus already incorporates GTEx-style tissue data but
  the numbers here are HPA's, not GTEx's.

---

## Q4. Liver-enriched RBPs and miR-122: a sequence basis for hepatocyte-specific activity

### Takeaway

The strongest, most implementable cell-type-discriminating motifs in this entire report are
**microRNA seed-match sites**, not RBP motifs: miR-122 (liver-specific, binds the HCV 5'UTR at
two sites) gives a 7-mer `ACACTCC`, and the same construction gives muscle (miR-1/206, miR-133a)
and hematopoietic (miR-142-3p) sites. Among liver-enriched RBPs, A1CF is the only one with both a
clean liver restriction and a described binding element.

### Cited Findings

- **miR-122 and HCV.** miR-122 is described as "liver-specific" and binds the HCV 5'UTR —
  [Godet et al. 2019](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6412753/).
  The two seed-binding sites sit near the 5' end at **S1 (nt 22–28)** and **S2 (nt 38–43)**, pairing
  the miR-122 seed at miRNA nt 2–8; another source places S1 complementarity at nt 23–28 pairing
  miRNA nt 2–7 — [PMC11107659](https://pmc.ncbi.nlm.nih.gov/articles/PMC11107659).
  Beyond the seed there is supplementary 3' pairing: HCV nt 2–3 with miR-122 nt 15–16 at S1, and
  HCV nt 30–33 with miR-122 nt 13–16 at S2 — [same](https://pmc.ncbi.nlm.nih.gov/articles/PMC11107659).
  Binding at these sites both stabilizes the RNA and stimulates translation, and a 2022 study
  reports miR-122 annealing shifts the 5'UTR toward its canonical structure —
  [PMC9504723](https://pmc.ncbi.nlm.nih.gov/articles/PMC9504723); [PMC6182169](https://pmc.ncbi.nlm.nih.gov/articles/PMC6182169).
- **Mature miRNA sequences (miRBase, fetched directly).**
  - hsa-miR-122-5p = **UGGAGUGUGACAAUGGUGUUUG** (MIMAT0000421) — [miRBase MI0000442](https://mirbase.org/hairpin/MI0000442)
  - hsa-miR-1-3p = **UGGAAUGUAAAGAAGUAUGUAU** — [miRBase MI0000651](https://mirbase.org/hairpin/MI0000651)
  - hsa-miR-142-3p = **UGUAGUGUUUCCUACUUUAUGGAU** — [miRBase MI0000167](https://mirbase.org/hairpin/MI0000167)
  - hsa-miR-133a-3p = **UUUGGUCCCCUUCAACCAGCUG** — [miRBase MI0000450](https://mirbase.org/hairpin/MI0000450)
- **A1CF (APOBEC1 complementation factor)** is the RNA-binding subunit that binds the **11-nt
  "mooring sequence" at apoB positions 6671–6681**, downstream of the edited C6666, and docks
  APOBEC1 onto the target cytidine; mutations in that 3' region reduce or abolish editing —
  [PMC85365](https://pmc.ncbi.nlm.nih.gov/articles/PMC85365) / [PMC1370230](https://pmc.ncbi.nlm.nih.gov/articles/PMC1370230).
  AU-rich regions both 5' and 3' of the edited C act in concert with the mooring sequence, and a
  distinct AU-rich element **UUUN[A/U]U** downstream of the edited C is a high-affinity APOBEC1
  site — [PMC2912146](https://pmc.ncbi.nlm.nih.gov/articles/PMC2912146).
  Caveat from the same literature: deletion of *A1cf* in mouse did not impair Apob editing in
  vivo, and RBM47 has been reported as necessary and sufficient, with A1CF dispensable —
  [PMC8284327](https://pmc.ncbi.nlm.nih.gov/articles/PMC8284327).
- HPA numbers for the liver-restricted set are in Q3: A1CF 143.1 liver / 0.0 muscle / 0.0 CD8;
  RBM47 32.3 / 0.4 / 0.0; ESRP2 45.3 / 0.2 / 0.0 — [Human Protein Atlas API](https://www.proteinatlas.org/).

### Inferences

Seed-match site construction (standard TargetScan convention, computed by me from the miRBase
mature sequences above; reverse-complement of miRNA nt 2–8 in DNA):

| # | Feature | miRNA (cell type) | 7mer-m8 (DNA) | 7mer-A1 (DNA) | 8mer (DNA) |
|---|---|---|---|---|---|
| M21 | `mir122_site` | miR-122-5p (**liver/hepatocyte**) | `ACACTCC` | `CACTCCA` | `ACACTCCA` |
| M22 | `mir1_206_site` | miR-1-3p / miR-206 (**skeletal muscle**) | `ACATTCC` | `CATTCCA` | `ACATTCCA` |
| M23 | `mir133a_site` | miR-133a-3p (**skeletal muscle**) | `GGACCAA` | `GACCAAA` | `GGACCAAA` |
| M24 | `mir142_site` | miR-142-3p (**hematopoietic / lymphocyte**) | `ACACTAC` | `CACTACA` | `ACACTACA` |

- M21 is the one I would trust most: `ACACTCC` is exactly the S1/S2 seed match that makes HCV
  liver-tropic, it is only 7 nt so it occurs at usable frequency in 300–1000 nt, and its
  mechanism is *positive* for translation. **Count it in the whole sequence and specifically in
  the first 60 nt**, since S1/S2 are at HCV nt 22–28 and 38–43 — a 5'-window-restricted count is
  closer to the mechanism than a whole-sequence count.
- M23 caveat: miRBase here gives the 22-nt form `UUUGGUCC…`, making nt 2–8 = `UUGGUCC` →
  `GGACCAA`. Older/alternative annotation of the mature miR-133a starts `UUGGUCC…`, which gives
  nt 2–8 = `UGGUCCC` → `GGGACCA`. **Compute both** (`GGACCAA` and `GGGACCA`) rather than
  guessing which annotation TargetScan used.
- M22/M24 depend on claims about where those miRNAs are expressed, which I did **not** source in
  this session (see Gaps). They are cheap to compute and worth including as exploratory features,
  but they should be labelled as expression-inferred, not mechanistically demonstrated for IRESs.
- A1CF-derived features: `TTT[ACGT][AT]T` (the APOBEC1-complex AU-rich high-affinity element) and
  general AT-richness in a 5' window. Because A1CF/RBM47/ESRP2 are the only strictly liver-only
  RBPs available, and hepatocyte activity anticorrelates with the other two cell types, an
  AT-rich-element density feature is the cleanest available liver-direction candidate besides
  miR-122. But note: no source links A1CF, RBM47 or ESRP2 to **any** IRES. This is expression-only
  inference.

### Gaps

- The literal nucleotide sequence of the apoB **mooring sequence** was not confirmed. The
  frequently quoted `UGAUCAGUAUA` was *not* returned by any source I searched — do not hard-code
  it without checking Mehta & Driscoll or Lellek et al. 2000. Only the coordinates (6671–6681)
  and the `UUUN[A/U]U` AU-rich element are verified here.
- Tissue specificity of miR-1/miR-206 (muscle), miR-133a (muscle) and miR-142-3p (hematopoietic)
  is well established in the field but was **not sourced in this session**. Cite before writing.
- RBM47 and ESRP2 binding motifs were not retrieved at all.
- No source was found linking any liver-enriched *protein* RBP to HCV-like type III IRES
  hepatotropism; the liver-tropism literature I touched attributes it to miR-122, not to a
  liver-specific ITAF.

---

## Q5. Muscle- and T-cell-enriched RBPs with known motifs

### Takeaway

For muscle there are real candidates with large expression contrasts — CSDE1/unr (1250 nTPM,
motif published), YBX1 (1911 nTPM, motif not verified here), RBM24 and RBM38 (293 / 261 nTPM,
essentially absent from liver and T cells, motifs not verified here), plus MBNL1 — and Godet's
review independently names hnRNP M, p54nrb/NONO and eEF1A2 as muscle ITAFs. For CD8+ T cells
there is **no T-cell-specific RBP with a published motif**; the only usable signals are
quantitative (HNRNPA1/HNRNPC/SRSF3/EIF3D high, HNRNPL ~absent) and CELF2.

### Cited Findings

- Muscle ITAFs named in the review: **hnRNP M** (FGF1 IRES; "myoblast differentiation, muscle
  regeneration"), **p54nrb/NONO** (c-myc, L-myc, N-myc, APAF1, FGF1; same tissue note),
  **eEF1A2** (utrophin A IRES; "muscle regeneration"; may bind a tRNA-like structural element),
  **hnRNP K** ("myoblast differentiation") — [Godet et al., IJMS 2019, Table 1](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6412753/).
  Also muscle-adjacent: **VASH1** (FGF1 IRES; "hypoxic cardiomyocytes, ischemic heart") — [same](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6412753/).
- HPA calls **CSDE1 "Tissue enhanced — skeletal muscle 1250.0 nTPM"** and **YBX1 "Tissue enhanced
  — skeletal muscle 1910.6 nTPM"**; RBM24 is 293.2 in skeletal muscle vs 1.1 liver and 0.0–0.1 CD8;
  RBM38 is 261.1 vs 14.1 and 7.9–10.4; MBNL1 176.8 vs 44.1 and 62.8–67.0; CELF2 is 60.5/52.9 in
  CD8 T cells vs 4.0 liver and 16.3 muscle; HNRNPL is 1.6–1.7 in CD8 T cells vs 92.4 liver and
  121.6 muscle — [Human Protein Atlas API](https://www.proteinatlas.org/), retrieved 2026-12-20.
- The only *lymphocyte* statement in the ITAF review is that sumoylated hnRNP K activates the
  c-myc IRES in Burkitt's lymphoma cells — [Godet et al. 2019](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6412753/).
  HPA puts HNRNPK at 387.4/355.6 in CD8 T cells vs 334.9 liver and 300.3 muscle — a real but small
  (~1.2×) enrichment — [Human Protein Atlas API](https://www.proteinatlas.org/).

### Inferences

- The only muscle-direction feature I can both motif-justify and expression-justify is **CSDE1/unr**:
  use M14 (`[CGT]AAG[AGT]A`, iCLIP) and M15 (purine run `[AG]{8,}`), and expect a *positive*
  coefficient for myotubes. Because myotube and T-cell targets correlate +0.74 while CSDE1 is
  7× higher in muscle than in CD8 T cells, this is one of the few features that could separate
  the two correlated cell types rather than just separating liver from the rest.
- Candidate muscle motifs whose protein expression is strongly muscle-restricted but whose motifs
  I could not verify: RBM24 (GU-rich), RBM38, MBNL1 (YGCY). If these are implemented, label them
  **expression-inferred with unverified motif** — they are the weakest class in this report.
- For CD8+ T cells, the honest answer is that there is no motif-level handle. The practical
  substitute is to lean on the *liver-high / T-cell-low* and *T-cell-high / liver-low* contrasts
  among ubiquitous ITAFs (PTBP1 and HNRNPL on the liver side; HNRNPA1, HNRNPC, SRSF3, EIF3D on
  the T-cell side) and let the model learn signs, plus the miR-142-3p site (M24).

### Gaps

- RBM24, RBM38, MBNL1 and YBX1 motifs were not retrieved from any source in this session.
- No eCLIP or RNAcompete motif was retrieved for hnRNP M, NONO/p54nrb or CELF2.
- No T-cell-restricted RBP with a published motif was found at all. I consider this a real
  negative result, not just a search failure: the ITAF literature's lymphocyte coverage is one
  cell-line observation.

---

## Q6. Which motifs have quantitative evidence of affecting IRES activity vs. expression-only association

### Takeaway

Only a handful of rows rest on a measured effect on IRES activity. Ranked by evidence quality:
PTBP1's (CCT)n repeat and PCBP2's poly-C are the two with direct functional IRES data; hnRNP A1,
CSDE1, SRSF3 and HuR have solid binding data but IRES effects shown at the protein (not motif)
level; everything tissue-restricted is expression-only.

### Cited Findings

- **Tier A — motif-level, measured effect on internal initiation.**
  - PTBP1 (CCU)n / `(CCT){2,}`: identified as "a motif that mediates polypyrimidine tract-binding
    protein-dependent internal ribosome entry" — [Genes Dev 19:1556](https://genesdev.cshlp.org/content/19/13/1556.abstract).
  - PCBP2 poly-C / stem–loop IV: PCBP2 alone sufficient to stimulate 48S formation on the
    poliovirus IRES — [PMC9778869](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9778869/);
    the SELEX-optimal site is three C-patches in single-stranded context — [PMC549569](https://pmc.ncbi.nlm.nih.gov/articles/PMC549569).
  - miR-122 S1/S2 seed matches in the HCV 5'UTR: defined positions (nt 22–28, 38–43), mutagenesis-mapped
    supplementary pairing, and a measured effect on translation and stability — [PMC11107659](https://pmc.ncbi.nlm.nih.gov/articles/PMC11107659);
    [PMC6182169](https://pmc.ncbi.nlm.nih.gov/articles/PMC6182169).
- **Tier B — protein shown to act on IRESs; motif from binding assays, not from IRES mutagenesis.**
  hnRNP A1 (SELEX Kd ~1 nM; ITAF for XIAP/FGF2/c-myc/APAF1/HIF1α — [affinage/Burd & Dreyfuss](https://affinage.wi.mit.edu/api/gene/HNRNPA1);
  [Godet 2019](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6412753/)); CSDE1/unr (SELEX Kd 10 nM
  + iCLIP motif; purine-rich loop on APAF1 IRES — [Sci Rep 2018](https://doi.org/10.1038/s41598-018-20518-7);
  [Godet 2019](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6412753/)); SRSF3 (ESE consensus +
  structure; RBM4/SRSF3-class factors act on viral IRESs — [NAR 39:9413](https://academic.oup.com/nar/article/39/21/9413/1103011);
  [Godet 2019](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6412753/)); HuR (AREs; ITAF for
  IGF1R/XIAP/Bcl-XL — [affinage](https://affinage.wi.mit.edu/api/gene/ELAVL1); [Godet 2019](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6412753/)).
- **Tier C — expression-only.** A1CF, RBM47, ESRP2 (liver-only but no IRES link); RBM24, RBM38,
  MBNL1, YBX1, CELF2 (tissue-contrasted, motif unverified or no IRES link) — [Human Protein Atlas API](https://www.proteinatlas.org/).
- **Explicit negative controls on motif-based prediction.** CSDE1's authors state the SELEX
  consensus "is not predictive for Csde1 binding" in transcripts — [Sci Rep 2018](https://doi.org/10.1038/s41598-018-20518-7).
  RNAcompete motifs were dissimilar to in-vivo CLIP for 11 of 52 proteins tested, and the method
  presents motifs in unstructured context — [Genome Biology 2013](https://genomebiology.biomedcentral.com/track/pdf/10.1186/gb-2013-14-8-130).
  PTB sites in the EMCV IRES sit in hairpin and internal loops, i.e. accessibility matters —
  [PMC1370870](https://pmc.ncbi.nlm.nih.gov/articles/PMC1370870).

### Inferences

- Given 1686 training examples, the defensible table is roughly **24 motifs**: M01–M24 above. I
  would implement them in three blocks and let the model's feature importances arbitrate:
  Tier A (M01–M08, M21) first, Tier B (M09–M18) second, Tier C (M19–M20, M22–M24 plus the A1CF
  AU-element) last and clearly flagged.
- Because three independent sources say accessibility/structure modulates these same motifs
  (PCBP's single-stranded C-patches, PTB's hairpin-loop pyrimidine tracts, RNAcompete's
  unstructured-context bias), a **motif count weighted by predicted unpairedness** (e.g. RNAplfold
  accessibility over the motif window) is likely to beat a raw count. If only raw counts are
  computed, expect the motif features to underperform relative to the literature's claims.
- Positional windows: the miR-122 site is mechanistically 5'-proximal (HCV nt 22–43), PCBP2 acts
  on stem-loop IV (5' half of a type I IRES), and PTB tracts in EMCV are mid-IRES. 5'-window
  counts are therefore better motivated than 3'-window counts for every Tier A motif. A 3'-window
  count is mainly justified for HuR/ARE-type motifs, which are 3'UTR factors.

### Gaps

- I found **no** study that measures a *quantitative, cell-type-resolved* IRES activity effect for
  any motif across muscle, lymphocyte and hepatocyte backgrounds. The cell-type axis of this
  report is assembled from (ITAF identity) × (HPA expression), not from any experiment that
  measured the same IRES in all three cell types. This is the central weakness of a motif-based
  approach to our between-cell-type scoring, and it should be said plainly.
- ENCODE eCLIP peak-derived motifs (Van Nostrand et al.) were not retrieved; they are the best
  available in-vivo motif set for PTBP1, HNRNPC, PCBP1/2, SRSF3, ELAVL1, CSDE1 and would upgrade
  several Tier B/C rows.
- No PWMs were obtained (ATtRACT 403; CISBP-RNA, RBPDB, oRNAment and RBPmap not fetched).
