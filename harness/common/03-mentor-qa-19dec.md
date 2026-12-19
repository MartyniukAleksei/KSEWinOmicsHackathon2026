# Mentor Q&A — Key Strategic Insights (19.12.2026)

Extracted from the recorded mentor session with Yuria-Pharm (YP Biotech).

## 1. Generalisation & Biological Descriptors (SAR)
- The partner plans to use (or adapt) the pipeline to screen much larger sequence libraries
  in the future, with follow-up wet-lab validation on unseen sequences.
- Points win the hackathon, **but** generalisable approaches and interpretable
  **structure–activity relationships (SAR)** are explicitly valued for the presentation:
  RNA secondary structure motifs, sequence motifs, ITAF binding sites, and flanking context.
- This directly validates our two-protocol evaluation (`cluster` + `family`) and our
  `GBDT + RNA-FM v2` ensemble (which gains `+0.68` to `+1.78` on unseen families).

## 2. Bonus Track Confirmed: Hepatocytes (`hepa`) Only
- **Target cell type:** `hepa` (hepatocytes) — the partner's primary cell line.
- **Strict training rule:** must **not** use `mtubes` or `tcell` training labels from
  `WinOmicsHack_YP_IRES_train.tsv`. External data / pretrained models / augmentation are
  explicitly allowed.
- **Scoring:** 9 points total = 3 points each for Blocks 1, 2, 3 (no Block 4).
- **Advice:** always submit a bonus prediction (even 1–3 points can decide placement).
  Our `M5 hepa` specialist (`src/bonus.py`) already obeys the `hepa`-only rule and beats
  the main model on both protocols (`3.65 / 9` cluster, `2.96 / 9` family). Note: our
  multi-task `M4 v2` saw `mtubes`/`tcell`, so it must **not** be blended into the bonus
  submission unless retrained `hepa`-only.

## 3. Submission Mechanics & Deadline
- **Final commit deadline:** **11:00 EET** (public GitHub repo).
- After the repo freeze at 11:00, organisers release the benchmark CSV (`guid, sequence`).
- Teams run their frozen pipeline on their own compute and submit `submission_StayHard.csv`.
  Organisers may audit reproducibility against the committed repo.
