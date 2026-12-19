# Extension dataset — bulk RNA-seq reference profiles for the three cell types

Optional companion data for the Winter Omics Hackathon IRES task. **It changes nothing about
the task, the benchmark or the scoring** — it is context you may use, or ignore.

## What this is, and what it is for

Baseline bulk RNA-seq counts for the three cell types the IRES screen was run in.
Its purpose is **qualitative**: to show you the transcriptional pattern that distinguishes a
myotube from a hepatocyte from a CD8+ T cell — which genes are on in each cell type.

**It is **not** a quantitative resource.** Do not treat the numbers as a calibrated
measurement of how much more a gene is expressed in one cell type than another.

| Cell type    | Submission column | GEO series | Samples | Material                                                                                                                                                                 |
| ------------ | ----------------- | ---------- | ------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Myotubes     | `rel_mtubes`      | GSE81965   | 5       | Muscle precursor cells from 5 donors (vastus lateralis), differentiated in vitro to myotubes; 0 h, before insulin. All donors non-obese, BMI 20.1-25.9, age 50-62, 2F/3M |
| Hepatocytes  | `rel_hepa`        | GSE146023  | 3       | Cryopreserved primary human hepatocytes, day 4 in culture, 3 replicates                                                                                                  |
| CD8+ T cells | `rel_tcell`       | GSE245739  | 5       | Primary CD8+ T cells from 5 donors, control construct, unstimulated                                                                                                      |

13 samples, 39,376 genes. Each cell type is one homogeneous condition, so within a cell type
the samples differ only by donor or replicate.


These are NCBI's  uniformly computed counts: every human RNA-seq run deposited in GEO is aligned to genome assembly GCA_000001405.15 with HISAT2, and runs passing a 50% alignment rate are summarised with Subread featureCounts against one annotation. All three series therefore share one pipeline, one reference and one set of row identifiers, and the matrices concatenate directly.

Source: https://www.ncbi.nlm.nih.gov/geo/info/rnaseqcounts.html

## Files

- `counts_myotubes_GSE81965.tsv`, `counts_hepatocytes_GSE146023.tsv`,
  `counts_cd8_tcells_GSE245739.tsv` — raw counts, genes x samples
- `counts_all_celltypes.tsv` — all 13 samples in one matrix
- `sample_metadata.tsv` — one row per sample: cell type, series, title, and the donor fields
  each series provides
- `gene_info.tsv` — row identifier to gene symbol
- Rows are **NCBI Entrez GeneIDs**. Columns are **GSM accessions**, matching `sample_metadata.tsv`.

## Using it

These are raw counts. Normalise before comparing anything: CPM, TMM or DESeq2 size factors.
Depth differs between the series — myotubes 41-71 M assigned reads, CD8+ T cells 16-21 M,
hepatocytes 10-13 M.

**Gene symbols are a convenience.** They come from Ensembl BioMart (Ensembl Genes 116) mapped
from Entrez GeneID, not from NCBI's own annotation table, so they can disagree at the edges.
14,418 of the 39,376 rows have no symbol — mostly non-coding, withdrawn and model entries.
239 symbols map to more than one GeneID. The NCBI's GeneIDs are authoritative; the symbols are not.
## Attribution

Data from NCBI GEO, series GSE81965, GSE146023 and GSE245739; please cite the original
studies if you use them. NCBI disclaimer and copyright notice:
https://www.ncbi.nlm.nih.gov/home/about/policies/
