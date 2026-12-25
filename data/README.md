# Data

## What is here

```
raw/            AlphaGenome scoring output, as the 2025 jobs wrote it
  json/         "early"  — a separate earlier sample
  json2/        "run_1k" — first batch of the main sample
  json3/        "run_3k" — first three batches of the main sample
  hpc_run/      "run_5k" — the complete main sample, 15 part files
processed/      one table per run, built by scripts/build_dataset.py
  <run>.csv.gz             id, label, gene metadata, five scores, derived columns
  <run>.provenance.json    input hashes, row counts, what was dropped and why
```

`processed/` is generated. Delete it and run `scripts/build_dataset.py` to rebuild.

## How the four runs relate

`run_1k` ⊂ `run_3k` ⊂ `run_5k`. They are not independent samples: one draw of 5,000
variants per class, saved in growing batches as the scoring jobs progressed. `early` is a
separate earlier draw that overlaps `run_1k` by only 112 variants.

Quoting a result from more than one of the nested runs as if they were separate
experiments would be double counting. `run_5k` is the default for that reason — it
contains the other two.

`scripts/inventory.py` prints the overlap and the per-run counts.

## Where the variants come from

ClinVar GRCh38 VCF, NCBI, retrieved 2025-08-25. Variants asserted Pathogenic and
variants asserted Benign were sampled 5,000 per class with seed 42. ClinVar is public and
unrestricted.

Labels are clinical assertions submitted to ClinVar. They are not experimental ground
truth, and their quality varies with the submitter and the review status.

## How the five scores were computed

The scoring step is **not re-run by this repository**. The scores here are the 2025 run's
output; reproducing every result in `results/` needs only the files in `raw/`, and no
AlphaGenome API key.

For the record, each score is the mean of the top 10% of a scorer's output over a 1 Mb
window:

| score | window |
|---|---|
| `gene_lfc` | the nearest gene's span, resized to 1 Mb; rows filtered to that gene |
| `splice` | the nearest gene's span, resized to 1 Mb |
| `center_mask_atac` | variant position ±1 kb, resized to 1 Mb |
| `H3K4me3` | variant position ±1 kb, resized to 1 Mb |
| `H3K27ac` | variant position ±1 kb, resized to 1 Mb |

The nearest gene is taken from GENCODE v48. Each record carries the gene's name, id,
span, strand, biotype and the variant's distance to it; `nearest_gene` is what the
gene-held-out split groups on.

Records missing a score are dropped, never imputed, and the count is reported per score
in every run of `scripts/build_dataset.py`. Gaps occur only in `gene_lfc` and `splice`
(1–2% of records); the three chromatin scores are complete.

## Redistribution

The variants are public ClinVar records. The scores in `raw/` are model output generated
by the author over those public variants. Anyone planning to redistribute this directory
further should check the AlphaGenome terms that applied when the scores were produced —
that question is about the scores, not about the ClinVar coordinates or the code.
