# LIMO Reproducibility Guide

This folder contains the public reproducibility materials for evaluating LIMO's
local media indexing, cached-rescan behavior, and functional face-feedback
workflow.

The committed artifacts in this area are intended to let another developer or
reviewer rerun the benchmark scripts, inspect the aggregate CSV results, and
regenerate analysis tables and plots. Local datasets, SQLite databases, machine
metadata, drafts, and planning notes are intentionally excluded from Git.

## Public Files

| File | Purpose |
| --- | --- |
| `README.md` | Reproduction instructions for benchmark and analysis results. |
| `analysis-requirements.txt` | Notebook-only analysis dependencies. |
| `results-analysis.ipynb` | Reproducible analysis notebook for tables and plots. |

Related repository files:

| Path | Purpose |
| --- | --- |
| `scripts/benchmark_indexing.py` | Runs non-GUI indexing benchmarks. |
| `scripts/validate_face_feedback.py` | Runs functional CelebA face-feedback validation. |
| `scripts/collect_system_metadata.py` | Captures OS, dependency, hardware, and commit metadata. |
| `results/reproducibility/*.csv` | Aggregate benchmark and validation outputs. |

## Local-Only Inputs

The benchmark scripts expect source images under `research/datasets/`. These
files are downloaded locally and are not committed to the repository.

### COCO 2017 Validation Images

Used by the indexing and cached-rescan benchmarks.

Download the `2017 Val images [5K/1GB]` archive from the official
[COCO download page](https://cocodataset.org/#download), or use the direct
archive URL:

```text
http://images.cocodataset.org/zips/val2017.zip
```

PowerShell download and extraction:

```powershell
New-Item -ItemType Directory -Force research\datasets | Out-Null
curl.exe -L -o research\datasets\val2017.zip http://images.cocodataset.org/zips/val2017.zip
Expand-Archive -Path research\datasets\val2017.zip -DestinationPath research\datasets -Force
```

After extraction, the images should be available at:

```text
research/datasets/val2017/
```

### CelebA Align&Cropped Images

Used by the functional face-feedback validation.

Use the official [CelebA dataset page](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html)
and its linked
[Google Drive download folder](https://drive.google.com/drive/folders/0B7EVK8r0v71pWEZsZE9oNnFzTm8?resourcekey=0-5BR16BdXnb8hVj6CNHKzLg).
Download the full Align&Cropped package if available; it should include the
image folder plus annotation/evaluation files. If downloading individual
assets, keep these files:

```text
research/datasets/CelebA/
  Anno/identity_CelebA.txt
  Eval/list_eval_partition.txt
  Img/img_align_celeba/
  README.txt
```

The CelebA site lists dataset usage restrictions, including non-commercial
research use. Do not redistribute the downloaded images.

 The dataset directory is ignoredby `.gitignore`. Please do not commit downloaded COCO or CelebA files.

Generated SQLite databases and local run metadata are also ignored:

```text
results/reproducibility/*.db
results/reproducibility/run_metadata*.json
```

The aggregate CSV files are the shareable outputs.

## Setup

Run all commands from the repository root:

```powershell
cd <repo-root>
```

Install application and benchmark dependencies:

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Install notebook-only analysis dependencies:

```powershell
.venv\Scripts\python.exe -m pip install -r research\reproducibility\analysis-requirements.txt
```

## Fresh COCO Indexing Benchmarks

This runs three fresh-database trials for each scale: 100, 500, 1000, and 5000
images.

```powershell
$scales = @(100, 500, 1000, 5000)
$trials = @(1, 2, 3)

foreach ($scale in $scales) {
  foreach ($trial in $trials) {
    $runId = "coco-$scale-t$trial"
    if ($trial -eq 1) {
      $dbPath = "results\reproducibility\limo_$scale.db"
    } else {
      $dbPath = "results\reproducibility\limo_${scale}_t$trial.db"
    }

    .venv\Scripts\python.exe scripts\benchmark_indexing.py `
      --input research\datasets\val2017 `
      --db $dbPath `
      --limit $scale `
      --out results\reproducibility `
      --fresh-db `
      --trial-id $runId `
      --run-id $runId `
      --dataset-name COCO2017-val
  }
}
```

Fresh indexing writes rows to:

```text
results/reproducibility/indexing_scaling.csv
results/reproducibility/stage_timing.csv
```

## Cached-Rescan Benchmarks

Run cached-rescan benchmarks after fresh indexing. These commands intentionally
omit `--fresh-db`, reuse the first-trial databases, and verify that unchanged
files are skipped.

```powershell
foreach ($scale in @(100, 500, 1000, 5000)) {
  $runId = "coco-$scale-cache-t1"
  $dbPath = "results\reproducibility\limo_$scale.db"

  .venv\Scripts\python.exe scripts\benchmark_indexing.py `
    --input research\datasets\val2017 `
    --db $dbPath `
    --limit $scale `
    --out results\reproducibility `
    --trial-id $runId `
    --run-id $runId `
    --dataset-name COCO2017-val
}
```

Cached-rescan performance must be read from:

```text
results/reproducibility/indexing_scaling.csv
```

Use rows where:

```text
fresh_db = false
```

Do not use `stage_timing.csv` for cached-rescan performance. Cached files skip
image decoding, face extraction, thumbnailing, and database writes, so those
stage timing columns are zero by design. The correct cached-rescan fields are:

```text
total_time_s
photos_per_sec
added_count
skipped_count
error_count
```

## CelebA Feedback Validation

This validation checks that face search returns expected same-identity matches
and that feedback can add a positive template while excluding a rejected false
positive.

```powershell
.venv\Scripts\python.exe scripts\validate_face_feedback.py `
  --celeba-root research\datasets\CelebA `
  --db results\reproducibility\celeba_feedback_wide.db `
  --out results\reproducibility `
  --fresh-db `
  --trial-id celeba-feedback-wide-t1 `
  --run-id celeba-feedback-wide-t1 `
  --identities 20 `
  --images-per-identity 5 `
  --tolerance 0.75
```

This writes aggregate outputs to:

```text
results/reproducibility/retrieval_functional_checks.csv
results/reproducibility/feedback_example.csv
```

## Analysis Notebook

Before opening the notebook, install the notebook dependencies into the
repository virtual environment:

```powershell
.venv\Scripts\python.exe -m pip install -r research\reproducibility\analysis-requirements.txt
```

In VS Code, open `research/reproducibility/results-analysis.ipynb`, choose
`Select Kernel`, and select the Python interpreter from `.venv`. The first code
cell verifies the active kernel and dependency imports before running the
analysis. If `.venv` does not appear in the kernel picker, run the dependency
installation command above and reload the VS Code window.

If VS Code still does not list `.venv`, register it as a named Jupyter kernel:

```powershell
.venv\Scripts\python.exe -m ipykernel install --user --name limo-reproducibility --display-name "LIMO Reproducibility (.venv)"
```

Then choose `Select Kernel` -> `Existing Jupyter Kernels` -> `LIMO
Reproducibility (.venv)`.

Alternatively, launch Jupyter from the repository virtual environment:

```powershell
.venv\Scripts\python.exe -m notebook research\reproducibility\results-analysis.ipynb
```

Run all cells. The notebook reads the result CSVs and writes reproducible
analysis outputs to:

```text
results/reproducibility/analysis/tables/
results/reproducibility/analysis/figures/
results/reproducibility/analysis/scaling_fit.json
```

Main generated tables:

```text
fresh_indexing_summary.csv
cached_rescan_summary.csv
stage_timing_summary.csv
feedback_example_wide.csv
```

Main generated figures:

```text
indexing_time_scaling.png
db_size_scaling.png
cached_rescan_speedup.png
stage_breakdown.png
```

## Current Result Snapshot

Fresh indexing over COCO 2017 validation images:

| Images | Runs | Mean Time (s) | Photos/sec | Peak RAM (MB) | DB Size (MB) | Errors |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 3 | 23.795 +/- 0.729 | 4.205 +/- 0.127 | 282.052 | 1.020 | 0 |
| 500 | 3 | 102.609 +/- 2.536 | 4.875 +/- 0.119 | 292.199 | 4.961 | 0 |
| 1000 | 3 | 198.733 +/- 3.195 | 5.033 +/- 0.081 | 299.038 | 9.914 | 0 |
| 5000 | 3 | 958.820 +/- 8.484 | 5.215 +/- 0.046 | 341.211 | 49.613 | 0 |

Scaling fit from the three-trial means:

```text
Indexing time R^2: 0.999988
DB size R^2:       1.000000
Estimated rate:    5.249 photos/sec
DB growth:         0.00992 MB/image
```

Cached rescans:

| Images | Cache Time (s) | Speedup vs Fresh Mean | Skipped | Errors |
| ---: | ---: | ---: | ---: | ---: |
| 100 | 0.032 | 743.6x | 100 | 0 |
| 500 | 0.119 | 862.3x | 500 | 0 |
| 1000 | 0.271 | 733.3x | 1000 | 0 |
| 5000 | 1.199 | 799.7x | 5000 | 0 |

CelebA feedback validation:

```text
Indexed images: 96
Expected matches: 5
Returned results after feedback: 34
Expected match returned: true
Negative feedback excluded: true
```
