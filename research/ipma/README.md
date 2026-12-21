# Evaluation protocol: interactive face retrieval in LIMO

Target venue: Information Processing & Management: Applications (IPMA).
System under test: LIMO 1.7.2 engine (`limo_project/engine`), tag `v1.7.2`.
This protocol was written and committed **before** any of the experiments below were run.
Deviations discovered while running are recorded in the *Deviations* section at the end,
with the date and the reason; nothing above that section is edited after results exist.

## 1. Research questions and hypotheses

| ID | Question | Hypothesis (directional where we have a prior) |
|---|---|---|
| RQ1 | How accurately does LIMO's offline query-by-example face search retrieve the faces of a person, end to end (detection + embedding + ranking + fixed cut-off)? | H1a: ranking quality on detected faces is high (mean AP > 0.8 on LFW). H1b: end-to-end recall on personal photos is limited by detection at the 1024 px analysis size, not by ranking. |
| RQ2 | How much do the user's yes/no answers improve retrieval, and which of LIMO's three feedback mechanisms contribute? | H2a: each mechanism adds to set F1 per answer given: templates < +negative templates < +learned tolerance. H2b: asking about uncertain faces (LIMO's review) reaches a given F1 with fewer answers than answering results in display order or at random. H2c: re-asking doubtful answers recovers part of the loss caused by mistaken answers. |
| RQ3 | How does incremental indexing affect processing time and resource use when a library changes? | H3a: re-index cost is proportional to the number of new or changed files, not library size. H3b: the incrementally updated index is identical to a fresh index of the final library. H3c: renames and moves cost as much as new files (path-keyed index). |
| RQ4 | How does LIMO compare with alternative face models and with an existing self-hosted photo system? | No directional hypothesis; descriptive comparison of accuracy and cost. |
| P | What privacy properties hold in practice? | Descriptive audit: network egress, data at rest, deletion. |

## 2. Data

All datasets are public research datasets, used unmodified and not redistributed. No face images are reproduced in the paper.

| Dataset | Role | Size | Ground truth |
|---|---|---|---|
| Gallagher Collection Person Dataset (Gallagher & Chen, CVPR 2008) | Primary: a real family photo collection | 589 photos, 931 labelled faces, 32 people | Eye coordinates + person id per face |
| LFW (Huang et al., 2007), original (non-aligned) images | Scale + verification sanity check | 13,233 photos, 5,749 people | Person id per photo (the centred face); 6,000 official pairs |
| COCO 2017 val (Lin et al., 2014) | RQ3 indexing workload | 5,000 photos | none needed |

Ground-truth assignment of detected faces:
- **Gallagher**: a detection is assigned to a labelled face when both labelled eye points lie inside the detected box; ties are broken by the distance between the eye midpoint and the box centre; assignment is one-to-one (greedy by that distance). Unassigned detections are *unknown* faces (unlabelled bystanders or false detections) and are non-relevant to every query. Unassigned labelled faces are *missed* by detection.
- **LFW**: the detection whose box contains the image centre is the labelled person; if several do, the one whose centre is nearest the image centre. Other detections are unknown. A photo with no such detection is a missed face.

## 3. Pipeline settings (as shipped)

`load_and_downscale_image(max_edge=1024)` then `extract_faces_and_embeddings` (dlib HOG detector, upsample 1, 5-point alignment, ResNet encoder, 1 jitter). Search: `search_similar_faces`, Euclidean distance, default tolerance 0.55. Feedback: `face_learning` (negative templates, learned tolerance clamped to 0.35–0.70 after ≥3 answers with at least one yes and one no, review band 0.08, review list = `doubtful_answers[:10] + review_candidates(limit=20)`).

## 4. RQ1: retrieval effectiveness

Queries: every labelled detected face whose person has at least one other labelled detected face (leave-one-out query-by-example). Gallery: every other detected face in the same collection, unknowns included.

Metrics per query:
- Ranking over detected faces: AP, P@10, nDCG@10 (binary gains), R-precision.
- Set at the default tolerance 0.55 (what the user sees): precision, recall, F1. Recall is reported two ways: over detected faces of the person (*ranking recall*) and over all labelled faces of the person (*end-to-end recall*, missed detections count as not retrieved). Precision of an empty result set is undefined; we report the share of empty results and average precision over non-empty sets; F1 of an empty set is 0.
- Detection recall per collection (labelled faces found / labelled faces).

Aggregation: mean over queries and, because Gallagher is dominated by a few people, also the identity-macro mean (mean over people of their query means). 95% confidence intervals by cluster bootstrap over identities (10,000 resamples, seed 20261220).

Secondary factor: analysis size `max_edge` ∈ {1024 (shipped), 2048}, reporting detection recall, retrieval, and per-photo time.

Sanity check: LFW 10-fold verification accuracy on the official 6,000 pairs (threshold chosen on 9 folds, tested on the 10th). Pairs with a missing detection count as errors (conservative); accuracy on fully-detected pairs is also reported.

## 5. RQ2: simulated-user evaluation of feedback

A simulated user answers with the ground truth (yes if the face belongs to the reference person, otherwise no, unknown faces included). Simulated users are a standard way to evaluate relevance feedback without a user study; the threats are discussed in the paper.

Sessions: Gallagher, every person with ≥2 detected labelled faces, up to 10 reference faces per person chosen at random (seed 20261220). LFW, every person with ≥5 detected labelled faces, one random reference face each; gallery = the whole LFW detected set (≈13k faces).

Feedback models (ablation):
- M0: no feedback.
- M1: confirmed faces become templates, a rejected face is excluded itself (the v1.0.0 `search_similar_faces`, vendored verbatim from tag `v1.0.0`).
- M2: M1 + negative templates (a face nearer a rejected face than the person is hidden); fixed tolerance 0.55. This is the shipped `search_similar_faces`.
- M3: M2 + learned per-person tolerance (`learned_tolerance`), applied as the app applies it.

Question selection (which face the user answers next):
- S-scan: the user answers shown results in display order (closest first), skipping answered faces. Tolerance updates after each answer (grid behaviour).
- S-rand: a random unanswered shown result (seeded).
- S-rev: LIMO's review dialog: the list `doubtful_answers[:10] + review_candidates(limit=20)` is computed when the dialog opens; the user answers it in order; the learned tolerance is applied when the dialog closes; a new dialog opens while budget remains. If the list is empty the session stops (LIMO has nothing to ask).
If a selector has nothing left to show, the session stops and later budgets keep the last state.

Budget: up to 30 answers. After every answer the result set at the current tolerance is scored (precision, ranking recall, F1 over detected faces).

Primary outcome: normalised area under the F1-vs-answers curve over 0..30 (AUC-F1), per session. Secondary: answers until F1 ≥ 0.9 (censored at 30), F1 at 5/10/20/30 answers.

Tests: paired two-sided Wilcoxon signed-rank tests on AUC-F1 between (i) M1 vs M2 vs M3 under S-rev and S-scan, (ii) S-rev vs S-scan vs S-rand under M3. Holm correction across the family; report effect size as the median paired difference with bootstrap 95% CI (sessions clustered by person).

Answer noise (H2c): each answer is flipped with probability ε ∈ {0.05, 0.10} (seeded). Compare M3+S-rev as shipped (doubtful answers are re-asked; a re-asked answer is subject to the same noise) against the same without re-asking.

## 6. RQ3: incremental indexing

The real `scan_library` with the shipped default of `min(4, cpu_count)` worker processes, writing to a fresh SQLite database through `DatabaseManager`. Library: 4,500 COCO val2017 photos; the other 500 are a held-out pool.

Scenarios, each starting from the same fully-indexed base state (database copied from a snapshot, folder restored):
fresh full index; unchanged rescan; add 1% / 10% (from the pool); touch 1% / 10% (mtime +1 s, content unchanged); rename/move 10% into a new subfolder; delete 10%.

Measured: wall time (`ScanSummary.seconds`), photos analysed, peak summed RSS of the process tree and peak per-process RSS (psutil, 100 ms sampling), process CPU time, database size. Three trials per scenario. Equivalence (H3b): after each 10% scenario, compare per-file face encodings and face counts with a fresh index of the final folder (bitwise equality of encodings; for available files only).

Scaling: fresh index of 1,000 and 4,500 photos with 1, 2 and 4 workers (3 trials at 4 workers, 1 trial otherwise). A constrained configuration (process affinity to 2 logical CPUs, 2 workers) approximates a low-end PC; it is reported as an approximation, not as a measurement on low-end hardware.

All RQ3 timing runs are executed with no other experiment running.

Hardware: Intel Core i9-12900H (14 cores / 20 threads), 31.7 GB RAM, Windows 11, Python 3.12.10; full metadata saved per run.

## 7. RQ4: comparison

(a) Face-model alternatives on the same harness and data: dlib HOG + ResNet (LIMO), dlib CNN (MMOD) detector + ResNet, OpenCV YuNet detector + SFace embedding. Measures: Gallagher detection recall, RQ1 metrics, LFW verification accuracy, per-photo CPU time. Thresholds for set metrics: LIMO's shipped 0.55 for dlib; for SFace, the threshold that maximises LFW verification accuracy (chosen on LFW, applied unchanged to Gallagher; dlib's 0.55 is likewise not tuned on Gallagher).

(b) An existing self-hosted, offline-capable photo system: Immich (Docker, CPU, default settings), indexing the Gallagher photos. Measures: time to finish face detection, recognition and clustering; peak container memory; person-level retrieval quality: for each Gallagher person, the Immich person cluster with the highest F1 against that person's labelled faces (an oracle choice that favours Immich), face-level precision/recall/F1. LIMO is scored on the same person-level task from a single reference face (M0) and after 10 answers (M3 + S-rev). Differences in task (clustering vs query-by-example) are reported as a limitation.

## 8. Privacy audit

Static: every network call site in the code. Dynamic: run the app with the offscreen Qt platform through index and search, and record every remote endpoint of the app's processes (psutil, 50 ms). Data at rest: what the SQLite database holds (paths, thumbnails, embeddings, answers), whether it is encrypted, and what happens to the embeddings of photos deleted from the library folder.

## 9. Reproducibility

Every script writes CSV results plus `run_metadata.json` (commit, versions, hardware, seeds). Figures and tables in the paper are generated from these CSVs by a single analysis script. Datasets are downloaded from their official sources; their checksums are recorded.

## Deviations

- **D1 (2026-12-20, added after the first Gallagher RQ1 run).** 50 of the 108 unlabelled Gallagher
  detections lie within 0.40 of some labelled face, so some may be labelled people whose face was not
  annotated in that photo; counting them as non-relevant would understate precision. Added a
  sensitivity analysis: RQ1 repeated with unlabelled detections removed from the searched collection
  (`rq1_retrieval.py --exclude-unknown`), reported as an upper bound next to the primary result. The
  primary analysis is unchanged.
- **D2 (2026-12-20, before any Immich run).** Immich runs CLIP search, OCR and duplicate detection in
  addition to faces, so its default timing is not comparable with LIMO's face-only indexing. A second
  Immich configuration with those jobs disabled (`--config faces-only`) is added; the default run is
  still reported.
- **D3 (2026-12-20, after the first privacy-audit run).** Reading the database code to interpret the
  at-rest results showed that LIMO never enables SQLite `secure_delete` or runs `VACUUM`. A test was
  added to the privacy audit: after the application's own `clear_cache`, search the raw bytes of the
  database files for each face encoding that had been stored. This test was not planned; it is
  reported as exploratory.
- **D4 (2026-12-20, after the first RQ1 results).** The distance analysis behind the RQ1 explanation
  (`rq1_distances.py`: match rates by cut-off, and which pairs of people the different-person matches
  within 0.55 come from) was added after the first RQ1 results; it is descriptive and is reported as
  exploratory.
- **D5 (2026-12-20, before any Immich run).** Two changes for a fair Immich measurement. (a) Immich
  downloads its models on first use; the reset between runs now keeps the model cache, and a
  warm-up (`--warmup`, 3 photos, not scored) downloads the models first, so downloads are not timed.
  (b) Immich defers faces that lack enough similar faces and clusters them in a scheduled job; after
  the queues are idle we run that job once (`facialRecognition`, missing faces only), time it
  separately, and score Immich after it. Scores at the first idle point are also recorded.
- **D6 (2026-12-20, after the first Immich attempt failed to start).** Immich's Postgres image
  refuses a data folder on a Windows drive (Docker Desktop mounts it over a network file system).
  The official compose file was changed in one respect: the database, upload library and thumbnail
  cache are named Docker volumes (Linux storage inside the Docker VM) instead of folders on the
  Windows drive, and the reset between runs removes those volumes. Nothing else in the Immich
  configuration changed. No Immich run had produced data before this change.
- **D7 (2026-12-20, before the RQ4 runs).** Search latency was not in the protocol. Added an
  exploratory measurement (`rq4_latency.py`): time to load the stored embeddings and rank the
  collection, in a real LIMO database, at 14,089 faces (LFW) and at 50,000 and 100,000 faces made
  by adding copies of the LFW encodings with small Gaussian noise (sd 0.01), after 0, 10 and 30
  answers.
- **D8 (2026-12-20, after the Immich runs).** Immich's clusters matched the Gallagher people far
  better than LIMO's cut-off, which questioned the RQ1 explanation (a property of the collection).
  Added an exploratory analysis (`rq1_distances_immich.py`): Immich's own face embeddings (buffalo_l,
  ArcFace, 512-d) were exported from its database after the faces-only run, matched to the labels as
  in RQ4, and the RQ1 distance analysis was repeated with cosine distance at Immich's cut-off (0.5).
- **D9 (2026-12-20, after all results).** The clear-cache finding (D3) was fixed in LIMO 1.7.3 (every
  connection enables SQLite `secure_delete`; clearing vacuums the database and truncates the
  write-ahead log). The privacy audit was rerun unchanged against the 1.7.3 release commit
  (`b51bc0f`) to confirm the fix; its output is in `results/ipma/privacy_1.7.3/`. All other results
  concern LIMO 1.7.2 and were not rerun.
