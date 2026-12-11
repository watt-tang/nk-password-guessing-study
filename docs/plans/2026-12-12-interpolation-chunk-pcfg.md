# Interpolation and Chunk PCFG Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Complete two additional PCFG experiments and compare them with the frozen original and Leet models at all three course budgets.

**Architecture:** (1) Interpolate structure probabilities and matching conditional terminal tables from original PCFG and Leet, using one fixed global 50:50 weight. This is parameter interpolation, not an average of full password probabilities or concatenation of dictionaries. (2) Learn a raw BPE vocabulary from each source's 1M training records, then count chunk-type/length templates and chunk terminals to form a PCFG. Reuse the probability queue and literal/case emitter without modifying frozen earlier code.

**Tech Stack:** Python3.12 standard library, pinned PCFG source, tokenizers0.22.1 Rust CPU library stored under the D-drive tools folder. Existing personal branch; user authorized implementation/testing, including mixtures. No GPU, external training corpus, pretrained tokenizer, subagents or remote upload.

---

### Task 1: Fixed dependency and model tests

Create `src/models/pcfg/round3_dependency.py`, `round3_model.py`, `test_round3.py`.

1. Download the official Windows wheel to D:, verify PyPI SHA256, extract safely into a version-specific D: directory, record provenance and installed-package hashes. No system installation or C: cache.
2. Write and run failing tests for interpolation normalization, endpoint identity, missing-table fallback, BPE whitespace/case preservation, raw chunk categories and exhaustive probability-ordered expansion.
3. Implement 50:50 interpolation over unioned structure vectors and conditional terminal vocabularies. A table absent from one model uses the available normalized table. Preserve endpoint tables exactly for mechanical checks.
4. Implement a raw BPE tokenizer with no normalizer, pre-tokenizer or special tokens; fixed vocab4096, min-frequency5, initial printable-ASCII alphabet, single-thread training, no dropout. Chunk tags distinguish lowercase/uppercase/digit/symbol single classes and two/three/four mixed classes, with lengths. No separate case masks in Chunk-PCFG.
5. Count duplicate training records; check lossless reconstruction for every training row. Store learned vocabularies/tokenizers privately, publish only structure/size/runtime aggregates.

This is a fixed-vocabulary engineering variant inspired by CCS2021 CKL_PCFG. It does not reproduce PwdSegment's average-length stopping rule, its Monte Carlo evaluation or any pretrained chunk vocabulary.

### Task 2: Smoke and pre-registration

Create `src/models/pcfg/round3_cli.py`, `round3_experiment.py`; private files under ignored `artifacts/round3/`, public reports under `reports/member_B/round3/`.

1. Train one BPE model per source, sequentially. Record model and tokenizer hashes, distributions, reconstruction checks and dependency version/hashes.
2. Smoke 100k per new method/source, repeat1000, require valid ASCII/LF and monotone derivation probabilities. At alpha1/alpha0, the interpolation emitter must recover original/Leet prefixes exactly.
3. Freeze new source hashes, all hyperparameters, model/tokenizer hashes, dependency fingerprint and previous configurations BEFORE new success scores. No parameter sweep or source/test-specific weight selection.
4. Prepare the shared evaluator view once, then read it without writes in workers, avoiding the previous initialization race.

### Task 3: Formal tests

1. Run each of the two new methods for both training sources to100M. Record1M/10M/100M checkpoints, valid emitted counts, byte hashes and resources via binary pipes to the unchanged evaluator.
2. Save each method/source separately. Refuse incomplete overwrites. Reuse old results only with matching evaluator/data/configuration fingerprints.
3. Use two source workers if memory permits, keeping methods sequential inside each worker. Log concurrent workloads; do not infer isolated speed ratios.

### Task 4: Comparison and delivery

Create `src/models/pcfg/round3_report.py`, `ROUND3_README.md`.

1. Compare four methods,96 scenario/budget rows, using the original course ranking.
2. Use five common explanatory dimensions: length, composition, character structure, adjacent repetition and repeated substrings. Reuse only SHA-verified baseline/Leet feature rows with matching definitions/denominators and official totals. Re-read all four new100M streams for independent grouped-hit reconstruction.
3. Produce feature CSV/config/runtime/curves/analysis with per-scenario gains and losses, same/cross-site means, and candid negative results. Publish BPE structure statistics separately; do not equate its canonical templates with old grammar templates.
4. Verify source/config/CSV fingerprints and all group totals; check staged paths exclude raw data, learned tokens, complete candidates, caches and binaries. Save a local personal-branch commit without remote publication.
