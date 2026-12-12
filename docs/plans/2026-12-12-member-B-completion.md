# Member B Completion Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Close the member B audit gaps, verify the deliverables, and push the reviewed code and aggregate reports to the existing 丁子昂 branch as explicitly requested.

**Architecture:** Keep every earlier frozen experiment unchanged. Add a source-only structure-prior smoothing experiment, a common canonical-PCFG explanatory profile for baseline/interpolation/new smoothing, and a delivery utility that prepares raw paths, verifies data without overwriting the manifest, and rebuilds all B models from source in an ignored clean D-drive workspace. Publish only code, documentation and aggregate results.

**Tech Stack:** Python3.12 standard library, existing pinned PCFG code, existing pinned local tokenizers0.22.1; all inputs, caches, probes and ZIP outputs on D:. No GPU, new external corpus, validation split, test-set parameter search, or subagents. The user has authorized implementation, local commits and pushing the existing personal branch. Continue sequentially in this checkout; do not create a C-drive worktree.

---

## Task 1: Fixed structure-level smoothing

Create `src/models/pcfg/completion_model.py`, `completion_experiment.py`, and `test_completion.py`.

Use the current fixed50:50 interpolation as parent. For each source separately, let P(s) be its structure-vector prior, k the number of grammar expansion items, and m(k,i,t) its P-weighted marginal tag distribution at position i within k. On the observed valid structure support, define Q(s|k) proportional to the product of these marginals, normalized separately within k; preserve P(k). Set the new prior to 0.90P(s)+0.10Q(s). Leave all terminal tables unchanged. The global0.10 weight and both-source policy are fixed before new scores; no sweep. This smooths low-frequency observed joint structures, does not invent unseen structures, and is not character-Markov fusion.

Test normalization, preserved k-mass, exact zero-weight endpoint, unchanged terminals/support, a rare joint-structure example and exhaustive tiny ordered generation. Smoke100k per source, repeat1000 and verify an alpha0 prefix against saved interpolation bytes. Freeze code/model/parent/data hashes before formal scoring. Generate and evaluate100M per source using the unchanged evaluator, then retain all three checkpoints and negative results.

## Task 2: B-specific explanatory profiles

Create `src/models/pcfg/completion_profiles.py`. Compare original PCFG, fixed interpolation and the new structure model using the SAME source-specific Leet canonical parser and training-derived counts. Include the five common dimensions plus grammar structure, structure training frequency, minimum alphabetic-fragment frequency and minimum D/Y numeric-fragment frequency. Keep numeric and alphabetic definitions explicit; unsupported and unseen canonical paths are explanatory, not absolute reachability bounds.

Read each saved100M stream independently, hash every byte, and reconstruct every official site/checkpoint hit total for every dimension. Save source-specific parts atomically, combine without shared-writer races, and emit aggregate CSV/definitions/proofs and readable plots. Profiles never affect generators.

## Task 3: Reproduction and baseline resource probes

Create `src/models/pcfg/completion_delivery.py`.

1. `prepare-raw`: verify the four original pickle hashes, copy only missing files from the known outer MAYA tree (or explicit raw root) into the repository's documented `data/raw/{source}.pickle`; refuse incompatible existing inputs.
2. `verify-data`: call preparation validation/replay functions read-only, comparing six outputs, raw statistics and hashes without rewriting the frozen shared manifest.
3. `clean-smoke`: make a new ignored D-drive working copy containing only B source, pinned upstream source files, pinned CPU dependency and verified course inputs. Copy NO trained Rules, counts, tokenizer or candidates. Train baseline, position, Leet and BPE per source from scratch, then regenerate100k prefixes for every B method including the new structure prior. Require exact equality with saved formal candidate prefixes. Run these probes sequentially after formal generation/profiling so task-owned workloads do not overlap. Record actual baseline trainer process peak memory in-process, wall time, hashes and environment; retain historical measurements rather than overwrite them.
4. `package`: produce a local member-B handoff ZIP of source, notices, instructions and aggregate results, excluding raw data, learned vocabularies, candidates, caches and binary dependencies. Include fixed upstream source/license for offline source availability. This is B's handoff, not the whole group's final submission.

## Task 4: Documentation, verification and authorized push

Create `src/models/pcfg/DELIVERY_README.md` and `reports/member_B/completion/analysis.md` plus a method overview and B presentation outline. Link the delivery entry point from the existing READMEs. Explain the teacher-reference score difference, supported-record limitations, canonical score API, no official validation set, experimental negative results and measured resource limits. Update the audit with concrete closure evidence rather than erase its historical findings.

Run the meaningful test suite after implementation; validate all24 new scores, every profile denominator/hit total, config/source hashes, clean prefix equivalence, SVG syntax and ZIP contents. Stage only explicit source/docs/aggregate paths; verify frozen tracked blobs survive Git normalization and no sensitive/private files are tracked. Commit locally, fetch the named remote branch, resolve safe routine integration if needed, then push only 丁子昂 without force. Verify the remote branch head equals the final local commit. Do not send email, merge main or publish whole-group deliverables.
