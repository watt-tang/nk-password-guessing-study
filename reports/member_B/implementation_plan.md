# B: Position-conditioned PCFG implementation plan

Goal: implement and evaluate an independent PCFG improvement in the `丁子昂` branch. No remote upload is part of this implementation step.

Architecture: retain the pinned Weir parser, base-structure distribution, alphabet/case/keyboard/context tables and probability-ordered enumeration. Change only D (digit) and Y (year) terminal distributions according to physical prefix/middle/suffix position. A whole-password numeric section stays global. Ignore capitalization nodes when determining physical position. Keep duplicates and count every emitted line.

Predeclared methods:

- Baseline: existing `PCFG_Weir_pure_c1`.
- `PCFG_Position`: empirical terminal counts conditioned on type, length and position; an empty context falls back to global.
- `PCFG_Position_Backoff`: `(context_count + 1000 * global_probability) / (context_total + 1000)`. The prior strength is fixed before observing new scores. No parameter sweep or test-feedback generation.

Use the exact upstream multiword detector (threshold=5, min_len=4, max_len=21, matching the existing baseline), keyboard/email/website/year/context/alpha/digit/other parsing order. Recompute training structure and terminal counts and check them against the imported baseline. This establishes that the training-side segmentations agree before adding context.

Store source under `src/models/pcfg/`, aggregate deliverables under `reports/member_B/`, and all trained vocabulary, candidate files, private feature caches and temporary files under ignored `src/models/pcfg/artifacts/` or ignored vendor Rules. Vendor only the pinned upstream source, no pretrained rules, preserving licensing. Existing local models may be imported only after their hashes and training-file hashes are verified; support clean training too.

Tasks:

1. Vendor source and pin provenance; import verified local baseline artifacts. Copy the unchanged evaluator privately into B's module and adapt only data paths/manifest schema in a separate wrapper. Do not change the team's shared preparation/evaluation rules.
2. Implement exact parser adapter, position counts, normalized probability tables, model scoring and candidate generation using upstream queue/grammar algorithms. Include synthetic tests for normalization, sparse fallback, physical position vs case nodes, spaces/case, exhaustive ordered enumeration and unchanged baseline prefix.
3. Train two position models from the two distinct 1M training sources. Record runtime, size and peak memory. Verify exact baseline structure/terminal statistics. Mechanically smoke-test and repeat generation prefixes without target scores.
4. Freeze configurations and source/model hashes before formal evaluation. Evaluate both variants on both sources to 100M, recording 1M/10M/100M checkpoints and saved-byte hashes. Reuse verified baseline scores only after evaluator/data/model fingerprints and a generated prefix check agree.
5. Produce 24-point metrics for every method, deterministic feature profiles (length/composition/structure/repetition/training-fragment-frequency), structure statistics, runtime/configuration, comparison curves and analysis. Features use per-category target cardinalities. Test profiles are explanatory only, not fed into model changes.
6. Check Git's staged/tracked content contains no raw passwords, model vocabularies or complete guesses. Keep all files on D:. Finish with an honest comparison, including negative results.

Scope: the engineering model is inspired by position modelling and smoothing literature; it is not a complete reproduction of SE#PCFG or Pos-PCFG. It changes ranking/context support, not the global unseen-string vocabulary.
