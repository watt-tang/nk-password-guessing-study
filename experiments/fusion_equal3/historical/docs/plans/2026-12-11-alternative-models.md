# Alternative Password Models Implementation Plan

> Execution: implement and verify sequentially in this chat; the user requested implementation and testing. No delegation or additional approval is needed.

**Goal:** Compare CPU-only alternatives with the frozen PCFG baseline under the existing course evaluation protocol.

**Architecture:** Training and generation are separate from evaluation. Generators read only their own 1M training records or the corresponding verified model/candidate stream. The evaluator alone opens the four test files. Freeze configuration before observing new scores, retain every emitted guess including repeats, and report unsuccessful alternatives too.

**Tech Stack:** D-drive Python 3.12 standard library, pinned existing lakiw/pcfg_cracker source, existing evaluate_guesses.py. All new artifacts stay in this workspace on D:.

## Predeclared methods

1. OMEN3: the existing pinned toolkit's OMEN implementation, ngram=3, all 95 printable ASCII characters, maximum training/generation length 32, upstream smoothing and enumeration order. Strings shorter than ngram cannot supply transitions; record this model limitation. Upstream scores IP+CP+length, not end probabilities.
2. OMEN4: identical configuration except ngram=4. Retrain length statistics to 32 instead of reusing the old auxiliary model capped at 21.
3. LearnedAffix: learn a lowercase root and a joint (prefix, capitalization, suffix) pattern from the longest ASCII-letter run of length >=3. Only lower/upper/title runs are modeled. Rank root-pattern combinations by the product of their training frequencies. Enumerate the Cartesian product exactly in descending product order, with deterministic ties and only valid length 1..32 output. This is our simple data-driven rule baseline, not a reproduction of Hidden Weak Password or WordPCFG.
4. FusionEqual3: fixed cyclic schedule PCFG, OMEN4, LearnedAffix, one emitted candidate per source per cycle. Preserve repetitions; no test-dependent weights, sorting or exclusion of training passwords. Reuse only the matching training-source streams.

## Tasks and checks

1. Implement scripts/alternative_models.py: train/load/generate, hashes, atomic model writes, immutable configuration and upstream-source verification. Add scripts/test_alternative_models.py with synthetic exhaustive enumeration checks, deterministic order, duplicate semantics, spaces/case preservation, max-length behavior, and lengths >21.
2. Implement scripts/run_alternative_models.py: sequential subprocess runner, bounded pipe readers, exact output-byte tee, progress/status records and existing evaluator integration. Refuse clobbering previous results. Persist models/guesses/results under results/alternatives/.
3. Run tests and training, then a 100k-guess mechanical smoke check that does not inspect test scores. Repeat a prefix to confirm reproducibility. Freeze script/config hashes before formal evaluation.
4. Evaluate all four new methods on both training sources, initially 10M guesses each. Main comparison is the eight-scenario mean at 10M; 1M is also measured. Report all results and do not tune after seeing test scores. Candidate generation is independent of targets.
5. Extend the same streams to 100M where practical, with exact 1M/10M prefix consistency checks. Do not infer or extrapolate missing 100M results.
6. Produce CSV/JSON/SVG comparison, reproduction instructions, research links and an honest recommendation. Validate eight scenarios, test/evaluator fingerprints, byte hashes, actual counts and zero invalid emitted guesses.

## Sources and limits

- https://github.com/RUB-SysSec/OMEN (original algorithm/project)
- https://github.com/lakiw/pcfg_cracker (the pinned Python implementation actually used)
- https://doi.org/10.1109/TIFS.2024.3376246 (GuessFuse, inspiration only; fixed cycling is not its complete algorithm)
- https://doi.org/10.1109/TDSC.2026.3658333 (local transformation motivation; no unverified claim of full reproduction)
- Neural SOPG/PassLLM are research leads, not included in this local CPU-only experiment. No downloaded pretrained password models or additional training corpora are used.

No new score has been read when this plan was written. The already published PCFG baseline remains unchanged.
