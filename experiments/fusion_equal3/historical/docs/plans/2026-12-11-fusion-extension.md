# Fixed Fusion Budget Extension

**Goal:** Complete the course's 100M checkpoint for the leading fixed alternative after all four alternatives have been evaluated at 10M.

The initial experiment is preserved in `2026-12-11-alternative-models.md` and `results/alternatives/frozen_configuration.json`. The measured 10M means were PCFG 7.008750%, OMEN3 5.327250%, OMEN4 6.545625%, LearnedAffix 6.545250%, and FusionEqual3 8.246375%.

This is an explicitly results-informed choice of which existing method receives more computation. It does not change training data, parameters, fusion weights, duplicate handling, generation order or the original score reports. No claim of universal generalization or beating PassLLM follows from this selection.

Generate only the 33,333,334 internal candidates needed per component, verify their first 1M and 10M bytes against the existing streams, then emit exactly 100M candidates using the unchanged PCFG→OMEN4→LearnedAffix cycle. Evaluate both training-source fusion streams against all four test sets using the unchanged evaluator. Verify full saved-byte hashes, LF row counts, and the previously measured prefix scores.

Other alternatives retain 10M results; their 100M cells must say unmeasured. The PCFG baseline already has a verified 100M result. Keep all model, candidate and result files on D:.

Implementation: `scripts/extend_fusion_experiment.py`; reporting: `scripts/report_alternative_models.py --budget 100000000 --audit-files --allow-partial-extension`.
