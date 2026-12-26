# Documentation Index

This directory organizes dataset audits, historical ensemble diagnostics, and verification artifacts. Experiment reports for later adaptation phases live inside their respective phase directories.

## Directory Layout

- [`eda_and_data/`](eda_and_data/)
  - [`COMPETITION_ANALYSIS.md`](eda_and_data/COMPETITION_ANALYSIS.md) — Early task framing, metric contract, and five domain mismatches (`v1` EDA snapshot; 17,473 words).
  - [`Findings.md`](eda_and_data/Findings.md) — Deep EDA audit covering MP3 header overrun, code-switching density, vocabulary/n-gram overlap, and audio quality (`v1` snapshot).
  - [`Preprocess.md`](eda_and_data/Preprocess.md) — Original notebook-derived `processed/v1` preprocessing rationale and research basis.
  - [`IMPLEMENTATION.md`](eda_and_data/IMPLEMENTATION.md) — Hardened, scriptable `processed/v2` preprocessing contract used by all adaptation phases.
- [`legacy_ensemble/`](legacy_ensemble/) *(superseded pre-adaptation pipeline)*
  - [`DEVELOPMENT_LOG.md`](legacy_ensemble/DEVELOPMENT_LOG.md) — Dated timeline from initial setup through Phase 3.
  - [`DEV_ROUTING_DIAGNOSIS.md`](legacy_ensemble/DEV_ROUTING_DIAGNOSIS.md) — Metadata-blind replay of the legacy ensemble (0.205776 proxy vs. 0.4009 hidden WER).
  - [`ENSEMBLE_SUBMISSION.md`](legacy_ensemble/ENSEMBLE_SUBMISSION.md) — Early September 18 weighted-medoid ensemble documentation.
  - [`FACULTY_PIPELINE_SUMMARY.md`](legacy_ensemble/FACULTY_PIPELINE_SUMMARY.md) — Legacy Phase 0 faculty summary (0.2053 proxy; superseded by Phases 1–3 and Large-v3).
- [`case_study/`](case_study/) *(preserved aggregate evidence)*
  - [`evidence_manifest.json`](case_study/evidence_manifest.json) — SHA-256 hashes of source reports, log inventory match, and transcribed leaderboard values.
  - [`cached_experiment_inventory.csv`](case_study/cached_experiment_inventory.csv) — 88 cached prediction tables with coverage, official-compatible WER, and hashes.
  - [`cached_specialist_scores.json`](case_study/cached_specialist_scores.json) — 20-clip Jember holdout specialist screening scores (727 reference words).
  - [`submitted_cuda_log.txt`](case_study/submitted_cuda_log.txt) — Completed DrivenData CUDA execution log for the conservative Turbo system (1,840.1 s).
  - [`leaderboard_progression.png`](case_study/leaderboard_progression.png), [`score_progression.png`](case_study/score_progression.png), [`score_progression.svg`](case_study/score_progression.svg), [`oof_comparison.png`](case_study/oof_comparison.png) — Preserved progression plots.

## Phase Reports (Outside `docs/`)

- [`../phase1_whisper_anchor/PHASE1_REPORT.md`](../phase1_whisper_anchor/PHASE1_REPORT.md) — Whisper Large-v3-Turbo LoRA ablations and anchor selection.
- [`../phase2_meralion/PHASE2_REPORT.md`](../phase2_meralion/PHASE2_REPORT.md) — MERaLiON-3-3B-ASR decoder-only LoRA, complementarity oracle, and recovery.
- [`../phase3_protected_fusion/PHASE3_REPORT.md`](../phase3_protected_fusion/PHASE3_REPORT.md) — Two-model and three-model protected fusion candidates.
- [`../phase3_protected_fusion/FINAL_CONSERVATIVE_REPORT.md`](../phase3_protected_fusion/FINAL_CONSERVATIVE_REPORT.md) — Conservative Turbo system matching the submitted CUDA log.
- [`../phase4_stronger_anchor/RESUME.md`](../phase4_stronger_anchor/RESUME.md) — Interrupted Ratio-4 Turbo experiment record (checkpoint absent).
- [`../overnight_attack/OVERNIGHT_REPORT.md`](../overnight_attack/OVERNIGHT_REPORT.md) — Whisper Large-v3 two-fold and final all-data LoRA training.
- [`../FINAL_9H_REPORT.md`](../FINAL_9H_REPORT.md) — Large-v3 delta-soup, consensus, decoding, gate, N-best, and phrase-loop guard report.
- [`../LOST_IN_TRANSCRIPTION_CASE_STUDY.md`](../LOST_IN_TRANSCRIPTION_CASE_STUDY.md) — Full technical and historical case study.
- [`../MODEL_ARTIFACTS.md`](../MODEL_ARTIFACTS.md) — Workspace asset availability audit (2026-12-10).
- [`../FACULTY_HANDBOOK.md`](../FACULTY_HANDBOOK.md) — Review guide and active conference-manuscript scope.

## Version & Metric Reconciliation Note

- Early EDA documents under `eda_and_data/` reflect `processed/v1` (17,473 dev words; 1,470 retained or 1,472 pre-gate Jember chunks).
- All Phase 1–4 and Large-v3 reports use `processed/v2` and the official scorer snapshot (**17,485 dev words**; **1,471 retained / 1,309 train / 162 holdout Jember chunks**).
- Never mix 20-clip screening scores, 162-clip Jember OOD diagnostics, legacy zero-shot replays, conversation-disjoint OOF results, and historical DrivenData leaderboard scores into a single ranking.
