# Lost in Transcription

Research code and aggregate evidence for code-switched Indonesian–Javanese speech recognition. The repository documents a historical DrivenData competition system and a later offline research study. The two results are distinct: the later Large-v3 research system has local conversation-disjoint OOF evidence, but no measured leaderboard result.

## Research state

- The later study selected a full-epoch Whisper Large-v3 anchor, not an averaged fold checkpoint or model soup.
- On 372 clips from two conversations (17,485 pooled reference words), the saved aggregate reports 0.199943 standalone OOF WER and 0.193938 for selected unambiguous substitution consensus, a 105-error / approximately 3.0% relative reduction. These are local OOF results, not competition scores or evidence of broad generalization. See `FINAL_9H_REPORT.md` and the result JSON under `final_9h_attack/results/` when the local evidence cache is available.
- The earlier competition submission used a Turbo-based system. Its leaderboard scores and rank are historical competition outcomes; they are excluded from the active conference manuscript per faculty direction.
- Model weights, raw speech, transcript-bearing examples, clip-level predictions, and caches are not distributed in a fresh clone. Some locally held evidence requires data/license review before sharing.

## Code and evidence map

- `final_9h_attack/runtime/`: selected alignment, consensus, audio, model-loading and repetition-guard source.
- `final_9h_attack/configs/`: candidate and selected inference configurations.
- `phase1_whisper_anchor/`, `phase2_meralion/`, `phase3_protected_fusion/`: historical model adaptation and competition-fusion implementations.
- `phase4_stronger_anchor/`: paused Ratio-4 Turbo experiment notes; its referenced recovery checkpoint is not present.
- `overnight_attack/`: Large-v3 training/evaluation code and historical logs; the historical training-state directory is absent.
- `src/`, `scripts/`, `tests/`: shared preprocessing, scoring, utilities and tests.
- `docs/`, `LOST_IN_TRANSCRIPTION_CASE_STUDY.md`: technical and historical competition documentation. The case study is not the active conference manuscript.
- `research_private/` (local-only, ignored): recovery inventory and private manuscript versions, when present in the authors' workspace.

## Running the local anchor demo

A fresh clone has neither a dataset nor model weights and does not download them automatically. With authorized audio, the selected Large-v3 checkpoint and dependencies restored locally:

```bash
python demo.py --audio /path/to/authorized/audio.wav \
  --model final_9h_attack/models/selected_large
```

This is an anchor-only transcription example. It does not run the three-model consensus system and does not produce a competition score. See `final_9h_attack/requirements-inference.txt` and model notices for dependency and license details. Full historical training is not reproducible from a fresh clone because several checkpoints and restricted data assets are unavailable.

## Research controls

Do not commit raw audio, transcripts, clip-level prediction/reference files, local model weights, private manuscript drafts, credentials, or recovery archives. Aggregate results should be traceable to source code, config and a preserved evidence artifact. Current manuscript preparation is local/private and follows a separate version history.
