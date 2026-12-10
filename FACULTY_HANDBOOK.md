# Faculty Review Guide

## Project scope

This repository contains research and engineering code for Indonesian–Javanese code-switched speech recognition. It preserves a historical competition system and a later offline research comparison. The active conference direction is the scientific method and analysis; competition leaderboard scores are excluded from the conference manuscript by faculty direction.

## Verified research result

Saved local OOF aggregates report Whisper Large-v3 standalone WER 0.199943 and selected unambiguous word-consensus WER 0.193938 over 17,485 pooled reference words from 372 clips in two conversations. The result is 105 fewer edit errors (about 3.0% relative WER reduction). It is a local OOF comparison, not a leaderboard measurement and not evidence of generalization across a broad population. The selected anchor is a full-epoch Large-v3 checkpoint, not a soup of fold checkpoints. See `final_9h_attack/results/anchor_selection.json`, `fusion_comparison_1.0_adapted.json`, and `FINAL_9H_REPORT.md` where those local artifacts are available.

The historical Turbo competition system and its outcomes are documented separately in `LOST_IN_TRANSCRIPTION_CASE_STUDY.md`. Do not mix competition scores with Large-v3 OOF scores.

## What is available in a fresh clone

Source code, some aggregate documentation, configs and tests are tracked. Raw competition/Jember audio, transcripts, per-clip predictions, model weights, caches and recovery states are local-only or unavailable. A fresh clone cannot run inference without authorized audio and locally restored model weights. The example in `README.md` runs only the Large-v3 anchor; it does not run the complete three-model research system.

## Current research limitations

- Evaluation contains 372 clips from only two conversations. Clips are not independent conversation-level samples.
- Model and method choices were made using this small OOF pool; account for selection effects. Existing significance outputs need a clustered-unit and selection-aware review before use.
- A matched comparison to ROVER/existing consensus methods and a full novelty review remain open.
- The full selected consensus inference cannot be reconstructed from a fresh clone because Turbo/MERaLiON supporter weights are unavailable.

## Reproducibility

Run source-level tests only after installing the dependencies named by the relevant component. Do not infer that checks passed from historical log files. Full training requires licensed data, model assets and compute not included in the public repository. See `MODEL_ARTIFACTS.md` for actual asset availability and `phase*/` reports for historical methods.

The current faculty-reviewed manuscript and its working versions are maintained outside public GitHub pending permissions and double-blind preparation.
