# Lost in Transcription: Indonesian–Javanese Code-Switched Speech Recognition

Research code, preprocessing pipelines, model-adaptation scripts, conservative consensus algorithms, and aggregate evaluation records for spontaneous **Indonesian–Javanese code-switched automatic speech recognition (ASR)**.

**30-second summary.** Zero-shot multilingual and regional ASR models struggle with colloquial Indonesian–Javanese code-switching, orthographic mismatch against supplementary speech data, and decoder repetition loops. Using a hardened, duration-matched preprocessing pipeline and strict conversation-disjoint evaluation (372 labelled clips across 2 conversations; 17,485 reference words), domain-adapting **Whisper Large-v3** with LoRA (`r=16, alpha=32`) achieved **0.199943 OOF WER** standalone. Applying deterministic, unambiguous two-supporter word consensus (**Whisper Large-v3-Turbo** + decoder-adapted **MERaLiON-3-3B-ASR**) reduced errors to **0.193938 OOF WER** (-105 word errors, **3.00% relative reduction**, no ordinary insertions/deletions). In a separate, earlier **DrivenData competition** track, a Turbo-based conservative three-model system completed offline CUDA inference in **1,840.1 s (~30.7 min)** and progressed the reported final leaderboard score from **0.4234 to 0.2743 WER** (**35.21% relative reduction**).

> **Evidence boundary & manuscript status.** This repository tracks ongoing collaborative research associated with **SPELLL**. The manuscript is **in preparation** (not submitted, accepted, or published) and is maintained privately outside public version control. Competition leaderboard scores belong exclusively to the historical **Turbo-based** system and are excluded from the ongoing conference manuscript. The later **Large-v3** system has local conversation-disjoint out-of-fold (OOF) evidence only and no measured leaderboard score. Raw audio, transcripts, clip-level predictions, model weights, and submission archives are excluded from public Git; see [MODEL_ARTIFACTS.md](MODEL_ARTIFACTS.md).

---

## Snapshot of Verified Results

Results below are drawn from distinct evaluation protocols and **must not be conflated**. See [Verified Experimental Results](#verified-experimental-results) for full tables and ablations.

| Protocol | System | Evaluation Scope | WER | Notes |
|---|---|---|---:|---|
| Legacy zero-shot replay | Adaptive ROVER (Qwen + MERaLiON + Turbo-JV + Buzz-JV) | 372 clips (local proxy) | 0.205776 | Metadata-blind replay; mixed normalized/raw Qwen cache |
| Historical competition (LB) | Early system -> Conservative Turbo + MERaLiON | DrivenData test set | 0.4234 -> **0.2743** | Second displayed column (col 1: 0.4273 -> 0.2712); CUDA 1,840.1 s |
| Conversation-disjoint OOF | Whisper Large-v3-Turbo (`id`, r3, half) | 372 clips / 2 convs (17,485 words) | 0.219674 | Phase 1 anchor |
| Conversation-disjoint OOF | Conservative Turbo-full + Turbo-half + MERaLiON | 372 clips / 2 convs (17,485 words) | 0.204804 | Matches submitted competition architecture (Variant B) |
| Conversation-disjoint OOF | Whisper Large-v3 (`id`, r4, full) standalone | 372 clips / 2 convs (17,485 words) | 0.199943 | Fold A: 0.205542, Fold B: 0.178009 |
| Conversation-disjoint OOF | **Large-v3 + Turbo-full + MERaLiON consensus** | 372 clips / 2 convs (17,485 words) | **0.193938** | Selected offline research config; -105 errors vs. Large-v3 alone |
| Session-disjoint OOD | Final all-data Large-v3 + consensus + phrase guard | 162 Jember holdout clips | 0.242039 | Without phrase guard: 0.261175 (168 loop words on 1 clip) |

---

## Research Motivation & Language Context

Automatic speech recognition for **low-resource, intra-sentential code-switched speech** faces compounding acoustic, lexical, and evaluation challenges that standard multilingual benchmarks under-represent:

1. **Intra-sentential switching.** Speakers switch between Indonesian (matrix language in the target conversations) and Javanese within a single utterance. Conditioning an encoder-decoder model with a single language token (`id` or `jv`) biases lexical priors without partitioning the waveform into monolingual spans.
2. **Colloquial register vs. supplementary corpora.** The supplementary **Jember Javanese Spontaneous Speech Corpus** is Javanese-heavy village conversation transcribed with scholarly diacritics (`ê`, `è`, `ě`, `ḍ`). Target conversations are Indonesian-led young-adult voice notes with everyday spelling, colloquial morphology (`-in`, `-nya`), acronyms, disfluencies, and fillers.
3. **Metric sensitivity (exact-token WER).** The official scorer normalizer preserves mid-sentence casing, acronyms, hyphens, apostrophes, and word-attached ellipses (`e...`, `namané...`). Whole-token mismatch means `těrus` vs. `terus` incurs a full substitution error, and decoder repetition loops directly inflate insertion counts.
4. **Limitations of existing multilingual ASR models.** Pretrained generalists and language-specific checkpoints screened poorly on conversational Javanese (0.535–1.359 WER on a 20-clip Jember screen; 0.231–0.426 zero-shot on target-domain clips). Worse, naive equal-weight voting across unadapted models produced correlated errors and degraded smaller folds.

### End-to-End Research Pipeline

```mermaid
flowchart TD
    subgraph Data["1. Data Auditing and Hardened Preprocessing (v2)"]
        J["Jember Corpus<br/>208 MP3 sessions, 6,679 rows"] --> D["Decode true audio duration<br/>(fixes 44.1 kHz MP3 header overrun)"]
        D --> I["Integrity filter (-41 invalid rows)<br/>6,638 valid rows; clamp 7 overruns"]
        I --> T["Conservative text normalization<br/>(strip combining marks; keep casing/hyphens/ellipses)"]
        T --> M["Lossless adjacent merge<br/>(≤29 s, gap ≤1 s) → 1,472 chunks"]
        M --> A["150 ms context + edge-only VAD trim<br/>+ scalar RMS (-23 dBFS, -1 dBFS peak)"]
        A --> Q["Hard quality gate (-1 chunk)<br/>1,471 chunks (~9.97 h, 16 kHz mono FLAC)"]
        Q --> JS["Session-disjoint split (seed=1337)<br/>1,309 train / 162 OOD holdout"]
    end

    subgraph Splits["2. Conversation-Disjoint Evaluation"]
        C["Labelled Target Set<br/>372 clips (~2.54 h, 17,485 words)"] --> FA["Fold A: train (Jember + Convo 2)<br/>validate Convo 5 (294 clips, 13,929 words)"]
        C --> FB["Fold B: train (Jember + Convo 5)<br/>validate Convo 2 (78 clips, 3,556 words)"]
        JS --> FA
        JS --> FB
    end

    subgraph Adapt["3. Domain Adaptation (LoRA)"]
        FA & FB --> W1["Whisper Large-v3-Turbo<br/>Enc+Dec LoRA (r=32, alpha=64)"]
        FA & FB --> MR["MERaLiON-3-3B-ASR<br/>Decoder-only Gemma2 LoRA (r=16, alpha=32)"]
        FA & FB --> W2["Whisper Large-v3<br/>Enc+Dec LoRA (r=16, alpha=32, BF16 base + FP32 delta)"]
    end

    subgraph Fuse["4. Safeguards & Conservative Consensus"]
        W2 --> G["Single-word (≥5) and dominant<br/>phrase-loop guard (2-6 words, ≥5 cycles)"]
        W1 --> AL["Unique optimal edit alignment<br/>(normalized keys; surface text preserved)"]
        MR --> AL
        G --> AL
        AL --> CS["Two-supporter exact substitution rule<br/>(0 ordinary I/D; reject ambiguous alignments)"]
    end

    subgraph Eval["5. Verification & Runtime"]
        CS --> OOF["Pooled OOF WER: 0.193938<br/>(Fold A: 0.199368 | Fold B: 0.172666)"]
        CS --> OOD["Jember Holdout OOD: 0.242039<br/>(162 session-disjoint clips)"]
        W1 & MR --> COMP["Earlier Turbo Conservative System<br/>DrivenData LB: 0.2743 (CUDA 1,840.1 s)"]
    end
```

---

## Dataset, Preprocessing & Quality Auditing

All authoritative counts below come from the hardened **`processed/v2`** manifest (see [docs/eda_and_data/IMPLEMENTATION.md](docs/eda_and_data/IMPLEMENTATION.md) and [LOST_IN_TRANSCRIPTION_CASE_STUDY.md](LOST_IN_TRANSCRIPTION_CASE_STUDY.md)). Earlier EDA documents reflect the initial `v1` snapshot; discrepancies are reconciled explicitly below.

### Corpora and Splits

| Dataset / Split | Size | Duration | Notes |
|---|---:|---:|---|
| Jember raw sessions | 208 MP3s | 10.01 h decoded | Mixed sample rates: 119 at 48 kHz, 89 at 44.1 kHz; no speaker IDs |
| Jember raw / valid annotations | 6,679 / 6,638 rows | 9.98 h annotated | 41 invalid rows removed (3 negative, 38 zero duration); whole-second timestamps |
| Jember `v2` merged chunks | 1,471 retained | ~9.97 h | 1,472 plain-merged -> 1 removed by hard quality gate |
| Jember train-only / holdout | 1,309 / 162 chunks | — | Deterministic session-disjoint split (`seed=1337`) |
| Target labelled clips (`indonesian_dev`) | 372 clips | ~2.54 h (`v2`) | 17,485 official-scored words; 352 `javind`, 20 `ind`, **0 `jav`-only** |
| Fold A validation (`convo_id=5`) | 294 clips | — | 13,929 words (speakers 1, 6); all `javind` |
| Fold B validation (`convo_id=2`) | 78 clips | — | 3,556 words (speakers 5, 7); 58 `javind`, 20 `ind` |

### Key Preprocessing Findings & Design Decisions

- **MP3 header overrun bug caught on 89/89 44.1 kHz files:** `soundfile.info` over-reported duration by ~0.5% (up to 3.92 s on session 1; session 30 had 16.2 s of transcript past decoded audio end). Decoding true waveforms with `librosa`/`ffprobe` and clamping 7 overrunning segments prevented audio-transcript misalignment.
- **Duration matching via lossless merging:** Adjacent gapless Jember segments (median **5.00 s**) were merged up to **29 s** (gap <=1 s), raising the share of clips in the 15–32 s band from **1.63% to 92.53%**, matching the target distribution (**92.47%**, median **26.01 s**). A turn-aware 6 dB RMS-step variant (1,552 candidate chunks) was emitted for ablation only.
- **Orthographic normalization vs. scorer contract:** Combining marks (`ê`, `è`, `ě`, `ḍ`) were stripped from Jember *training targets* while Unicode punctuation was mapped deterministically (`… -> ...`, curly quotes to ASCII, em dash to space). Casing, acronyms, hyphens, apostrophes, and word-attached ellipses were preserved. This raised Jember-to-target token coverage from **78.63% to ~81.5–81.6%** (leaving 3,227/17,485 target tokens OOV in the `v2` vocabulary table; net +453 tokens recovered vs. 53 tokens containing `é` lost in `v1` measurement). Target references were kept verbatim for scoring.
- **Conservative audio conditioning:** Jember chunks received <=150 ms neighbor context, edge-only energy trimming (25 ms frame / 10 ms hop, noise floor + 12 dB, 200 ms margin, 1 s cap; interior pauses untouched), and scalar RMS normalization (-23 dBFS target, -1 dBFS peak ceiling). No neural denoising or compression was applied. At **inference time**, Whisper and MERaLiON consume **raw 16 kHz mono float32 waveforms** (only earlier Qwen experiments benefited from RMS normalization).
- **Long-form handling (>30 s):** 29 target clips exceed 30 s (max **37.6535 s**). Training splits long clips near the quietest 100 ms point within 4 s of the midpoint (approximate proportional word split — a known limitation). Inference uses **native Whisper long-form** and **MERaLiON native multi-chunk processing** to prevent tail truncation.

### Documentation Version Reconciliation (`v1` vs. `v2`)

| Quantity | Early EDA (`COMPETITION_ANALYSIS.md` / `Findings.md` / `Preprocess.md`) | Hardened `v2` & Later Phases (`PHASE1+`, `FINAL_9H_REPORT.md`) |
|---|---:|---:|
| Target reference words | 17,473 | **17,485** (official scorer snapshot) |
| Jember retained / train chunks | 1,470 / 1,308 (`v1`) or 1,472 pre-gate | **1,471 / 1,309** (`v2`, 162 holdout) |
| Jember duration | 10.03 h (header) / 10.01 h (decoded) | **~9.97 h** (retained `v2` chunks) |
| Target dev duration / median / max | 2.56 h / 26.2 s / 37.8 s | **~2.54 h / 26.01 s / 37.6535 s** |

---

## Models, LoRA Fine-Tuning & Experimental Methodology

All adaptation recipes ran locally on a 16 GB Apple Silicon (MPS) machine using `micro_batch_size=1`, `gradient_accumulation=16` (`effective_batch_size=16`), gradient checkpointing, `seed=1337`, AdamW (`weight_decay=0.01`, `warmup=8%`, `grad_clip=1.0`), and SpecAugment + mild gain (-3 to +3 dB) + speed perturbation (0.9/1.0/1.1; 1.0/1.1 above 27 s) for Whisper.

| Model | Role | Pretrained Base | Adaptation Target & LoRA | Precision / LR / Ratio | Trainable Params |
|---|---|---|---|---|---|
| **Whisper Large-v3-Turbo** | Phase 1 anchor & later supporter | `openai/whisper-large-v3-turbo` (32 enc / 4 dec layers) | Enc+Dec `q/k/v/out_proj`, `fc1/fc2`; `r=32, alpha=64, dropout=0.05` | MPS FP32; LR `3e-4`; ratio 3 (`id`) | 27.85M / 836.73M (3.33%) |
| **MERaLiON-3-3B-ASR** | Complementary speech-LM supporter | `MERaLiON/MERaLiON-3-3B-ASR` (frozen encoder + projector) | Decoder-only Gemma2 `q/k/v/o/gate/up/down`; `r=16, alpha=32, dropout=0.05` | MPS BF16 (+CPU FP32 retry); LR `1e-4`; ratio 3; half epoch | Decoder LoRA only (chunked causal LM-head loss) |
| **Whisper Large-v3** | Selected research anchor | `openai/whisper-large-v3` (32 enc / 32 dec layers, rev `06f233fe...`) | Enc+Dec broad projections (512 modules); `r=16, alpha=32, dropout=0.05` | Frozen BF16 base + FP32 LoRA residuals; LR `3e-4`; ratio 4 (`id`) | Adapter delta ~115 MB |

Key engineering details:
- **Exact residual preservation:** For Large-v3, frozen BF16 base weights are preserved separately from FP32 LoRA residuals (`domain_delta.safetensors`) to avoid BF16 merge rounding loss; CPU FP32 merge check showed max logit diff `2.77e-5` with identical token IDs.
- **MERaLiON training recovery:** Fold A encountered nonfinite loss at batch 945; the finite half-epoch checkpoint (batch 784, 49 optimizer steps) was retained, and Fold B (1,104 batches) and final (1,216 batches) matched the half-epoch budget with automatic CPU FP32 decoder retry for nonfinite microbatches. Existing tokenizer conventions were verified on all 1,681 training texts and left unchanged despite the upstream Mistral regex warning.
- **Strict metadata-blind inference:** Language labels, conversation IDs, and clip IDs never enter decoding, fusion, or safeguards. Models execute sequentially to bound peak memory, with offline flags set prior to model imports.

---

## Conversation-Disjoint Evaluation & Leakage Prevention

Random clip-level splitting leaks speaker voice, room acoustics, and topic vocabulary across train and validation. Every adaptation experiment instead uses strict **leave-one-conversation-out** cross-validation:

- **Fold A:** Train on `Jember train-only (1,309)` + `Conversation 2 (78)` -> Validate on `Conversation 5 (294 clips, 13,929 words)`.
- **Fold B:** Train on `Jember train-only (1,309)` + `Conversation 5 (294)` -> Validate on `Conversation 2 (78 clips, 3,556 words)`.
- **Pooled aggregate WER:** Micro-averaged as `(total S + D + I) / 17,485`, **not** the unweighted mean of fold WERs. Selection rules also tracked the **worst conversation fold** because Conversation 5 carries 79.7% of the denominator.
- **OOD diagnostic:** The 162 session-disjoint Jember holdout chunks were never used in training or checkpoint selection tuning. Fold-model Jember scores report the mean across both fold models on the same 162 clips (not 324 independent examples).
- **Final all-data checkpoints:** Trained on all 372 competition clips + 1,309 Jember train chunks and **never** reported as competition OOF scores; their only permitted labelled check is the Jember holdout.
- **Cross-fold gate testing:** Learned edit gates were fit strictly on A -> evaluated on B and B -> evaluated on A.

---

## Agreement-Based Consensus & Repetition Safeguards

Because Whisper and MERaLiON use incompatible tokenizers, fusion operates on word sequences aligned via minimum edit distance under the official scorer key (`NFC`, casefold, outer punctuation stripped) while preserving the anchor's surface casing and wording outside approved replacements.

Two distinct consensus implementations are documented in the codebase:

1. **Historical submitted Turbo rule** (`phase3_protected_fusion/runtime/fusion.py`, `configs/final_conservative_submission.json`):
   - Anchor: full-epoch Turbo (`r3`); supporters: half-epoch Turbo (`r3`) + adapted MERaLiON.
   - Permits strict word-count-preserving substitutions of **<=3 words** only when both supporters agree identically over the same aligned span, with >=1 unchanged word on both sides. No insertions/deletions.
   - Single-word catastrophic collapse (`>=5` identical normalized words -> keep 2) and MERaLiON loop veto (`>=20%` repeated words).
2. **Selected Large-v3 research rule** (`final_9h_attack/runtime/consensus.py`, `configs/selected_final.json`):
   - Computes **forward and reverse Levenshtein DP tables** to accept only **unique optimal alignments** (discarding positions with ties or deletion-path ambiguities).
   - Substitutes a single anchor word only when **both** Turbo-full and MERaLiON agree on the exact same replacement word (`candidate != anchor`). No single supporter overrides Large-v3; zero ordinary insertions/deletions.
   - **Fixed phrase-loop safeguard** (`final_9h_attack/runtime/repetition_guard.py`): preserves the single-word collapse rule and additionally trims a **2–6 word phrase** only if it repeats **>=5 consecutive cycles**, spans **>=20 words**, and occupies **>=35% of the transcript** (retaining 2 cycles). One fixed rule was tested without threshold fitting or lexical exceptions.

---

## Verified Experimental Results

### 1. Early Zero-Shot Screening (Non-comparable to OOF)

**20-clip Jember holdout screen** (727 reference words; historical decoder settings, see [docs/case_study/cached_specialist_scores.json](docs/case_study/cached_specialist_scores.json)):

| Candidate | WER | Candidate | WER |
|---|---:|---|---:|
| BuzzASR Javanese | 0.5351 | `cahya/wav2vec2-large-xlsr-javanese` | 0.7579 |
| Qwen3-ASR-1.7B | 0.6575 | `bagasshw/whisper-large-v2-javanese-openslr-v2` | 0.8198 |
| Whisper Turbo (`jv`) | 0.6699 | Multilingual XLS-R (greedy) | 0.8377 |
| Whisper Large-v3 (`jv`) | 0.6850 | `bagasshw/whisper-tiny-javanese-openslr-v4` | 0.9546 |
| Whisper Large-v3 (`auto`) | 0.6960 | `bagasshw/whisper-large-v2-jv-full` | 0.9821 |
| Whisper Large-v3 (`id`) | 0.7153 | `Rizka/whisper-small-jv` | 1.3590 |
| `johaness14/wav2vec2-conformer-rope-jv-openslr` | 0.7497 | | |

**Legacy metadata-blind target replay** (372 target clips; zero-shot models, mixed 282-norm / 90-raw Qwen cache, see [docs/legacy_ensemble/DEV_ROUTING_DIAGNOSIS.md](docs/legacy_ensemble/DEV_ROUTING_DIAGNOSIS.md)):
- Standalone: MERaLiON `0.231170`, Qwen `0.251244`, Whisper Turbo-JV `0.252731`, Buzz-JV `0.426137`.
- Ensembles: Weighted medoid `0.222248`, ROVER w/o Buzz `0.210237`, Adaptive ROVER `0.205776` (metadata-aware replay: `0.206177`, ruling out metadata routing as the main cause of the 0.4009 legacy leaderboard score). Reference-assisted clip oracle: `0.196397`.

### 2. Phase 1 — Whisper Large-v3-Turbo LoRA Ablations (OOF)

Source: [phase1_whisper_anchor/PHASE1_REPORT.md](phase1_whisper_anchor/PHASE1_REPORT.md). Selection rule minimized worst conversation fold, then aggregate WER, then Jember mean.

| Language | Sampling Ratio | Checkpoint | Fold A | Fold B | Worst Fold | Aggregate | Jember Mean |
|---|---:|---|---:|---:|---:|---:|---:|
| **Indonesian** | **3** | **half (selected)** | **0.2236** | **0.2042** | **0.2236** | **0.2197** | **0.2750** |
| Indonesian | 3 | full | 0.2259 | 0.1890 | 0.2259 | 0.2184 | 0.2456 |
| Javanese | 3 | half | 0.2305 | 0.2053 | 0.2305 | 0.2253 | 0.2778 |
| Javanese | 3 | full | 0.2709 | 0.1842 | 0.2709 | 0.2533 | 0.2442 |
| Auto | 3 | half | 0.2325 | 0.1943 | 0.2325 | 0.2247 | 0.2922 |
| Auto | 3 | full | 0.2328 | 0.1873 | 0.2328 | 0.2235 | 0.2450 |
| Indonesian | 2 | half | 0.2423 | 0.1943 | 0.2423 | 0.2325 | 0.2980 |
| Indonesian | 2 | full | 0.2285 | 0.1862 | 0.2285 | 0.2199 | 0.2621 |
| Indonesian | 4 | half | 0.2453 | 0.1895 | 0.2453 | 0.2340 | 0.2975 |
| Indonesian | 4 | full | 0.2249 | 0.1808 | 0.2249 | 0.2159 | 0.2600 |

### 3. Phase 2 & Phase 3 — MERaLiON Complementarity & Turbo Conservative System (OOF)

Sources: [phase2_meralion/PHASE2_REPORT.md](phase2_meralion/PHASE2_REPORT.md), [phase3_protected_fusion/PHASE3_REPORT.md](phase3_protected_fusion/PHASE3_REPORT.md), [phase3_protected_fusion/FINAL_CONSERVATIVE_REPORT.md](phase3_protected_fusion/FINAL_CONSERVATIVE_REPORT.md).

| System | Fold A | Fold B | Aggregate | Jember OOD | Ordinary S / I / D |
|---|---:|---:|---:|---:|---|
| Phase 1 Turbo (`r3`, half) | 0.223634 | 0.204162 | 0.219674 | 0.275004 | — |
| MERaLiON zero-shot | 0.287458 | 0.229190 | 0.275608 | — | — |
| MERaLiON decoder-LoRA (half) | 0.226578 | 0.220754 | 0.225393 | 0.391837 | — |
| Simple equal-weight ROVER (Turbo + MER) | 0.218465 | 0.215129 | 0.217787 | — | — (regresses Fold B) |
| Phase 3 Candidate A (2-model confidence) | 0.215665 | 0.203881 | 0.213269 | — | — |
| Phase 3 Candidate B (half-anchor + MER + full) | 0.212434 | 0.197132 | 0.209322 | — | — |
| Turbo (`r3`, full) raw / repetition-safe | 0.225860 / 0.213296 | 0.188976 / 0.188976 | 0.218359 / 0.208350 | 0.245552 | 196 loop words removed |
| Conservative A (exact support, w/ indels) | 0.208342 | 0.185321 | 0.203660 | 0.244655 | 157 / 21 / 17 |
| **Conservative B (submitted Turbo system)** | **0.209778** | **0.185321** | **0.204804** | **0.244356** | **134 / 0 / 0** (129 spans) |
| Conservative C (support + conf 0.80) | 0.210281 | 0.187289 | 0.205605 | 0.244207 | 97 / 13 / 12 |

*Reference-assisted clip-oracle diagnostics (non-deployable upper bounds):* Turbo-half + MERaLiON adapted `0.185702` (zero-shot MER: `0.188390`); + Turbo-full `0.177409`.

### 4. Follow-On Whisper Large-v3 Research & Ablations (OOF, No Leaderboard Score)

Source: [FINAL_9H_REPORT.md](FINAL_9H_REPORT.md) and [overnight_attack/OVERNIGHT_REPORT.md](overnight_attack/OVERNIGHT_REPORT.md). Exact pooled denominator verified: Fold A = 13,929 words, Fold B = 3,556 words, total = 17,485 words.

**Half/full LoRA-delta interpolation (scaled factor concatenation, no cross-terms):**

| Full Contribution | Fold A | Fold B | Aggregate | Fold-Model Jember Mean |
|---:|---:|---:|---:|---:|
| 0.00 (half) | 0.216886 | 0.190101 | 0.211438 | 0.268351 |
| 0.25 | 0.211286 | 0.184758 | 0.205891 | 0.259755 |
| 0.50 | 0.205471 | 0.180540 | 0.200400 | 0.253476 |
| 0.75 (soup) | 0.204824 | 0.179415 | 0.199657 | 0.252429 |
| **1.00 (full, selected)** | **0.205542** | **0.178009** | **0.199943** | **0.250635** |

**Fusion, confidence gating, decoding, and N-best ablations (Large-v3 full anchor):**

| Candidate / Policy | Fold A | Fold B | Aggregate | Fold-Model Jember | Ordinary S / I / D | Decision |
|---|---:|---:|---:|---:|---|---|
| Large-v3 standalone | 0.205542 | 0.178009 | 0.199943 | 0.250635 | 0 / 0 / 0 | Base anchor |
| A: Turbo + MER strict span | 0.200732 | 0.174916 | 0.195482 | 0.248393 | 228 / 0 / 0 | Suboptimal |
| A: Turbo + MER short indels | 0.200804 | 0.176884 | 0.195939 | 0.248318 | 210 / 14 / 19 | Rejected |
| B: Turbo half + full strict | 0.205686 | 0.178571 | 0.200172 | 0.249813 | 603 / 0 / 0 | Regresses both folds |
| C: Unambiguous word majority | 0.201307 | 0.177447 | 0.196454 | 0.248318 | 183 / 0 / 0 | Suboptimal |
| **C: Unambiguous consensus (selected)** | **0.199368** | **0.172666** | **0.193938** | **0.246001** | **277 / 0 / 0** (267 spans, 173/372 clips) | **Selected (-105 errors, -3.00% rel.)** |
| D: Low-confidence gate (0.60 / 0.80 / 0.95) | 0.2040 / 0.2011 / 0.1997 | 0.1780 / 0.1752 / 0.1724 | 0.1987 / 0.1958 / 0.1942 | 0.2479 / 0.2474 / 0.2467 | — | Fails both-fold robustness |
| Cross-fold logistic edit gate | 0.200876 | 0.176040 | 0.195825 | 0.247571 | — | Rejected both directions |
| Trigram N-best rescoring (beam 3 + greedy) | 0.198937 | 0.171822 | 0.193423 | 0.244506 | 305 / 2 / 8 | Failed gate (+9 words < 0.0015 threshold) |

*Other decoding checks:* Forced-Indonesian and auto-language greedy produced identical transcripts on both folds. Beam-3 greedy comparison on Fold B scored `0.180259` standalone vs. `0.178009` greedy (`0.176322` vs. `0.172666` fused); Fold A hit the 1-hour cap (96/294 clips partial) and was not claimed as a two-fold result. *Reference-assisted clip oracles (non-deployable):* Large+Turbo `0.183929`, Large+MERaLiON `0.178725`, triple `0.170603`.

**Final all-data Jember holdout check (162 session-disjoint clips, phrase-loop safeguard):**
- Large-v3 full without phrase guard: `0.265660` standalone / `0.261175` consensus.
- Large-v3 full **with fixed phrase guard**: `0.246524` standalone / **`0.242039`** consensus (removes 168 loop words on 1 clip; 0 changes on either OOF fold or fold-model Jember checks).
- Comparison: 75% soup `0.247720` / `0.242488`; half `0.268501` / `0.257737`; old conservative Turbo system consensus `0.242189`.

### 5. Historical DrivenData Leaderboard Progression (Separate from Research Manuscript)

Transcribed from the preserved submission screenshot ([docs/case_study/leaderboard_progression.png](docs/case_study/leaderboard_progression.png)) and evidence manifest ([docs/case_study/evidence_manifest.json](docs/case_study/evidence_manifest.json)). Column headers are cropped in the source image; earlier project records identify column 1 as public leaderboard WER and column 2 as the reported final score. Both columns represent the same submission row.

| Stage | First Column | Second Column | Evidence |
|---|---:|---:|---|
| Early system | 0.4273 | 0.4234 | Exact checkpoint hash not recovered |
| Early iteration | 0.4140 | 0.4123 | Intermediate submission |
| Legacy ensemble stage | 0.4009 | 0.3963 | Public LB WER 0.4009 confirmed in project history |
| Adapted Whisper Turbo (`r3`, half) | 0.2862 | 0.2914 | Phase 1 single-model submission |
| Protected three-model fusion (Cand. B) | 0.2786 | 0.2837 | Turbo-half + MERaLiON + Turbo-full |
| **Conservative final Turbo system** | **0.2712** | **0.2743** | Matches [submitted_cuda_log.txt](docs/case_study/submitted_cuda_log.txt) (52 entries, 1,840.1 s CUDA) |

Same-column reductions: **0.4234 -> 0.2743 (-0.1491, 35.21% relative)**; **0.4273 -> 0.2712 (-0.1561, 36.53% relative)**.

![Conversation-disjoint OOF comparison](docs/case_study/oof_comparison.png)

---

## Repository Structure

```text
lost-in-transcription/
├── README.md                          # Project overview, methodology, verified results
├── docs/
│   ├── README.md                      # Documentation index & evidence boundaries
│   ├── eda_and_data/                  # Dataset audit (Findings.md), v1 Preprocess.md, v2 IMPLEMENTATION.md
│   ├── legacy_ensemble/               # Early ensemble docs, routing diagnosis, dev log
│   └── case_study/                    # Evidence manifest, 88-cache inventory CSV, CUDA log, figures
├── src/                               # Reusable v2 preprocessing library
├── scripts/                           # Preprocessing builder/validator, significance & legacy scripts
├── tests/                             # Preprocessing & legacy ensemble unit tests
├── phase1_whisper_anchor/             # Whisper Turbo LoRA pipeline, official scorer snapshot, tests
├── phase2_meralion/                   # MERaLiON decoder-only LoRA, frozen feature cache, license PDF
├── phase3_protected_fusion/           # Span-support fusion, conservative Turbo system, tests
├── phase4_stronger_anchor/            # Interrupted Ratio-4 Turbo experiment record (checkpoint absent)
├── overnight_attack/                  # Whisper Large-v3 BF16/FP32 LoRA training & evaluation code
├── final_9h_attack/
│   ├── configs/                       # selected_final.json, candidate_consensus.json, standalone_backup.json
│   └── runtime/                       # Offline engine, unique-alignment consensus, phrase-loop guard
├── submission_src/                    # Historical legacy ensemble runtime & model licenses
├── artifacts/                         # Historical archive inventories & FINAL_RECOMMENDED.json receipt
├── demo.py                            # Local anchor-only Whisper Large-v3 transcription CLI
├── run_pipeline.py                    # Stage-explicit pipeline helper (requires local assets)
├── Preprocessing_EDA.ipynb            # Consolidated EDA & v2 preprocessing notebook
├── LostInTranscription_Pipeline.ipynb # Walk-through notebook (requires local assets)
├── FINAL_9H_REPORT.md                 # Full Large-v3 follow-on experimental report
├── LOST_IN_TRANSCRIPTION_CASE_STUDY.md# Detailed technical & historical competition case study
├── MODEL_ARTIFACTS.md                 # Current artifact availability audit (2026-12-10)
└── FACULTY_HANDBOOK.md                # Review guide & manuscript scope notes
```

---

## Technology Stack & Reproducibility

**Stack:** Python 3.12+ (offline CUDA runtime lock: Transformers `4.57.6`, PyTorch `2.11.0+cu130`, `tokenizers 0.22.2`, `librosa 1.0.0`, `soundfile 0.14.0`), Hugging Face `peft`, `accelerate`, `safetensors`, `numpy`, `pandas`, `scikit-learn` (for rejected gate experiments only), `jiwer`, `matplotlib`.

### What Works in a Fresh Clone

A fresh clone contains **no datasets, no model weights, and no submission archives** and never downloads them automatically. Pure-Python source verification and unit tests run immediately without GPU or data:

```bash
# Pure-stdlib tests (no numpy/torch required)
python3 -m unittest tests/test_ensemble_runtime.py -v
python3 -m unittest final_9h_attack/test_runtime.py final_9h_attack/test_phrase_guard.py -v

# Full unit tests (after installing requirements.txt / inference dependencies)
python3 -m unittest discover -s tests -p 'test_*.py' -v
python3 -m unittest discover -s phase1_whisper_anchor/tests -v
python3 -m unittest discover -s phase2_meralion/tests -v
python3 -m unittest discover -s phase3_protected_fusion/tests -v
```

### Running With Locally Restored Assets

If you hold authorized audio and restored model weights locally (see [MODEL_ARTIFACTS.md](MODEL_ARTIFACTS.md) for current availability):

```bash
# Rebuild and validate v2 preprocessing (requires raw Jember & dev corpora)
python scripts/build_preprocessing.py --version v2 --clean
python scripts/validate_preprocessing.py --version v2
python phase1_whisper_anchor/training/prepare_splits.py

# Anchor-only transcription demo (uses Whisper Large-v3 + phrase-loop guard; MPS uses FP32 in demo.py vs. BF16 in selected_final.json)
python demo.py --audio /path/to/authorized/audio.wav \
  --model final_9h_attack/models/selected_large
```

Note that the full three-model consensus inference, historical submission ZIPs, `overnight_attack/runs/`, and the interrupted `phase4_stronger_anchor/` Ratio-4 checkpoint are **not reproducible from a fresh clone** because supporter weights, training states, and restricted datasets are absent.

---

## Research Limitations & Open Challenges

1. **Narrow conversation coverage.** OOF evaluation covers 372 clips from only **2 conversations** (speakers 1, 6 supply 79.7% of words). The target dev set contains only 20 `ind` clips and **0 `jav`-only clips**, so pure-Javanese performance cannot be measured locally.
2. **Selection effects & statistical power.** Recipes and fusion variants were repeatedly compared on the same two folds. Existing clip-wise significance utilities are exploratory and require conversation-clustered, selection-aware analysis before formal claims.
3. **Unmeasured hidden-set score for Large-v3.** No leaderboard score exists for the Large-v3 consensus system; its improvements over Turbo remain local OOF findings.
4. **Approximate long-clip training alignment.** The 29 labelled clips over 30 s were split heuristically near a low-energy midpoint without word-level timestamps.
5. **Diacritic stripping trade-off.** Removing scholarly combining marks improved Jember-to-target spelling compatibility but collapses phonemic/dialectal distinctions (e.g., `é`, `ḍ`).
6. **Jember holdout independence.** Jember lacks reliable speaker IDs, so recurring speakers across session-disjoint splits cannot be ruled out. Furthermore, the phrase-loop safeguard was motivated by inspecting one catastrophic loop on this holdout and needs independent confirmation.
7. **Unresolved legacy leaderboard gap & cross-device variance.** Metadata-blind replay did not explain the earlier 0.4009 hidden WER. Batch/backend numerical differences (e.g., batch-4 vs. single-clip decoding) can alter recognition on borderline clips.
8. **Missing baseline comparison.** A matched comparison against tuned ROVER/MBR baselines and a full literature novelty review remain open for the ongoing manuscript.

---

## Attribution, Licenses & Integrity

- **Collaboration:** Ongoing collaborative research associated with **SPELLL**. Repository history also documents AI-assisted coding and analysis workflows during competition development (see [LOST_IN_TRANSCRIPTION_CASE_STUDY.md](LOST_IN_TRANSCRIPTION_CASE_STUDY.md#171-what-i-contributed)).
- **Model licenses:** OpenAI Whisper Large-v3-Turbo (MIT) and Whisper Large-v3 (Apache-2.0, rev `06f233fe06e710322aca913c1bc4249a0d71fce1`); MERaLiON-3-3B-ASR by A*STAR Singapore (public licence with Gemma Terms of Use annex; preserved in [phase2_meralion/MERaLiON-3-Public-Licence.txt](phase2_meralion/MERaLiON-3-Public-Licence.txt)). See [final_9h_attack/MODEL_NOTICES.md](final_9h_attack/MODEL_NOTICES.md) and [phase1_whisper_anchor/MODEL_LICENSES.md](phase1_whisper_anchor/MODEL_LICENSES.md).
- **References:** Radford et al. (2022), *Robust Speech Recognition via Large-Scale Weak Supervision*; Hu et al. (2021), *LoRA: Low-Rank Adaptation of Large Language Models*; DrivenData [lost-in-transcription-runtime](https://github.com/drivendataorg/lost-in-transcription-runtime).
- **Data controls:** Do not commit raw audio, transcripts, clip-level predictions, model weights, credentials, or private manuscript drafts.
