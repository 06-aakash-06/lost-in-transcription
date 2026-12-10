#!/usr/bin/env python3
"""
Unified End-to-End Research Pipeline Orchestrator.
Domain Adaptation and Conservative Hypothesis Consensus for Indonesian-Javanese ASR.

Usage:
    python run_pipeline.py --stage smoke         # source import check only; no audio/model inference
    python run_pipeline.py --stage audit         # Audit datasets and report data health
    python run_pipeline.py --stage preprocess    # Run preprocessing and generate disjoint folds
    python run_pipeline.py --stage evaluate      # Run out-of-fold model evaluation
    python run_pipeline.py --stage consensus     # Run conservative hypothesis consensus
    python run_pipeline.py --stage significance  # Compute Wilcoxon tests & bootstrap 95% CIs
    python run_pipeline.py --stage all           # disabled; choose a stage after checking required local assets
"""

from __future__ import annotations
import argparse
import sys
import subprocess
from pathlib import Path
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def print_banner(title: str):
    print("\n" + "=" * 65)
    print(f"🚀 [PIPELINE STAGE] {title}")
    print("=" * 65)


def stage_smoke() -> int:
    """Check source imports without claiming model or data inference works."""
    print_banner("Source Import Check (No Inference)")
    try:
        from final_9h_attack.runtime.audio import load_audio  # noqa: F401
        from final_9h_attack.runtime.whisper import Whisper  # noqa: F401
        from final_9h_attack.runtime.repetition_guard import guard  # noqa: F401
    except Exception as exc:
        print(f"❌ Runtime source import failed: {type(exc).__name__}: {exc}")
        return 1
    print("✅ Runtime source imports succeeded.")
    print("No audio was bundled or processed, and no model weights were loaded.")
    print("For local anchor inference, use demo.py with an explicit authorized --audio and --model path.")
    return 0


def stage_audit() -> int:
    """Audit raw datasets and print health report."""
    print_banner("Data Audit & Health Check")
    dev_dir = ROOT / "indonesian_dev"
    jember_dir = ROOT / "Jember Javanese Spontaneous Speech Corpus"
    samples_dir = ROOT / "samples"

    dev_ok = dev_dir.exists() and (dev_dir / "metadata.tsv").exists()
    jember_ok = jember_dir.exists() and any(jember_dir.glob("*.tsv"))
    samples_ok = samples_dir.exists() and (samples_dir / "manifest.tsv").exists()

    print(f"📂 Status of Data Directories:")
    print(f"   • Local sample assets (not distributed):     {'✅ Available locally' if samples_ok else 'ℹ️ Not included in fresh clone'}")
    print(f"   • Competition Dev Set (indonesian_dev/):      {'✅ Ready' if dev_ok else '⚠️ Not Present (Local Only)'}")
    print(f"   • Supplementary Corpus (Jember Corpus/):     {'✅ Ready' if jember_ok else '⚠️ Not Present (Local Only)'}")

    if dev_ok:
        dev_meta = pd.read_csv(dev_dir / "metadata.tsv", sep="\t")
        print(f"\n📊 Indonesian Dev Set Statistics:")
        print(f"   • Total Audio Clips: {len(dev_meta)}")
        print(f"   • Conversations:     {sorted(dev_meta['convo_id'].unique().tolist())}")
        print(f"   • Languages:         {dev_meta['language'].value_counts().to_dict()}")

    if jember_ok:
        tsv_files = list(jember_dir.glob("*.tsv"))
        print(f"\n📊 Supplementary Jember Corpus:")
        print(f"   • Annotation File:   {tsv_files[0].name}")
        jember_meta = pd.read_csv(tsv_files[0], sep="\t")
        print(f"   • Raw Annotation Rows: {len(jember_meta)}")

    if not dev_ok or not jember_ok:
        print("\n💡 NOTE FOR EXTERNAL COLLABORATORS / FACULTY:")
        print("   The complete raw training corpora (~10GB) are excluded from Git to prevent repository bloat.")
        print("   • No sample audio or adapted model weights are included in a fresh clone.")
        print("   • Review authorized data access notes in docs/eda_and_data/COMPETITION_ANALYSIS.md and current assets in MODEL_ARTIFACTS.md.")

    return 0


def stage_preprocess() -> int:
    """Run versioned data preprocessing and generate disjoint folds."""
    print_banner("Preprocessing & Disjoint Split Generation")
    dev_dir = ROOT / "indonesian_dev"
    if not (dev_dir.exists() and (dev_dir / "metadata.tsv").exists()):
        print("⚠️ Full raw dataset not present in indonesian_dev/. Preprocessing requires raw audio.")
        print("Skipping full preprocessing. Checking existing processed manifests...")
        if (ROOT / "processed/v2").exists():
            print("✅ Preprocessed artifacts exist in processed/v2/")
            subprocess.run([sys.executable, str(ROOT / "scripts/validate_preprocessing.py")])
            return 0
        return 1

    print("Executing scripts/build_preprocessing.py...")
    res = subprocess.run([sys.executable, str(ROOT / "scripts/build_preprocessing.py")])
    if res.returncode != 0:
        return res.returncode

    print("Preparing conversation-disjoint split manifests...")
    prep_splits = ROOT / "phase1_whisper_anchor/training/prepare_splits.py"
    if prep_splits.exists():
        subprocess.run([sys.executable, str(prep_splits)])

    print("Validating preprocessing...")
    return subprocess.run([sys.executable, str(ROOT / "scripts/validate_preprocessing.py")]).returncode


def stage_evaluate(manifest: str | None = None) -> int:
    """Run the optional standalone Large-v3 anchor evaluator on an explicit local manifest."""
    print_banner("Optional Local Large-v3 Anchor Evaluation")
    model_path = ROOT / "final_9h_attack/models/selected_large"
    if not model_path.exists():
        print(f"❌ Model weights not found at: {model_path}")
        print("The repository does not download or include private adapted weights. See MODEL_ARTIFACTS.md.")
        return 1
    if not manifest:
        print("Provide --manifest with a local, authorized TSV containing clip_id, path, and text columns.")
        return 2
    target_manifest = Path(manifest).expanduser().resolve()
    if not target_manifest.is_file():
        print(f"❌ Manifest not found: {target_manifest}")
        return 1
    config = ROOT / "final_9h_attack/configs/standalone_backup.json"
    output = ROOT / "final_9h_attack/results/manual_anchor_evaluation.json"
    cmd = [sys.executable, str(ROOT / "final_9h_attack/evaluate_model.py"),
           "--model", str(model_path), "--config", str(config),
           "--manifest", str(target_manifest), "--output", str(output)]
    print("This runs local anchor inference and writes clip-level predictions locally.")
    print(f"Output: {output}")
    return subprocess.run(cmd).returncode


def stage_consensus() -> int:
    """Replay saved local hypotheses; does not run inference or statistical tests."""
    print_banner("Cached Hypothesis Consensus Comparison")
    print("Requires local ignored prediction caches and licensed reference data.")
    cmd = [sys.executable, str(ROOT / "final_9h_attack/compare_fusion.py"), "--coefficient", "1.0"]
    return subprocess.run(cmd).returncode


def stage_significance() -> int:
    """Run historical clip-wise diagnostics; not conversation-clustered inference."""
    print_banner("Exploratory Clip-wise Statistical Diagnostic")
    print("This is not conversation-clustered or selection-aware evidence; review before publication.")
    cmd = [sys.executable, str(ROOT / "scripts/evaluate_significance.py"), "--bootstrap-rounds", "1000"]
    return subprocess.run(cmd).returncode


def stage_all() -> int:
    """Refuse implicit multi-stage runs with data and compute side effects."""
    print("The former 'all' stage implied a self-contained pipeline but does not match current asset availability.")
    print("Run explicit stages only after reviewing their local data, model, and output requirements.")
    return 2


def main():
    parser = argparse.ArgumentParser(
        description="Unified Research Pipeline for Indonesian-Javanese Code-Switched ASR."
    )
    parser.add_argument(
        "--stage",
        choices=["smoke", "audit", "preprocess", "evaluate", "consensus", "significance", "all"],
        default="audit",
        help="Pipeline stage to execute (default: audit)",
    )
    parser.add_argument(
        "--manifest",
        type=str,
        default=None,
        help="Custom TSV manifest path for evaluate stage",
    )

    args = parser.parse_args()

    stage_map = {
        "smoke": stage_smoke,
        "audit": stage_audit,
        "preprocess": stage_preprocess,
        "evaluate": lambda: stage_evaluate(args.manifest),
        "consensus": stage_consensus,
        "significance": stage_significance,
        "all": stage_all,
    }

    return stage_map[args.stage]()


if __name__ == "__main__":
    sys.exit(main())
