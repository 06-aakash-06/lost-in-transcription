#!/usr/bin/env python3
"""Local, metadata-only verification of the pinned Lumajang release.

No network, model calls or audio decoding. Results and optional packets are
restricted research material. Run in an approved local environment only.
"""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import tarfile
import unicodedata
from collections import Counter, defaultdict

from rapidfuzz.distance import Levenshtein

FIELDS = ("audio_filename", "speaker_number", "proposed transcription",
          "post-edited transcription")
SEED = "phase3b-independent-adjudication-v1"
PUNCTUATION = '.,!?;:…“”"()[]'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def words(text):
    return tuple(unicodedata.normalize("NFC", t).casefold().strip(PUNCTUATION)
                 for t in text.split())


def read_release(archive, pins):
    """Read only metadata content and audio member names. Never extract audio."""
    if file_digest(archive) != pins["archive_sha256"]:
        raise ValueError("Archive checksum mismatch; stop and verify the release.")
    with tarfile.open(archive, "r:gz") as tar:
        members = tar.getmembers()
        if any(PurePosixPath(m.name).is_absolute() or
               ".." in PurePosixPath(m.name).parts or m.issym() or m.islnk()
               for m in members):
            raise ValueError("Unsafe archive member; stop.")
        metadata = [m for m in members if m.isfile() and
                    PurePosixPath(m.name).name == "Mapping.tsv"]
        audio = [m for m in members if m.isfile() and m.name.lower().endswith(".opus")]
        if len(metadata) != 1:
            raise ValueError("Expected one metadata member.")
        stream = tar.extractfile(metadata[0])
        if stream is None:
            raise ValueError("Cannot read metadata.")
        raw = stream.read()
    if digest(raw) != pins["metadata_sha256"]:
        raise ValueError("Metadata checksum mismatch; stop and verify the release.")
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")), delimiter="\t")
    if tuple(reader.fieldnames or ()) != FIELDS:
        raise ValueError("Unexpected metadata schema; stop.")
    rows = list(reader)
    if any(None in r or any(r.get(k) is None for k in FIELDS) for r in rows):
        raise ValueError("Malformed metadata row; stop.")
    audio_by_name = {PurePosixPath(m.name).name: m.name for m in audio}
    names = [PurePosixPath(r["audio_filename"]).name for r in rows]
    if (len(audio_by_name) != len(audio) or len(set(names)) != len(names)
            or set(names) != set(audio_by_name)):
        raise ValueError("Metadata and audio names do not match one to one.")
    labels = sorted({r["speaker_number"] for r in rows})
    group = {label: f"group_{i:02d}" for i, label in enumerate(labels, 1)}
    records = []
    for row, name in zip(rows, names):
        member = audio_by_name[name]
        records.append({"record_id": PurePosixPath(member).stem,
                        "group_id": group[row["speaker_number"]],
                        "member": member,
                        "proposed": row["proposed transcription"].strip(),
                        "post": row["post-edited transcription"].strip()})
    if len({r["record_id"] for r in records}) != len(records):
        raise ValueError("Record identifiers are not unique.")
    return records


def primary_sample(records):
    groups = defaultdict(list)
    for row in records:
        if row["post"]:
            groups[row["group_id"]].append(row)
    selected = []
    for group in sorted(groups):
        rank = lambda r: digest(f"{SEED}|primary|{r['record_id']}".encode())
        if len(groups[group]) < 6:
            raise ValueError("A pseudogroup lacks the original quota.")
        selected.extend(sorted(groups[group], key=rank)[:6])
    if len(selected) != 30:
        raise ValueError("Unexpected pseudogroup count; do not substitute a sample.")
    return selected


def summarize(records):
    paired = [(words(r["proposed"]), words(r["post"])) for r in records
              if r["proposed"] and r["post"]]
    distance = sum(Levenshtein.distance(p, e) for p, e in paired)
    p_words = sum(len(p) for p, _ in paired)
    e_words = sum(len(e) for _, e in paired)
    return {
        "status": "LOCAL_RESTRICTED_AGGREGATES",
        "metadata_rows": len(records),
        "audio_name_pairs": len(records),
        "pseudogroup_count": len({r["group_id"] for r in records}),
        "proposed_empty": sum(not r["proposed"] for r in records),
        "post_edited_empty": sum(not r["post"] for r in records),
        "all_proposed_words": sum(len(words(r["proposed"])) for r in records),
        "all_post_edited_words": sum(len(words(r["post"])) for r in records),
        "nonempty_pairs": len(paired),
        "paired_proposed_words": p_words,
        "paired_post_edited_words": e_words,
        "paired_word_edits": distance,
        "normalized_exact_pairs": sum(p == e for p, e in paired),
        "distance_over_proposed_words": distance / p_words if p_words else None,
        "distance_over_post_edited_words": distance / e_words if e_words else None,
    }


def compare_key(selected, path):
    """Compare to an authorized original key locally. Never print identifiers."""
    with path.open(encoding="utf-8-sig", newline="") as f:
        key = list(csv.DictReader(f, delimiter="\t"))
    primary = [r for r in key if r["sample_role"] == "representative"]
    expected = [(f"P{i:02d}", r["record_id"], r["group_id"])
                for i, r in enumerate(selected, 1)]
    actual = [(r["sample_code"], r["record_id"], r["group_id"]) for r in primary]
    return actual == expected


def write_tsv(path, fields, rows):
    with path.open("x", encoding="utf-8", newline="") as f:
        os.chmod(path, 0o600)
        writer = csv.DictWriter(f, fieldnames=fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def prepare_packet(selected, archive, dest):
    """Create a private coordinator packet outside the repository, without audio."""
    dest = dest.expanduser().resolve()
    here = Path(__file__).resolve().parent
    root = next((p for p in (here, *here.parents) if (p / ".git").exists()), None)
    if root is None:
        raise ValueError("Run from the handoff checkout to protect repository boundaries.")
    if dest == root or root in dest.parents or any(
            (p / ".git").exists() for p in dest.parents):
        raise ValueError("Packet must be outside all Git checkouts.")
    dest.mkdir(mode=0o700, parents=False, exist_ok=False)
    stage1, stage2, key = [], [], []
    for i, r in enumerate(selected, 1):
        code = f"P{i:02d}"
        flip = int(digest(f"{SEED}|reference-order|{code}".encode())[-1], 16) % 2 == 1
        a, b = (r["post"], r["proposed"]) if flip else (r["proposed"], r["post"])
        stage1.append({"sample_code": code, "audio_archive_local": str(archive.resolve()),
                       "audio_member": r["member"]})
        stage2.append({"sample_code": code, "reference_A": a, "reference_B": b})
        key.append({"sample_code": code, "record_id": r["record_id"],
                    "group_id": r["group_id"],
                    "orientation": "post_edited_is_A" if flip else "proposed_is_A"})
    for name in ("coordinator_only", "stage1_coordinator"):
        (dest / name).mkdir(mode=0o700)
    write_tsv(dest / "stage1_coordinator" / "audio_manifest.tsv",
              ("sample_code", "audio_archive_local", "audio_member"), stage1)
    write_tsv(dest / "coordinator_only" / "reference_cards.tsv",
              ("sample_code", "reference_A", "reference_B"), stage2)
    write_tsv(dest / "coordinator_only" / "key.tsv",
              ("sample_code", "record_id", "group_id", "orientation"), key)
    write_tsv(dest / "stage1_coordinator" / "blank_form.tsv",
              ("sample_code", "protocol", "reader_code", "transcript", "language_spans",
               "uncertainty", "missing_speech", "added_content", "orthographic_variation",
               "lexical_change", "translation_or_paraphrase", "disfluency",
               "unintelligible", "overlap", "reference_preference", "remaining_uncertainty"),
              ({"sample_code": r["sample_code"]} for r in stage1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--pins", required=True, type=Path, help="local authorized checksum JSON")
    parser.add_argument("--accept-local-terms", action="store_true", required=True,
                        help="attest independent access and permission for this local use")
    parser.add_argument("--compare-private-key", type=Path)
    parser.add_argument("--prepare-dir", type=Path)
    parser.add_argument("--audit-clearance-confirmed", action="store_true")
    args = parser.parse_args()
    if args.prepare_dir and not args.audit_clearance_confirmed:
        parser.error("packet preparation requires documented audit clearance")
    try:
        pins = json.loads(args.pins.read_text(encoding="utf-8"))
        records = read_release(args.archive, pins)
        result = summarize(records)
        selected = primary_sample(records)
        result["primary_sample_count"] = len(selected)
        result["primary_pseudogroup_count"] = len({r["group_id"] for r in selected})
        if args.compare_private_key:
            result["original_primary_key_matches"] = compare_key(selected, args.compare_private_key)
            if not result["original_primary_key_matches"]:
                raise ValueError("Original primary key differs; do not substitute a sample.")
        if args.prepare_dir:
            prepare_packet(selected, args.archive, args.prepare_dir)
            result["private_packet_prepared"] = True
        print(json.dumps(result, indent=2, sort_keys=True))
    except (OSError, ValueError, KeyError, tarfile.TarError) as exc:
        # Avoid printing file paths, record identifiers or transcript content.
        parser.exit(1, f"Verification stopped ({type(exc).__name__}); inspect locally.\n")


if __name__ == "__main__":
    main()
