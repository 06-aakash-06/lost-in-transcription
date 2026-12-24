"""Synthetic-only tests for the local verification wrapper."""
import csv
import hashlib
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest

import verify_lumajang as v


class VerificationTests(unittest.TestCase):
    def test_frozen_normalization(self):
        self.assertEqual(v.words('“CAFÉ,” ... A-B'), ("café", "", "a-b"))
        self.assertEqual(v.words("e\u0301"), ("é",))

    def test_distances_and_denominators(self):
        rows = [
            {"proposed": "a b", "post": "a", "group_id": "g"},
            {"proposed": "", "post": "c d", "group_id": "g"},
            {"proposed": "a", "post": "x", "group_id": "g"},
        ]
        s = v.summarize(rows)
        self.assertEqual(s["nonempty_pairs"], 2)
        self.assertEqual(s["paired_word_edits"], 2)
        self.assertEqual(s["paired_proposed_words"], 3)
        self.assertEqual(s["paired_post_edited_words"], 2)
        self.assertEqual(s["all_post_edited_words"], 4)
        self.assertEqual(s["distance_over_post_edited_words"], 1)

    def test_primary_is_order_independent_and_outcome_blind(self):
        rows = [{"record_id": f"synthetic-{g}-{i}", "group_id": f"group_{g:02d}",
                 "post": "synthetic", "proposed": "", "gain": i}
                for g in range(1, 6) for i in range(9)]
        a = v.primary_sample(rows)
        b = v.primary_sample(list(reversed(rows)))
        self.assertEqual([r["record_id"] for r in a], [r["record_id"] for r in b])
        self.assertEqual(len(a), 30)
        for g in range(1, 6):
            self.assertEqual(sum(r["group_id"] == f"group_{g:02d}" for r in a), 6)
        for row in rows:
            row["gain"] = -row["gain"]
        self.assertEqual(a, v.primary_sample(rows))

    def test_archive_pins_pairing_and_local_packet(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            metadata = io.StringIO(newline="")
            writer = csv.DictWriter(metadata, fieldnames=v.FIELDS, delimiter="\t",
                                    lineterminator="\n")
            writer.writeheader()
            names = []
            for group in range(5):
                for item in range(6):
                    name = f"synthetic-{group}-{item}.opus"
                    names.append(name)
                    writer.writerow(dict(zip(v.FIELDS, (name, str(group), "a", "b"))))
            raw = metadata.getvalue().encode()
            archive = root / "synthetic.tar.gz"
            with tarfile.open(archive, "w:gz") as tar:
                for name, data in [("release/Mapping.tsv", raw),
                                   *((f"release/{n}", b"synthetic") for n in names)]:
                    info = tarfile.TarInfo(name)
                    info.size = len(data)
                    tar.addfile(info, io.BytesIO(data))
            pins = {"archive_sha256": v.file_digest(archive),
                    "metadata_sha256": hashlib.sha256(raw).hexdigest()}
            rows = v.read_release(archive, pins)
            self.assertEqual(len(rows), 30)
            with self.assertRaises(ValueError):
                v.read_release(archive, {**pins, "archive_sha256": "0" * 64})
            with self.assertRaises(ValueError):
                v.read_release(archive, {**pins, "metadata_sha256": "0" * 64})
            packet = root / "packet"
            v.prepare_packet(v.primary_sample(rows), archive, packet)
            self.assertTrue((packet / "coordinator_only" / "reference_cards.tsv").is_file())
            self.assertEqual((packet / "coordinator_only" / "key.tsv").stat().st_mode & 0o777, 0o600)
            with self.assertRaises(FileExistsError):
                v.prepare_packet(v.primary_sample(rows), archive, packet)

    def test_insufficient_group_cannot_be_substituted(self):
        with self.assertRaises(ValueError):
            v.primary_sample([{"record_id": "synthetic", "group_id": "g", "post": "x"}])


if __name__ == "__main__":
    unittest.main()
