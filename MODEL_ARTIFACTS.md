# Model and Data Artifact Status

This inventory reflects the workspace audit on 2026-12-10. “Historical report” means a past run record, not a claim that the named artifact is present now. Do not use report manifests or sidecars as proof that missing files are recoverable.

| Artifact | Current availability | Notes |
|---|---|---|
| Selected Large-v3 base and domain delta | Present locally, ignored by Git | `final_9h_attack/models/selected_large/`; base is about 3.09 GB and delta about 115 MB. Selected anchor is full-epoch, not model soup. Respect upstream license and redistribution terms. |
| 0.75 Large-v3 soup adapter | Present locally, ignored by Git | `final_9h_attack/models/final_soup_0.75/`; comparison only, not selected. |
| Turbo supporter weights | Not present at the historical phase paths | Some supporter prediction caches remain local. |
| MERaLiON adapted weights | Not present at the historical phase paths | Some supporter prediction caches remain local; check model notices and upstream terms before any redistribution. |
| Protected three-model competition package | Incomplete in current tree | Runtime source/reports exist; package `config.json` and several model assets are absent. |
| Ratio-4 Turbo resume checkpoint | Missing | `phase4_stronger_anchor/RESUME.md` describes the 2026 interrupted state; the referenced run directory is absent. |
| Large-v3 optimizer/training state | Missing | Historical verification JSON records hashes, but `overnight_attack/runs/` is absent. |
| Competition audio, Jember data, transcripts | Local-only restricted assets | Excluded from the public current tree; permissions vary by source. |
| Clip-level reference/prediction caches | Local-only ignored derivatives | Available for some OOF and Jember analyses; not included in a fresh clone. |
| Named multi-gigabyte submission ZIPs | Missing from `artifacts/` | Existing manifests/sidecars refer to archives not present. Recovered orphan ZIPs do not match those recorded hashes and remain under neutral local names. |
| V0 manuscript and presentations | Local archival copy | Contain corpus-derived excerpts/figure; not public current-tree artifacts after the maintenance change. |
| V1 faculty-reviewed source bundle | Local-only | Supplied ZIP contained source/figure but no original PDF. Its local seven-page render is reconstructed; see private version records. |

The root README gives an anchor-only demo command for a user who has independently restored permitted weights and audio. No script silently downloads confidential data or missing adapted weights.
