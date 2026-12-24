# Aniruth reference provenance handoff

## Purpose

Investigate how the two released Lumajang reference fields were produced. The research freeze remains closed. This handoff supports documentary review, local mechanical checks and, only after clearance, an independent bilingual audit. It does not authorize new ASR inference, training, candidate generation or changes to the frozen findings.

## Start here

1. Read [the permission matrix](COLLABORATOR_PERMISSION_MATRIX.md) and [dataset access instructions](DATASET_ACCESS_AND_VERIFICATION.md).
2. Obtain access independently from Mozilla Data Collective. Obtain the local checksum pins through an approved channel before attempting an exact-release check.
3. Follow [the reproduction commands](REPRODUCTION_COMMANDS.md) and keep all real-data outputs in an approved local restricted location.
4. Follow [the provenance protocol](REFERENCE_PROVENANCE_AUDIT_PROTOCOL.md). The [human instructions](HUMAN_ANNOTATION_INSTRUCTIONS.md) apply only if the audit receives separate clearance.
5. Compare local results with the separately controlled expectations. See [expected results](EXPECTED_AGGREGATE_RESULTS.md) for the limits on sharing.

The execution prompt is in [Antigravity instructions](ANTIGRAVITY_EXECUTION_PROMPT.md). Use only synthetic examples with any external assistant. The script runs locally and makes no network or model calls.

## Boundaries

No data, transcript excerpts, audio, identifiers, model outputs, audit packets or private research results are included here. The local private supplement is outside this Git directory and requires explicit sharing clearance. A repository or release with restricted visibility does not itself authorize sharing.
