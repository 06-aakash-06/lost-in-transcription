# Reference provenance audit protocol

## Required documentary review

Record the listing, terms, release information, access date and any available official documentation. Ask the dataset maintainers who produced each field, whether a model assisted, what source was edited, and which spelling, segmentation, code-switching and disfluency rules applied. Ask about coverage, translation, review, adjudication and edit logs. Prepare questions locally and obtain authorization before contacting anyone.

Maintain a source register distinguishing direct documentation, maintainer statements, mechanical observations and unanswered questions. The field names alone do not establish authorship, editing direction, reference quality, or two legitimate conventions. A shared filename does not prove identical speech coverage.

## Required mechanical checks

Verify the pinned archive and metadata hashes, schema, one-to-one filename pairing and missing fields. Compute word totals on all rows and on nonempty paired rows separately. Apply the frozen Unicode word normalization and unit-cost word edit distance. State which field supplies the denominator for any normalized distance. A string difference cannot establish a linguistic cause or a preferred reference.

## Original audit sample

The primary protocol uses the frozen outcome-blind selection. Use all rows with a nonempty post-edited field, form pseudogroups from the sorted distinct metadata group values, and select six per group by the original SHA-256 ordering. The seed and exact ordering are implemented in the local script. Selection uses no correction outcomes. The metadata groups are not verified speakers or sessions.

Compare the reconstructed primary key against the authorized original key when access is permitted. The program can compare them locally without emitting identifiers. If the original key cannot be accessed, record that the method was reproduced and the original key was not checked. If checksums, schema or selection differ, stop and document the blocker. Do not silently substitute a new sample.

The separate historical diagnostic sample was outcome-informed. It is excluded from the primary audit and cannot be reconstructed from metadata alone. Do not pool it for prevalence estimates or request restricted model outcomes to recreate it.

## Optional human work

Proceed only after the access, ethics and reader conditions in [human instructions](HUMAN_ANNOTATION_INSTRUCTIONS.md) have been met. Preserve human results, disagreements and adjudication separately. An AI system may assist with code or formatting on synthetic inputs. Its linguistic judgments are not independent human annotations.
