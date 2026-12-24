# Dataset access and verification

## Official acquisition

Use [ASR Javanese-Lumajang Dialect on Mozilla Data Collective](https://mozilladatacollective.com/datasets/cmumq51mj0aacny078eindv36). The listing identifier is `cmumq51mj0aacny078eindv36`. The listed archive name is `asr-javanese-lumajang-dialect-ad3d9448.tar.gz`. The historical browser download may have a different local filename.

Sign in to your own account, use the listing's access request or download workflow, read and independently accept the applicable terms and license, and retain the access receipt privately. Review the [MDC consumer terms](https://mozilladatacollective.com/terms/consumers) and the current listing before use. If access is denied, stop and contact the provider through its official process. Never use another person's credentials or copy the archive from this project.

The listing displays CC BY-NC-SA 4.0 and additional platform access conditions. Check the current terms and the intended use with the provider. Access to the dataset does not automatically authorize redistribution, publication, reviewer access or a third-party AI upload.

## Pinning the analyzed release

The historical analysis pinned a particular archive and its `Mapping.tsv` member by SHA-256. Obtain the two expected hashes in the separately controlled local pin file only after sharing clearance. If no pin file can be shared, request an authorized local comparison from the evidence custodian. The listing does not supply a verified publisher checksum in the historical record. A match establishes equality to the analyzed bytes, not independent publisher authentication. Stop on a mismatch and document the discrepancy.

Use a private local directory outside all Git checkouts and cloud-synced folders for the archive, pins and results. Suggested layout:

```text
local-private/
  dataset/<official-archive-name>
  pins.json
  results/
  coordinator-packet/  # only after audit clearance
```

See [reproduction commands](REPRODUCTION_COMMANDS.md) for verification without extracting audio. The program checks the archive, metadata, schema and filename pairing before calculating local aggregate comparisons. It does not establish that paired fields cover the same speech.
