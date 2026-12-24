# Reproduction commands

## Synthetic checks

Run from this directory using Python 3.11 or a compatible supported version. The dependency is pinned to the version used for the local verification.

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -B -m unittest -v test_verify_lumajang.py
```

Keep the environment outside the checkout if preferred. Do not commit it. Package installation accesses the package index and should follow local policy. The verification program itself has no network access.

## Authorized local data

Set these variables to approved local paths. The pin file must come from an authorized source. The output directory must already exist outside the checkout and outside synced storage. Use a restrictive file creation mask.

```sh
umask 077
export ARCHIVE="/approved/local/dataset/asr-javanese-lumajang-dialect-ad3d9448.tar.gz"
export PINS="/approved/local/pins.json"
export RESULTS="/approved/local/results"
python -B verify_lumajang.py --archive "$ARCHIVE" --pins "$PINS" \
  --accept-local-terms > "$RESULTS/verification.json"
```

The flag records your own confirmation of authorized local use. Check the exit status before reading the result. A failed check may leave an empty redirected file. The output contains restricted aggregates. Do not send it to an external assistant or repository.

If separately authorized to access the original sample key, add `--compare-private-key "$ORIGINAL_KEY"` to the command. The program emits only a match flag. Without the key, report the methodological reconstruction and the missing key comparison separately.

## Optional controlled packet

Only after documented audit clearance and with a new, nonexistent destination outside the checkout, run the following locally.

```sh
python -B verify_lumajang.py --archive "$ARCHIVE" --pins "$PINS" \
  --accept-local-terms --audit-clearance-confirmed \
  --prepare-dir "/approved/local/new-coordinator-packet" \
  > "$RESULTS/packet_receipt.json"
```

The packet contains sensitive audio pointers, blinded reference cards and a private key. It does not copy audio. The coordinator must restrict access, randomize assignments and reveal reference cards only after independent transcripts are locked. No packet should be created when clearance is unresolved.
