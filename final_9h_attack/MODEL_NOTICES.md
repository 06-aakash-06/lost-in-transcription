# Model and code notices

> **Availability audit (2026-12-10):** this file records the model notices used for a historical offline package; it does not mean all named model files are in the current checkout. The selected Large-v3 base and delta are available locally under ignored `models/selected_large/`. Turbo/MERaLiON supporters and the packaged `config.json` are absent. The historical submission archives are missing. A fresh clone cannot run the full three-model system.

The historical package used a locally adapted OpenAI Whisper Large-v3 checkpoint from `openai/whisper-large-v3`, pinned to revision `06f233fe06e710322aca913c1bc4249a0d71fce1`, whose distribution declares Apache-2.0. `APACHE_LICENSE.txt` accompanies the source. The original OpenAI Whisper implementation is MIT licensed; `WHISPER_LICENSE.txt` preserves that license. The selected local Large-v3 folder contains a public base snapshot and domain delta; inference preserves the frozen BF16 training-base values and FP32 LoRA residuals. No endorsement by OpenAI is implied.

Historical packages could include MERaLiON, developed by the Agency for Science Technology And Research (A*STAR), Singapore. Its public license includes additional referenced terms and a Gemma Terms of Use annex. The adapted model files are not available in the current checkout. Check the upstream terms before any redistribution.

The independent submission entrypoint and conservative fusion modifications are provided under MIT terms in `WHISPER_LICENSE.txt`. These notices preserve provenance and do not imply that model weights or a complete offline runtime package are currently available.
