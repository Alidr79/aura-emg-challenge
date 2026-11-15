# Third-party code

| Path | Source | Version | License |
|---|---|---|---|
| `aura_net/` | [pieeg/Aura_Net](https://huggingface.co/pieeg/Aura_Net) on Hugging Face | commit [`811ddf6`](https://huggingface.co/pieeg/Aura_Net/tree/811ddf684c7b5d77dff69b9af7c8e337f0aaacec) (2026-10-29) | MIT |

AuraNet is the host's baseline for this competition: architecture and training code only (no trained weights
were published). We import the original class unchanged from `aura_net/aura_pipeline/model.py` and extend it in
`src/auranet.py`. Do not edit the files under `aura_net/`; change `src/auranet.py` instead.
