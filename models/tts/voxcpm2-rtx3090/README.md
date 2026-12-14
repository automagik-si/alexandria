# `openbmb/VoxCPM2` — Public Apache-2.0 48 kHz TTS Recipe on 1× RTX 3090 24GB (`SM86`)

- **Recipe ID:** `openbmb-voxcpm2/rtx-3090-24gb/voxcpm-ultimate-clone-48khz`
- **Public Roster Tier:** `alex-tts` (in [`alex-catalog.json`](../../../alex-catalog.json))
- **TTS Spec:** [`models/tts/tts-adoption-spec.json`](../tts-adoption-spec.json) · [`recipes.json`](../../../recipes.json)
- **Live Public Endpoints:** `https://llm.automagik.si/v1/audio/speech` (`alex-tts` & `alex-tts-voxcpm2`, HTTP 200) · `https://automagik.si/api/alexandria/speech` (edge proxy, HTTP 200) · `https://voice.automagik.si/v1/audio/speech` (upstream, HTTP 200)
- **Public Attribution Header (live):** `X-Alex-Attribution: openbmb/VoxCPM2 (Apache-2.0)` across upstream `voice.automagik.si` and edge proxy `https://automagik.si/api/alexandria/speech` (following merged `automagik-si/automagik#2606`)

---

## 1. Pinned Checkpoint & License Hygiene (Audited Live 2026-12-12)

| Field | Verified Value |
|---|---|
| **Hugging Face Repository** | [`openbmb/VoxCPM2`](https://huggingface.co/openbmb/VoxCPM2) |
| **Pinned Commit SHA** | `7936080b41163874f38610f46f438e2c0757f9fd` |
| **License** | `Apache-2.0` (`gated: false`) — commercial-ready, zero revenue cap, zero Hosted TTS API restriction |
| **Architecture** | Tokenizer-free diffusion autoregressive TTS (`MiniCPM-4 2B` + `AudioVAE V2`) |
| **Audio I/O** | `16,000 Hz` reference WAV input → native **`48,000 Hz` RIFF `PCM_16`** WAV output |
| **Languages** | `30` languages including `en-US`, `pt-BR`, and `es-ES` |
| **Cloning Protocol** | **Ultimate Cloning** (`reference_wav_path` + `prompt_wav_path` + `prompt_text`, `load_denoiser=False`, `cfg_value=2.0`, `inference_timesteps=10`) |

---

## 2. Public Legal Migration off Fish Drama-3

`voice.automagik.si` and `https://automagik.si/api/alexandria/speech` migrated from `fishaudio/drama-3` (`Fish Audio Community License v1.0`) to **`Apache-2.0` `openbmb/VoxCPM2`**:

- **Zero license friction on public routes:** `Apache-2.0` removes the FACL v1.0 `$500K/yr` revenue threshold, Hosted TTS API prohibition (`Section III(c)`), and `"Built with Fish Audio"` branding requirement on public endpoints.
- **Live attribution & gateway parity:** Upstream `https://voice.automagik.si/v1/audio/speech` and edge proxy `https://automagik.si/api/alexandria/speech` (post-`automagik-si/automagik#2606`) both return live HTTP 200 with `X-Alex-Attribution: openbmb/VoxCPM2 (Apache-2.0)` in place of `"Built with Fish Audio"`, and `https://llm.automagik.si/v1/audio/speech` serves live HTTP 200 for both `alex-tts` and `alex-tts-voxcpm2`.
- **Strict quarantine preserved:** `fishaudio/drama-3` (`alex-tts-pt` / `alex-tts-en`) remains strictly quarantined inside `internal_only_roster` (`stage: internal_benchmark_only`, `sellable: false`, `public_api_enabled: false`) as an internal benchmark reference only — never emitted to public LiteLLM, pricing, or model cards.
- **92.7% fleet GPU cost reduction:** Serving on `1× NVIDIA GeForce RTX 3090 24GB` at `$0.2244/h` replaces the prior `$3.09/h` dual-pool TTS stack while improving double-blind voice quality.

---

## 3. Reproducible Ultimate Cloning Invocation

Install the `voxcpm` runtime in a CUDA-enabled Python environment and pin the exact Hugging Face commit SHA (`7936080b41163874f38610f46f438e2c0757f9fd`):

```bash
pip install "voxcpm" "huggingface_hub" "soundfile"
```

```python
import soundfile as sf
from huggingface_hub import snapshot_download
from voxcpm import VoxCPM

model_dir = snapshot_download(
    repo_id="openbmb/VoxCPM2",
    revision="7936080b41163874f38610f46f438e2c0757f9fd",
)

# Ultimate Cloning: disable external denoiser to preserve clean studio reference timbre
model = VoxCPM.from_pretrained(model_dir, load_denoiser=False)

ref_wav = "/path/to/consented_reference_16khz.wav"
ref_txt = "Exact verbatim transcript of the consented reference clip."

wav = model.generate(
    text="Olá! Este é o Alex falando em 48 kHz nativo sob licença Apache-2.0.",
    reference_wav_path=ref_wav,
    prompt_wav_path=ref_wav,
    prompt_text=ref_txt,
    cfg_value=2.0,
    inference_timesteps=10,
)

# Native AudioVAE V2 output: 48,000 Hz PCM_16 WAV
sf.write("out_48khz.wav", wav, 48000, subtype="PCM_16")
```

> **Voice provenance rule:** Always use consented raw human voice-actor reference recordings (`16 kHz` mono WAV) with verified commercial rights. Never clone from or train on synthetic Fish Audio outputs (see [`models/tts/README.md`](../README.md)).

---

## 4. Live Production Measurements (`2026-12-12`)

### A. Production GPU: `1× NVIDIA GeForce RTX 3090 24GB` (`Ampere SM86`)

| Metric | Measured Value | Notes |
|---|---:|---|
| **GPU Hardware & Cloud Rent** | `1× RTX 3090 24GB` (`$0.2244/h`) | `Ampere SM86` — **`92.7%`** fleet GPU cost cut vs prior `$3.09/h` dual-pool stack |
| **VRAM Footprint** | **`5.31 GiB`** (`5,437 MiB`, `~5.70 GB`) | Fits comfortably inside `24 GiB` with `>18 GiB` headroom |
| **Local RTF (`c=1`)** | **`0.472–0.480`** | `>2.0×` real-time (`~1.5–1.8 s` local wall time across `alex-ptbr`, `alex-en`, `alex-es`) |
| **Native Audio Format** | **`48,000 Hz` `PCM_16` WAV** | Verified RIFF header across all 3 live locales |

### B. Live 3-Locale WAN End-to-End Smoke Check (`POST https://automagik.si/api/alexandria/speech`)

Verified live returning `48,000 Hz` RIFF `PCM_16` WAV synthesized by live `openbmb/VoxCPM2`, with `X-Alex-Attribution: openbmb/VoxCPM2 (Apache-2.0)` live on both upstream `https://voice.automagik.si/v1/audio/speech` and edge proxy `https://automagik.si/api/alexandria/speech` (merged `automagik-si/automagik#2606`), and live HTTP 200 on `https://llm.automagik.si/v1/audio/speech` for both `alex-tts` and `alex-tts-voxcpm2`:

| Locale | Voice ID | HTTP Status | WAN Wall Time | Audio Duration | WAV Payload Size |
|---|---|---:|---:|---:|---:|
| **`en-US`** | `alex-en` | `200` | `2.45 s` | `4.64 s` | `445,484 B` |
| **`pt-BR`** | `alex-ptbr` | `200` | `2.89 s` | `4.48 s` | `430,124 B` |
| **`es-ES`** | `alex-es` | `200` | `2.96 s` | `5.12 s` | `491,564 B` |

### C. Double-Blind Pack #3 Reference: `1× NVIDIA RTX PRO 6000 96GB` (`Blackwell SM120`)

| Metric | Measured Value | Notes |
|---|---:|---|
| **VRAM Footprint** | **`6.18 GB`** | Measured on `1× RTX PRO 6000 96GB` (`SM120`) |
| **Local RTF (`c=1`)** | **`0.294`** (`3.4×` real-time) | Fast single-stream generation on Blackwell |
| **Double-Blind Pack #3 Quality** | **Unanimous `#1`** | Ranked `#1` over live `fishaudio/drama-3` in double-blind listening evaluation |
