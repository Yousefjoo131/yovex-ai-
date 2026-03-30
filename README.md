---
title: YOVEX AI
emoji: 🎙️
colorFrom: red
colorTo: gray
sdk: gradio
sdk_version: "4.36.0"
app_file: app.py
pinned: true
license: apache-2.0
suggested_hardware: "t4-small"
tags:
  - audio
  - voice-conversion
  - rvc
  - rvc-v2
  - music
  - hubert
  - demucs
  - faiss
  - voice-cloning
  - ai-music
  - zero-gpu
short_description: Studio-Grade RVC v2 Neural Voice Conversion by SEFOOKAA
models:
  - facebook/hubert-base-ls960
datasets: []
---

<div align="center">

```
██╗   ██╗ ██████╗ ██╗   ██╗███████╗██╗  ██╗     █████╗ ██╗
╚██╗ ██╔╝██╔═══██╗██║   ██║██╔════╝╚██╗██╔╝    ██╔══██╗██║
 ╚████╔╝ ██║   ██║██║   ██║█████╗   ╚███╔╝     ███████║██║
  ╚██╔╝  ██║   ██║╚██╗ ██╔╝██╔══╝   ██╔██╗     ██╔══██║██║
   ██║   ╚██████╔╝ ╚████╔╝ ███████╗██╔╝ ██╗    ██║  ██║██║
   ╚═╝    ╚═════╝   ╚═══╝  ╚══════╝╚═╝  ╚═╝    ╚═╝  ╚═╝╚═╝
                                                v2.0
```

**Studio-Grade RVC v2 Neural Voice Conversion Studio**

> *"Music is the soul's language; YOVEX AI is its evolution."*

[![HuggingFace Space](https://img.shields.io/badge/🤗-Open%20in%20Spaces-FF0000?style=for-the-badge)](https://huggingface.co/spaces/SEFOOKAA/YOVEX-AI)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-000000?style=for-the-badge&logo=python&logoColor=FF0000)](https://python.org)
[![Gradio 4.x](https://img.shields.io/badge/Gradio-4.x-000000?style=for-the-badge)](https://gradio.app)
[![Zero-GPU](https://img.shields.io/badge/Zero--GPU-Ready-FF0000?style=for-the-badge)](https://huggingface.co/docs/hub/spaces-zerogpu)
[![License](https://img.shields.io/badge/License-Apache%202.0-000000?style=for-the-badge)](LICENSE)

**Conceived & Designed by [SEFOOKAA](https://huggingface.co/SEFOOKAA)**  
*Redefining the DNA of Music.*

</div>

---

## 🔴 What is YOVEX AI?

**YOVEX AI** is a production-grade **RVC v2 (Retrieval-based Voice Conversion)** studio. It combines:

- The **Soul of Music** — emotional depth inspired by the richness of Spotify's universe
- The **Logic of Intelligence** — precise neural processing inspired by OpenAI-era AI systems

Built with a pure **Tech-Noir** aesthetic: deep matte black, glowing crimson, and a pipeline designed for speed, precision, and studio-grade output — even from low-quality input audio.

---

## ✨ Key Professional Features

### 01 — Neural Vocal Reconstruction
HuBERT (Facebook AI) extracts speaker-agnostic phonetic embeddings at layer 12. The RVC v2 generator then synthesises a completely new vocal based on the target speaker's voice model.

### 02 — 95%+ Timbre Matching
FAISS retrieval augmentation blends input content features with indexed target-speaker vectors at a configurable ratio (default 75%). Combined with WORLD Harvest StoneMask F0 refinement and sub-semitone pitch calibration, this achieves industry-level voice similarity.

### 03 — Studio-Grade Isolation
Demucs `htdemucs_ft` surgically separates vocals from drums, bass, and instrumentation. Converted vocals are then mixed back at 44.1 kHz stereo with ITU-R BS.1770-4 loudness normalisation and a soft-limiter for true studio output levels (-14 LUFS streaming standard).

---

## 🚀 Full Pipeline Architecture

```
INPUT AUDIO  (any format, any quality)
    │
    ▼
┌────────────────────────────────────────────────┐
│  STAGE 0 — INPUT PRE-PROCESSING               │
│  HPF (80 Hz) → noisereduce → -23 LUFS norm   │
└────────────────────────────────────────────────┘
    │
    ▼
┌────────────────────────────────────────────────┐
│  STAGE 1 — VOCAL ISOLATION                    │
│  Demucs htdemucs_ft  (4-stem)                 │
│  → vocals.wav  +  accompaniment.wav            │
└────────────────────────────────────────────────┘
    │ vocals.wav
    ▼
┌────────────────────────────────────────────────┐
│  STAGE 2 — CONTENT ENCODING                   │
│  HuBERT Base @ Layer 12  →  (T, 768) features │
│  Fallback: Log-Mel spectrogram  (T, 80)        │
└────────────────────────────────────────────────┘
    │
    ▼
┌────────────────────────────────────────────────┐
│  STAGE 3 — PITCH ESTIMATION                   │
│  WORLD Harvest + StoneMask refinement          │
│  Sub-semitone calibration — voiced frames only │
└────────────────────────────────────────────────┘
    │ features + F0
    ▼
┌────────────────────────────────────────────────┐
│  STAGE 4 — RETRIEVAL AUGMENTATION             │
│  FAISS top-8 → blend @ 0.75 ratio             │
│  Achieves 95%+ timbre similarity               │
└────────────────────────────────────────────────┘
    │
    ▼
┌────────────────────────────────────────────────┐
│  STAGE 5 — RVC v2 SYNTHESIS  (chunked)        │
│  NSF-HiFiGAN generator @ 40 kHz               │
│  30 s windows + 2.5 s cross-fade — OOM safe   │
│  fp16 on GPU — halves VRAM usage               │
└────────────────────────────────────────────────┘
    │
    ▼
┌────────────────────────────────────────────────┐
│  STAGE 6 — STUDIO POST-PROCESSING             │
│  Tanh soft-limiter → -14 LUFS (streaming std) │
└────────────────────────────────────────────────┘
    │
    ▼
┌────────────────────────────────────────────────┐
│  STAGE 7 — MIX-BACK  (optional)              │
│  Converted vocals + accompaniment @ 44.1 kHz   │
│  True-peak limiter — no clipping               │
└────────────────────────────────────────────────┘
    │
    ▼
OUTPUT  ✅  Studio-Grade 44.1 kHz WAV
```

---

## 🛠️ How to Use

### Step 1 — Source Audio
Upload any audio file (`.wav`, `.mp3`, `.flac`, `.ogg`, `.m4a`). Low-quality input is handled automatically by the noise removal and normalisation pre-processing chain.

### Step 2 — RVC Model
Upload your trained RVC v2 `.pth` model file. Community models are available at:
- [weights.gg](https://weights.gg)
- [huggingface.co](https://huggingface.co/models?search=rvc)
- RVC Discord servers

### Step 3 — FAISS Index (Optional but Recommended)
Upload the `.index` file paired with your model. This activates Retrieval Augmentation — the core of 95%+ voice similarity. Without it, timbre matching relies on features alone.

### Step 4 — Configure

| Parameter | Range | Default | Effect |
|---|---|---|---|
| **Pitch Shift** | -24 to +24 st | 0 | Transpose pitch. Use +12 for M→F, -12 for F→M |
| **Retrieval Ratio** | 0.0 – 1.0 | 0.75 | Voice similarity. Higher = closer to target voice |
| **Speaker ID** | 0 – 40 | 0 | Multi-speaker model index |
| **F0 Method** | harvest / pyin | harvest | WORLD Harvest = best quality. pyin = fastest |
| **Isolate Vocals** | On/Off | On | Separate vocals before converting |
| **Remove Noise** | On/Off | On | Spectral noise gate on input |
| **Mix with Track** | On/Off | On | Blend output vocals with original accompaniment |

### Step 5 — Convert
Click **CONVERT — ENGAGE**. The animated overlay displays real-time status updates:
- *"Analyzing Sound DNA ..."*
- *"Mapping Neural Pathways ..."*
- *"Sefookaa's Logic at Work ..."*

---

## 💻 Local Development Guide

### Prerequisites
- Python 3.10 or 3.11
- `git`, `pip`, `ffmpeg` installed
- (Optional) NVIDIA GPU with CUDA 11.8+ for hardware acceleration

### 1. Clone the Repository
```bash
git clone https://huggingface.co/spaces/SEFOOKAA/YOVEX-AI
cd YOVEX-AI
```

### 2. Create a Virtual Environment
```bash
# Linux / macOS
python -m venv .venv
source .venv/bin/activate

# Windows (PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install System Dependencies

**Ubuntu / Debian:**
```bash
sudo apt-get update
sudo apt-get install -y \
  ffmpeg libsndfile1 libsndfile1-dev \
  libasound2-dev libflac-dev \
  gcc g++ make
```

**macOS (Homebrew):**
```bash
brew install ffmpeg libsndfile
```

**Windows:**
- Install [FFmpeg](https://ffmpeg.org/download.html) and add to PATH
- Install [Visual C++ Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/) (for pyworld)

### 4. Install Python Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

> **Note on pyworld:** If compilation fails on Windows, use a pre-built wheel:
> ```bash
> pip install pyworld --only-binary=:all:
> ```

### 5. Download HuBERT Weights (Optional — auto-downloads on first run)
```bash
mkdir -p models
# HuBERT Base (~360 MB)
wget -P models/ \
  https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/main/hubert_base.pt
```

### 6. Set Environment Variables
```bash
# Linux / macOS
export HUBERT_PATH=models/hubert_base.pt
export PORT=7860

# Windows PowerShell
$env:HUBERT_PATH = "models\hubert_base.pt"
$env:PORT = "7860"
```

Or create a `.env` file in the project root:
```dotenv
HUBERT_PATH=models/hubert_base.pt
PORT=7860
```

### 7. Launch
```bash
python app.py
```

Open your browser at: **http://localhost:7860**

### 8. Docker (Optional)
```dockerfile
FROM python:3.10-slim
RUN apt-get update && apt-get install -y ffmpeg libsndfile1 gcc g++ make
WORKDIR /app
COPY . .
RUN pip install -r requirements.txt
EXPOSE 7860
CMD ["python", "app.py"]
```

```bash
docker build -t yovex-ai .
docker run -p 7860:7860 yovex-ai
```

---

## 📁 Repository Structure

```
YOVEX-AI/
├── app.py              # Main application — full pipeline + Gradio UI
├── custom.css          # Tech-Noir UI theme (Black × Crimson)
├── requirements.txt    # Python dependencies (fully annotated)
├── packages.txt        # System apt packages (ffmpeg, libsndfile1, etc.)
├── README.md           # This file
└── models/             # Local model cache directory
    └── hubert_base.pt  # HuBERT weights (download separately)
```

---

## ⚙️ Environment Variables

| Variable | Default | Description |
|---|---|---|
| `HUBERT_PATH` | `models/hubert_base.pt` | Path to local HuBERT checkpoint |
| `PORT` | `7860` | Gradio server port |

Set in Hugging Face Space **Settings → Variables and Secrets**.

---

## 🏗️ Technical Specifications

| Property | Value |
|---|---|
| Framework | Gradio 4.x (Blocks API) |
| Inference engine | PyTorch 2.1+ |
| CUDA support | 11.8 / 12.1 / 12.4 |
| Precision | fp32 (CPU) / fp16 (GPU) |
| Inference style | Chunked 30 s windows |
| Audio sample rate | 16 kHz (features) / 40 kHz (synthesis) / 44.1 kHz (output) |
| F0 estimator | WORLD Harvest + StoneMask |
| Feature encoder | HuBERT Base (768-dim, layer 12) |
| Retrieval | FAISS IVF / HNSW |
| Noise removal | noisereduce (spectral subtraction) |
| Loudness target | -14 LUFS (streaming standard) |
| Memory safety | Lazy loading + GC between every stage |

---

## ⚠️ Usage Notice

1. **Models not included** — upload your own trained `.pth` file.
2. Voice conversion of real individuals **without their consent** may violate privacy laws in your jurisdiction. Use responsibly.
3. This tool is intended for **creative, research, and educational** purposes.
4. The HuBERT model (~360 MB) and Demucs model (~700 MB) download automatically on first use and are cached for subsequent runs.

---

## 📜 Credits & License

```
╔══════════════════════════════════════════════════════════╗
║                    YOVEX AI  v2.0                        ║
║                                                          ║
║  Application Design & Architecture:  SEFOOKAA            ║
║  "Redefining the DNA of Music."                          ║
╠══════════════════════════════════════════════════════════╣
║  Powered by open research & open-source software:        ║
║                                                          ║
║  RVC v2        — RVC-Project contributors (MIT)          ║
║  HuBERT        — Facebook AI Research (MIT)              ║
║  Demucs        — Facebook AI Research (MIT)              ║
║  FAISS         — Facebook AI Research (MIT)              ║
║  WORLD Vocoder — Masanori Morise (BSD-2-Clause)          ║
║  noisereduce   — Tim Sainburg (MIT)                      ║
║  pyloudnorm    — Christian Steinmetz (MIT)               ║
║  Gradio        — Hugging Face (Apache 2.0)               ║
║  PyTorch       — Meta AI (BSD-3-Clause)                  ║
╚══════════════════════════════════════════════════════════╝
```

**License:** Apache 2.0 — see [LICENSE](LICENSE)

---

<div align="center">

**YOVEX AI** — *Where Voice Becomes Art*

Made with `#FF0000` by **SEFOOKAA**

*"Music is the soul's language; YOVEX AI is its evolution."*

</div>
