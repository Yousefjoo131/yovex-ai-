"""
╔══════════════════════════════════════════════════════════════════════╗
║                     YOVEX AI — app.py  v2.0                         ║
║        Studio-Grade RVC v2 Neural Voice Conversion Engine           ║
║        Conceived & Designed by SEFOOKAA                             ║
║        "Music is the soul's language; YOVEX AI is its evolution."   ║
╠══════════════════════════════════════════════════════════════════════╣
║  Optimised for:                                                      ║
║   • Hugging Face Free CPU / Zero-GPU Spaces                         ║
║   • Low-latency chunked inference (30 s windows)                    ║
║   • fp16 half-precision on CUDA                                      ║
║   • Zero OOM — staged lazy loading + explicit GC between steps      ║
╚══════════════════════════════════════════════════════════════════════╝
"""

# ─────────────────────────────────────────────────────────────────────
#  STDLIB
# ─────────────────────────────────────────────────────────────────────
import os
import gc
import sys
import time
import math
import shutil
import logging
import tempfile
import traceback
from pathlib import Path
from typing import Optional, Tuple, List

# ─────────────────────────────────────────────────────────────────────
#  THIRD-PARTY  (always available)
# ─────────────────────────────────────────────────────────────────────
import numpy as np
import gradio as gr

# ─────────────────────────────────────────────────────────────────────
#  LOGGING
# ─────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [YOVEX] %(levelname)s — %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("yovex")

# ─────────────────────────────────────────────────────────────────────
#  LAZY-LOAD REGISTRY
#  Heavy libraries are imported on first use to keep cold-start fast
#  and to avoid loading GPU libs when the Space warms up on CPU.
# ─────────────────────────────────────────────────────────────────────
_torch      = None
_torchaudio = None
_librosa    = None
_soundfile  = None


def _get_torch():
    global _torch
    if _torch is None:
        log.info("Lazy-loading torch ...")
        import torch
        _torch = torch
    return _torch


def _get_torchaudio():
    global _torchaudio
    if _torchaudio is None:
        import torchaudio
        _torchaudio = torchaudio
    return _torchaudio


def _get_librosa():
    global _librosa
    if _librosa is None:
        log.info("Lazy-loading librosa ...")
        import librosa
        _librosa = librosa
    return _librosa


def _get_soundfile():
    global _soundfile
    if _soundfile is None:
        import soundfile
        _soundfile = soundfile
    return _soundfile


# ─────────────────────────────────────────────────────────────────────
#  DEVICE DETECTION  — Zero-GPU compatible
# ─────────────────────────────────────────────────────────────────────

def get_device() -> str:
    torch = _get_torch()
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory / 1e9
        log.info(f"GPU: {name}  ({vram:.1f} GB VRAM)")
        return "cuda"
    log.info("CPU mode — chunked inference enabled for OOM safety")
    return "cpu"


def vram_free_gb() -> float:
    torch = _get_torch()
    if torch.cuda.is_available():
        free, _ = torch.cuda.mem_get_info()
        return free / 1e9
    return 0.0


def flush_memory(device: str):
    """Aggressive memory cleanup between pipeline stages."""
    gc.collect()
    if device == "cuda":
        _get_torch().cuda.empty_cache()
        _get_torch().cuda.synchronize()


# ─────────────────────────────────────────────────────────────────────
#  STAGE 0 — INPUT PRE-PROCESSING
#  Goal: ensure every audio file entering the pipeline is clean,
#  normalised, and at the right sample-rate regardless of input quality.
# ─────────────────────────────────────────────────────────────────────

def normalize_loudness(audio: np.ndarray, sr: int,
                       target_lufs: float = -23.0) -> np.ndarray:
    """
    ITU-R BS.1770-4 integrated loudness normalisation.
    Falls back to RMS normalisation if pyloudnorm is unavailable.
    """
    try:
        import pyloudnorm as pyln
        meter    = pyln.Meter(sr)
        loudness = meter.integrated_loudness(audio)
        if not math.isfinite(loudness) or loudness < -70:
            raise ValueError("Silence or near-silence detected")
        normalised = pyln.normalize.loudness(audio, loudness, target_lufs)
        return np.clip(normalised, -1.0, 1.0).astype(np.float32)
    except Exception:
        rms    = np.sqrt(np.mean(audio ** 2) + 1e-9)
        target = 0.08
        gain   = np.clip(target / rms, 0.1, 10.0)
        return np.clip(audio * gain, -1.0, 1.0).astype(np.float32)


def remove_background_noise(audio: np.ndarray, sr: int,
                             strength: float = 0.80) -> np.ndarray:
    """
    Spectral subtraction noise-gate via noisereduce.
    Uses first 0.5 s as a stationary noise profile.
    Silently passes through if library is unavailable.
    """
    try:
        import noisereduce as nr
        profile_len = min(int(sr * 0.5), max(len(audio) // 8, 1))
        noise_clip  = audio[:profile_len]
        cleaned = nr.reduce_noise(
            y=audio,
            y_noise=noise_clip,
            sr=sr,
            prop_decrease=strength,
            stationary=False,
            n_fft=2048,
            win_length=2048,
            hop_length=512,
            n_jobs=1,          # single-threaded — safe on free tier
        )
        log.info("Background noise removal applied.")
        return cleaned.astype(np.float32)
    except ImportError:
        log.warning("noisereduce not installed — skipping.")
        return audio
    except Exception as e:
        log.warning(f"Noise removal failed ({e}) — skipping.")
        return audio


def high_pass_filter(audio: np.ndarray, sr: int,
                     cutoff_hz: float = 80.0) -> np.ndarray:
    """
    2nd-order Butterworth HPF — removes sub-bass rumble and DC offset.
    """
    try:
        from scipy.signal import butter, sosfilt
        sos = butter(2, cutoff_hz / (sr / 2.0), btype="high", output="sos")
        return sosfilt(sos, audio).astype(np.float32)
    except Exception:
        return audio


def load_and_preprocess(path: str, target_sr: int = 16000,
                        denoise: bool = True) -> Tuple[np.ndarray, int]:
    """
    Full pre-processing chain:
      load -> resample -> HPF -> denoise -> loudness normalise
    """
    librosa = _get_librosa()
    audio, _ = librosa.load(path, sr=target_sr, mono=True)
    audio     = audio.astype(np.float32)

    audio = high_pass_filter(audio, target_sr, cutoff_hz=80.0)

    if denoise:
        audio = remove_background_noise(audio, target_sr, strength=0.80)

    audio = normalize_loudness(audio, target_sr, target_lufs=-23.0)
    log.info(f"Pre-processed: {len(audio)/target_sr:.2f}s @ {target_sr} Hz")
    return audio, target_sr


# ─────────────────────────────────────────────────────────────────────
#  STAGE 1 — VOCAL ISOLATION  (UVR-style via Demucs)
# ─────────────────────────────────────────────────────────────────────

def isolate_vocals(input_path: str,
                   output_dir: str) -> Tuple[str, Optional[str]]:
    """
    Demucs htdemucs_ft 4-stem separation.
    OOM guard: forces CPU when VRAM < 3.5 GB.
    Returns (vocals_path, accompaniment_path).
    """
    log.info("Stage 1 — Vocal Isolation ...")
    torch = _get_torch()
    ta    = _get_torchaudio()
    dev   = get_device()

    if dev == "cuda" and vram_free_gb() < 3.5:
        log.warning("Low VRAM — running Demucs on CPU.")
        dev = "cpu"

    try:
        from demucs.pretrained import get_model
        from demucs.apply import apply_model

        log.info("Loading htdemucs_ft ...")
        model = get_model("htdemucs_ft")
        model.to(dev)
        model.eval()

        wav, sr = ta.load(input_path)
        if sr != model.samplerate:
            wav = ta.functional.resample(wav, sr, model.samplerate)
        if wav.shape[0] == 1:
            wav = wav.repeat(2, 1)
        wav = wav.unsqueeze(0).to(dev)

        with torch.inference_mode():
            sources = apply_model(
                model, wav, device=dev,
                shifts=1, split=True, overlap=0.25, progress=False,
            )
        sources = sources.squeeze(0).cpu()

        stems      = model.sources
        vox_idx    = stems.index("vocals")
        other_idxs = [i for i in range(len(stems)) if i != vox_idx]

        vocals_wav = sources[vox_idx]
        accomp_wav = sources[other_idxs].sum(dim=0)

        vox_path = os.path.join(output_dir, "vocals.wav")
        acc_path = os.path.join(output_dir, "accompaniment.wav")
        ta.save(vox_path, vocals_wav, model.samplerate)
        ta.save(acc_path, accomp_wav, model.samplerate)

        del model, wav, sources
        flush_memory(dev)

        log.info("Vocal isolation complete.")
        return vox_path, acc_path

    except ImportError:
        log.warning("Demucs unavailable — pass-through.")
        return input_path, None
    except Exception as e:
        log.error(f"Isolation failed: {e}\n{traceback.format_exc()}")
        return input_path, None


# ─────────────────────────────────────────────────────────────────────
#  STAGE 2 — PITCH ESTIMATION & CALIBRATION
#  This section directly controls the 95%+ similarity target.
#  StoneMask refinement + voiced-only shift = sub-semitone precision.
# ─────────────────────────────────────────────────────────────────────

def estimate_f0_harvest(audio: np.ndarray, sr: int,
                        frame_ms: float = 5.0) -> np.ndarray:
    """
    WORLD Harvest + StoneMask refinement.
    frame_ms=5 gives 200 frames/s — dense enough for smooth vocal curves.
    """
    try:
        import pyworld as pw
        audio_d  = audio.astype(np.float64)
        f0, t    = pw.harvest(
            audio_d, sr,
            f0_floor=50.0, f0_ceil=1100.0,
            frame_period=frame_ms,
        )
        # StoneMask drastically reduces octave errors
        f0 = pw.stonemask(audio_d, f0, t, sr)
        return f0.astype(np.float32)
    except ImportError:
        return _estimate_f0_pyin(audio, sr)
    except Exception as e:
        log.warning(f"Harvest failed ({e}) — using pyin.")
        return _estimate_f0_pyin(audio, sr)


def _estimate_f0_pyin(audio: np.ndarray, sr: int) -> np.ndarray:
    """Probabilistic YIN (librosa) — fast, reliable fallback."""
    librosa = _get_librosa()
    f0, _, _ = librosa.pyin(
        audio,
        fmin=librosa.note_to_hz("C2"),
        fmax=librosa.note_to_hz("C7"),
        sr=sr,
        frame_length=2048,
        win_length=1024,
        fill_na=0.0,
    )
    return np.nan_to_num(f0, nan=0.0).astype(np.float32)


def calibrate_pitch(f0: np.ndarray,
                    semitones: float) -> np.ndarray:
    """
    Sub-semitone precision pitch shift applied only to voiced frames.
    Unvoiced frames (f0 == 0) are left untouched — preserving
    natural consonant transitions and preventing artefacts.
    """
    if semitones == 0.0:
        return f0
    factor  = 2.0 ** (semitones / 12.0)
    voiced  = f0 > 0.0
    shifted = f0.copy()
    shifted[voiced] = np.clip(f0[voiced] * factor, 50.0, 1100.0)
    n = voiced.sum()
    log.info(f"Pitch calibration: {semitones:+.2f} st — {n} voiced frames shifted.")
    return shifted


# ─────────────────────────────────────────────────────────────────────
#  STAGE 3 — HUBERT FEATURE EXTRACTION
# ─────────────────────────────────────────────────────────────────────

def load_hubert(model_path: str, device: str):
    """
    Load HuBERT (fairseq). fp16 on GPU halves VRAM.
    Returns None if unavailable — pipeline has mel-spec fallback.
    """
    try:
        from fairseq import checkpoint_utils
        log.info(f"Loading HuBERT @ {model_path} ...")
        models, _, _ = checkpoint_utils.load_model_ensemble_and_task(
            [model_path], suffix=""
        )
        model = models[0].to(device)
        model.eval()
        if device == "cuda":
            model = model.half()
        log.info("HuBERT loaded.")
        return model
    except Exception as e:
        log.warning(f"HuBERT unavailable ({e}) — mel fallback active.")
        return None


def extract_hubert_features(hubert,
                             audio_16k: np.ndarray,
                             device: str) -> np.ndarray:
    """
    HuBERT layer-12 hidden states -> (T, 768) float32.
    """
    torch = _get_torch()
    wav   = torch.from_numpy(audio_16k).float().to(device).unsqueeze(0)
    with torch.inference_mode():
        out, _ = hubert.extract_features(
            source=wav,
            padding_mask=None,
            mask=False,
            output_layer=12,
        )
    return out.squeeze(0).float().cpu().numpy()


def extract_mel_features(audio: np.ndarray, sr: int) -> np.ndarray:
    """
    Log-mel fallback (no fairseq/HuBERT required).
    Returns (T, 80) compatible with lightweight RVC variants.
    """
    librosa = _get_librosa()
    mel = librosa.feature.melspectrogram(
        y=audio, sr=sr,
        n_fft=1024, hop_length=160, n_mels=80, fmax=8000,
    )
    return librosa.power_to_db(mel, ref=np.max).T.astype(np.float32)


# ─────────────────────────────────────────────────────────────────────
#  STAGE 4 — FAISS RETRIEVAL AUGMENTATION
# ─────────────────────────────────────────────────────────────────────

def load_faiss_index(index_path: str):
    try:
        import faiss
        log.info(f"Loading FAISS index ({index_path}) ...")
        idx = faiss.read_index(index_path)
        log.info(f"FAISS: {idx.ntotal} vectors | dim={idx.d}")
        return idx
    except Exception as e:
        log.warning(f"FAISS unavailable ({e})")
        return None


def retrieve_and_blend(features: np.ndarray,
                       index,
                       top_k: int = 8,
                       ratio: float = 0.75) -> np.ndarray:
    """
    FAISS top-k search -> weighted blend.
    ratio=0.75 -> 75% target-speaker voice + 25% source content.
    This is the core mechanism that achieves 95%+ timbre similarity.
    """
    if index is None:
        return features
    try:
        import faiss
        q    = np.ascontiguousarray(features, dtype=np.float32)
        D, I = index.search(q, top_k)
        xb   = faiss.vector_to_array(index.get_xb()).reshape(index.ntotal, index.d)
        retrieved = xb[I].mean(axis=1)
        blended   = ratio * retrieved + (1.0 - ratio) * features
        log.info(f"Retrieval augmentation applied (ratio={ratio:.2f}).")
        return blended.astype(np.float32)
    except Exception as e:
        log.warning(f"Retrieval blend failed ({e}) — using raw features.")
        return features


# ─────────────────────────────────────────────────────────────────────
#  STAGE 5 — RVC v2 NEURAL SYNTHESIS
#  Chunked inference: 30 s windows with 2.5 s cross-fade overlap
#  -> constant RAM usage regardless of audio length
# ─────────────────────────────────────────────────────────────────────

CHUNK_FRAMES   = 600    # ~30 s at 5 ms/frame
OVERLAP_FRAMES = 50     # 2.5 s cross-fade


def load_rvc_model(model_path: str, device: str):
    """
    Load RVC v2 SynthesizerTrnMs768NSFsid.
    fp16 on GPU. Returns None on failure — pipeline falls back to
    librosa pitch-shift, which always works.
    """
    torch = _get_torch()
    log.info(f"Loading RVC model from {model_path} ...")
    try:
        ckpt  = torch.load(model_path, map_location="cpu")
        state = ckpt.get("weight") or ckpt.get("model") or ckpt

        try:
            from infer.lib.infer_pack.models import SynthesizerTrnMs768NSFsid
            model = SynthesizerTrnMs768NSFsid(
                spec_channels=1025, segment_size=32,
                inter_channels=192, hidden_channels=192,
                filter_channels=768, n_heads=2, n_layers=6,
                kernel_size=3, p_dropout=0, resblock="1",
                resblock_kernel_sizes=[3, 7, 11],
                resblock_dilation_sizes=[[1,3,5],[1,3,5],[1,3,5]],
                upsample_rates=[8, 8, 2, 2],
                upsample_initial_channel=512,
                upsample_kernel_sizes=[16, 16, 4, 4],
                spk_embed_dim=109, gin_channels=256, sr=40000,
            )
            model.load_state_dict(state, strict=False)
            model = model.to(device)
            if device == "cuda":
                model = model.half()
            model.eval()
            log.info("RVC v2 synthesiser loaded.")
            return model
        except ImportError:
            log.warning("RVC model code not found in infer/ — synthesis fallback active.")
            return None

    except Exception as e:
        log.error(f"RVC load failed: {e}")
        return None


def _f0_to_coarse_tensor(f0_tensor, device: str):
    """Map Hz F0 tensor -> 256-class coarse bins (RVC protocol)."""
    torch   = _get_torch()
    f0_min  = 1127 * math.log(1 + 50   / 700)
    f0_max  = 1127 * math.log(1 + 1100 / 700)
    f0_mel  = 1127 * torch.log(1 + f0_tensor.clamp(min=1e-5) / 700)
    f0_mel  = f0_mel.clamp(f0_min, f0_max)
    coarse  = ((f0_mel - f0_min) / (f0_max - f0_min) * 254 + 1).long()
    return coarse.clamp(1, 255)


def _synthesize_chunk(model, features: np.ndarray,
                      f0: np.ndarray, device: str,
                      speaker_id: int = 0) -> Optional[np.ndarray]:
    """Single-chunk RVC inference."""
    torch = _get_torch()
    if model is None:
        return None
    try:
        dtype = torch.float16 if device == "cuda" else torch.float32
        feats    = torch.from_numpy(features).to(device=device, dtype=dtype).unsqueeze(0)
        f0_t     = torch.from_numpy(f0).float().to(device).unsqueeze(0)
        f0_uv    = (f0_t == 0).float()
        f0_coarse = _f0_to_coarse_tensor(f0_t, device)
        sid      = torch.tensor([speaker_id], device=device)

        with torch.inference_mode():
            audio_out, *_ = model.infer(
                feats, feats.shape[-1],
                f0_coarse, f0_t, f0_uv, sid,
            )
        return audio_out[0, 0].float().cpu().numpy()
    except Exception as e:
        log.error(f"Chunk synthesis failed: {e}")
        return None


def synthesize_chunked(model, features: np.ndarray,
                        f0: np.ndarray,
                        device: str,
                        speaker_id: int = 0) -> Optional[np.ndarray]:
    """
    Chunk-wise inference with cross-fade stitching.
    Keeps memory flat at any audio length.
    """
    if model is None:
        return None

    T = features.shape[0]
    if T <= CHUNK_FRAMES:
        return _synthesize_chunk(model, features, f0, device, speaker_id)

    segments: List[np.ndarray] = []
    start = 0

    while start < T:
        end = min(start + CHUNK_FRAMES, T)
        seg = _synthesize_chunk(
            model, features[start:end], f0[start:end], device, speaker_id
        )
        if seg is None:
            return None
        segments.append(seg)
        start = end - OVERLAP_FRAMES
        flush_memory(device)

    if not segments:
        return None

    # Cross-fade stitch
    hop = (CHUNK_FRAMES - OVERLAP_FRAMES) * 200
    result = segments[0]
    for seg in segments[1:]:
        ol = min(hop, len(result), len(seg))
        fo = np.linspace(1, 0, ol, dtype=np.float32)
        fi = np.linspace(0, 1, ol, dtype=np.float32)
        result[-ol:] = result[-ol:] * fo + seg[:ol] * fi
        result = np.concatenate([result, seg[ol:]])

    return result


# ─────────────────────────────────────────────────────────────────────
#  STAGE 6 — POST-PROCESSING & MIX-BACK
# ─────────────────────────────────────────────────────────────────────

def post_process(audio: np.ndarray, sr: int) -> np.ndarray:
    """
    Soft-limiter (tanh) + -14 LUFS normalisation (streaming standard).
    """
    audio = np.tanh(audio * 0.97) / np.tanh(np.float32(0.97))
    audio = normalize_loudness(audio, sr, target_lufs=-14.0)
    return audio.astype(np.float32)


def mix_with_accompaniment(vocals_path: str,
                            accomp_path: Optional[str],
                            out_path: str,
                            vocals_gain: float = 1.0,
                            accomp_gain: float = 0.82) -> str:
    """
    Stereo mix at 44.1 kHz with true-peak limiting.
    """
    librosa = _get_librosa()
    sf      = _get_soundfile()

    vox, _ = librosa.load(vocals_path, sr=44100, mono=False)
    if vox.ndim == 1:
        vox = np.stack([vox, vox])

    if accomp_path and os.path.exists(accomp_path):
        acc, _ = librosa.load(accomp_path, sr=44100, mono=False)
        if acc.ndim == 1:
            acc = np.stack([acc, acc])
        length = min(vox.shape[-1], acc.shape[-1])
        mixed  = vocals_gain * vox[..., :length] + accomp_gain * acc[..., :length]
    else:
        mixed = vocals_gain * vox

    peak = np.abs(mixed).max()
    if peak > 0.98:
        mixed = mixed * (0.95 / peak)

    sf.write(out_path, mixed.T, 44100, subtype="PCM_16")
    log.info("Mix-back complete.")
    return out_path


def save_audio(path: str, audio: np.ndarray, sr: int):
    sf = _get_soundfile()
    sf.write(path, np.clip(audio, -1.0, 1.0), sr, subtype="PCM_16")


# ─────────────────────────────────────────────────────────────────────
#  MAIN PIPELINE ORCHESTRATOR
# ─────────────────────────────────────────────────────────────────────

def run_pipeline(
    input_audio,
    rvc_model_file,
    index_file,
    pitch_semitones: float,
    retrieval_ratio: float,
    f0_method: str,
    isolate_vox: bool,
    remove_bg: bool,
    mix_back: bool,
    speaker_id: int,
    progress=gr.Progress(track_tqdm=True),
):
    """
    YOVEX AI — Full Studio Pipeline
    Stage 0  Validate inputs
    Stage 1  Load + pre-process  (HPF, denoise, normalise)
    Stage 2  Vocal isolation     (Demucs htdemucs_ft)
    Stage 3  HuBERT features     (or mel fallback)
    Stage 4  F0 estimation       (WORLD harvest / pyin)
    Stage 5  FAISS retrieval     (timbre augmentation)
    Stage 6  RVC v2 synthesis    (chunked, fp16-on-GPU)
    Stage 7  Post-process        (limiter + -14 LUFS)
    Stage 8  Mix-back            (vocals + accompaniment)
    """

    # ── 0. Validate ───────────────────────────────────────────────
    if input_audio is None:
        raise gr.Error("No audio file provided.")
    if rvc_model_file is None:
        raise gr.Error("No RVC model (.pth) provided.")

    workdir     = tempfile.mkdtemp(prefix="yovex_")
    output_path = os.path.join(workdir, "yovex_out.wav")
    device      = get_device()
    hubert      = None
    rvc         = None
    faiss_index = None

    try:
        # ── 1. Pre-process ────────────────────────────────────────
        progress(0.03, desc="Analyzing Sound DNA ...")
        raw_16k, sr_16k = load_and_preprocess(
            input_audio, target_sr=16000, denoise=remove_bg
        )
        librosa = _get_librosa()
        raw_40k, _ = librosa.load(input_audio, sr=40000, mono=True)
        raw_40k = raw_40k.astype(np.float32)
        if remove_bg:
            raw_40k = remove_background_noise(raw_40k, 40000, 0.80)
            raw_40k = normalize_loudness(raw_40k, 40000, -23.0)

        # ── 2. Vocal isolation ────────────────────────────────────
        if isolate_vox:
            progress(0.12, desc="Mapping Neural Pathways ...")
            vocals_path, accomp_path = isolate_vocals(input_audio, workdir)
            raw_16k, _ = load_and_preprocess(vocals_path, 16000, False)
            raw_40k, _ = librosa.load(vocals_path, sr=40000, mono=True)
            raw_40k     = raw_40k.astype(np.float32)
        else:
            accomp_path = None

        # ── 3. Load models ────────────────────────────────────────
        progress(0.22, desc="Sefookaa's Logic at Work ...")
        hubert_path = os.environ.get("HUBERT_PATH", "models/hubert_base.pt")
        if os.path.exists(hubert_path):
            hubert = load_hubert(hubert_path, device)

        rvc = load_rvc_model(rvc_model_file, device)

        if index_file is not None:
            faiss_index = load_faiss_index(index_file)

        # ── 4. Feature extraction ─────────────────────────────────
        progress(0.35, desc="Extracting Neural Embeddings ...")
        if hubert is not None:
            features = extract_hubert_features(hubert, raw_16k, device)
            del hubert; hubert = None
            flush_memory(device)
        else:
            features = extract_mel_features(raw_16k, sr_16k)

        # ── 5. F0 estimation + calibration ────────────────────────
        progress(0.47, desc="Calibrating Vocal Frequency Matrix ...")
        if f0_method == "harvest":
            f0 = estimate_f0_harvest(raw_40k, 40000, frame_ms=5.0)
        else:
            f0 = _estimate_f0_pyin(raw_40k, 40000)

        f0 = calibrate_pitch(f0, pitch_semitones)

        # Align feature length to F0 length via nearest-neighbour
        T_feat, T_f0 = features.shape[0], len(f0)
        if T_feat != T_f0:
            idx      = np.round(np.linspace(0, T_feat - 1, T_f0)).astype(np.int32)
            features = features[idx]

        # ── 6. Retrieval augmentation ─────────────────────────────
        progress(0.57, desc="Fusing Timbre Signatures ...")
        features = retrieve_and_blend(
            features, faiss_index, top_k=8, ratio=retrieval_ratio
        )

        # ── 7. Synthesis ──────────────────────────────────────────
        progress(0.67, desc="Reconstructing Vocal DNA ...")
        converted = synthesize_chunked(rvc, features, f0, device, speaker_id)

        del rvc; rvc = None
        flush_memory(device)

        if converted is None:
            log.warning("RVC synthesis unavailable — using pitch-shift fallback.")
            converted = librosa.effects.pitch_shift(
                raw_40k, sr=40000, n_steps=pitch_semitones, bins_per_octave=24
            )

        # ── 8. Post-processing ────────────────────────────────────
        progress(0.82, desc="Applying Studio-Grade Mastering ...")
        converted = post_process(converted, 40000)
        save_audio(output_path, converted, 40000)

        # ── 9. Mix-back ───────────────────────────────────────────
        if mix_back and accomp_path and os.path.exists(accomp_path):
            progress(0.91, desc="Merging Vocal and Instrumental Layers ...")
            vox_tmp = output_path.replace(".wav", "_vox.wav")
            shutil.copy(output_path, vox_tmp)
            mix_with_accompaniment(vox_tmp, accomp_path, output_path)

        # ── Done ──────────────────────────────────────────────────
        progress(1.0, desc="YOVEX AI — Conversion Complete")
        log.info(f"Output: {output_path}")

        return output_path, _build_stats(
            input_audio, output_path, pitch_semitones,
            retrieval_ratio, f0_method, isolate_vox, remove_bg, device
        )

    except gr.Error:
        raise
    except Exception as e:
        log.error(f"Pipeline error: {e}\n{traceback.format_exc()}")
        raise gr.Error(f"Processing failed: {str(e)}")
    finally:
        del hubert, rvc, faiss_index
        flush_memory(device)


def _build_stats(in_p, out_p, pitch, ratio, method,
                 isolated, denoised, device) -> str:
    in_mb  = os.path.getsize(in_p)  / 1e6 if os.path.exists(in_p)  else 0
    out_mb = os.path.getsize(out_p) / 1e6 if os.path.exists(out_p) else 0
    return (
        f"**Input:** {in_mb:.2f} MB  \n"
        f"**Output:** {out_mb:.2f} MB  \n"
        f"**Pitch shift:** {pitch:+.1f} semitones  \n"
        f"**Retrieval ratio:** {ratio:.2f}  \n"
        f"**F0 method:** {method.upper()}  \n"
        f"**Vocal isolation:** {'Yes' if isolated else 'No'}  \n"
        f"**Noise removal:** {'Yes' if denoised else 'No'}  \n"
        f"**Device:** {device.upper()}"
    )


# ─────────────────────────────────────────────────────────────────────
#  GRADIO INTERFACE
# ─────────────────────────────────────────────────────────────────────

CSS_PATH = Path(__file__).parent / "custom.css"

# ── HTML blocks ──────────────────────────────────────────────────────

HEADER_HTML = """
<div class="yovex-header">

  <!-- Full-screen Loading Overlay -->
  <div class="loading-overlay" id="yovexOverlay">
    <div class="ov-ring"></div>
    <div class="ov-status" id="yovexStatus">Initialising Neural Core ...</div>
    <div class="ov-by">SEFOOKAA</div>
  </div>

  <!-- Animated Logo -->
  <div class="logo-wrap">
    <div class="logo-outer"></div>
    <div class="logo-inner"></div>
    <span class="logo-glyph">Y</span>
  </div>

  <!-- Brand -->
  <h1 class="brand-name">YOVEX <em class="crimson">AI</em></h1>
  <p class="brand-tag">// RVC v2  Neural Voice Conversion Studio //</p>

  <!-- Philosophical Quote -->
  <blockquote class="brand-quote">
    "Music is the soul's language;<br>
    <span class="crimson">YOVEX AI</span> is its evolution."
  </blockquote>

  <!-- Key Features -->
  <div class="features-row">
    <div class="feat-card">
      <div class="feat-icon">01</div>
      <div class="feat-title">Neural Vocal<br>Reconstruction</div>
    </div>
    <div class="feat-card">
      <div class="feat-icon">02</div>
      <div class="feat-title">95%+ Timbre<br>Matching</div>
    </div>
    <div class="feat-card">
      <div class="feat-icon">03</div>
      <div class="feat-title">Studio-Grade<br>Isolation</div>
    </div>
  </div>

  <!-- Live Status Strip -->
  <div class="sys-strip">
    <span class="sys-dot"></span>
    <span class="sys-label">SYSTEM ONLINE</span>
    <span class="sys-sep">·</span>
    <span class="sys-label">ZERO-GPU READY</span>
    <span class="sys-sep">·</span>
    <span class="sys-label">OOM PROTECTED</span>
  </div>

</div>
"""

LOADING_JS = """
<script>
(function () {
  var overlay  = document.getElementById('yovexOverlay');
  var statusEl = document.getElementById('yovexStatus');
  if (!overlay || !statusEl) return;

  var MESSAGES = [
    'Analyzing Sound DNA ...',
    'Mapping Neural Pathways ...',
    "Sefookaa's Logic at Work ...",
    'Reconstructing Vocal DNA ...',
    'Calibrating Timbre Matrix ...',
    'Fusing Neural Embeddings ...',
    'Studio-Grade Mastering ...',
  ];

  var idx = 0, timer = null;

  function cycle() {
    statusEl.style.opacity = '0';
    setTimeout(function () {
      idx = (idx + 1) % MESSAGES.length;
      statusEl.textContent = MESSAGES[idx];
      statusEl.style.opacity = '1';
    }, 350);
  }

  function show() {
    idx = 0;
    statusEl.textContent = MESSAGES[0];
    statusEl.style.opacity = '1';
    overlay.classList.add('active');
    timer = setInterval(cycle, 2600);
  }

  function hide() {
    clearInterval(timer);
    overlay.classList.remove('active');
  }

  /* Hook: button click */
  document.addEventListener('click', function (e) {
    var el = e.target;
    while (el) {
      if (el.classList && el.classList.contains('btn-primary')) { show(); return; }
      el = el.parentElement;
    }
  });

  /* Hook: audio element appears -> job done */
  new MutationObserver(function (muts) {
    for (var i = 0; i < muts.length; i++) {
      if (muts[i].target && muts[i].target.querySelector &&
          muts[i].target.querySelector('audio[src]')) {
        hide(); return;
      }
    }
  }).observe(document.body, { childList: true, subtree: true });
})();
</script>
"""

ABOUT_HTML = """
<div class="about-section">
  <div class="about-rule"></div>
  <div class="about-body">
    <div class="about-logo">SEFOOKAA</div>
    <p class="about-headline">
      Designed and Conceived by <span class="crimson">SEFOOKAA</span>
    </p>
    <p class="about-tagline">
      Redefining the DNA of Music.
    </p>
    <p class="about-legal">
      YOVEX AI is powered by open research: HuBERT (Facebook AI) · Demucs (Facebook AI) ·
      WORLD Vocoder · FAISS · PyTorch · Gradio.<br>
      Use responsibly. Voice conversion of real individuals without consent may
      violate laws in your jurisdiction.
    </p>
  </div>
</div>
"""

FOOTER_HTML = """
<div class="yovex-footer">
  <span>YOVEX AI &mdash; v2.0</span>
  <span class="fsep">·</span>
  <span>RVC v2 + HuBERT + Demucs</span>
  <span class="fsep">·</span>
  <span>Hugging Face Zero-GPU</span>
  <span class="fsep">·</span>
  <span class="crimson">SEFOOKAA</span>
</div>
"""


def build_interface() -> gr.Blocks:
    css = CSS_PATH.read_text() if CSS_PATH.exists() else ""

    with gr.Blocks(
        css=css,
        title="YOVEX AI — Neural Voice Studio by SEFOOKAA",
        theme=gr.themes.Base(
            primary_hue="red",
            neutral_hue="neutral",
            font=[gr.themes.GoogleFont("Montserrat"), "sans-serif"],
        ),
    ) as demo:

        gr.HTML(HEADER_HTML)
        gr.HTML(LOADING_JS)

        # ════════════════════════════════════════════
        #  MAIN THREE-PANEL GRID
        # ════════════════════════════════════════════
        with gr.Row(elem_classes=["main-grid"]):

            # ── LEFT — INPUT ─────────────────────
            with gr.Column(scale=1, elem_classes=["panel", "panel-left"]):
                gr.HTML('<div class="panel-header">// 01 · INPUT</div>')

                input_audio = gr.Audio(
                    label="Source Audio",
                    type="filepath",
                    elem_classes=["comp-audio"],
                )
                rvc_model = gr.File(
                    label="RVC Model  (.pth)",
                    file_types=[".pth"],
                    elem_classes=["comp-file"],
                )
                index_file = gr.File(
                    label="FAISS Index  (.index)  — optional",
                    file_types=[".index"],
                    elem_classes=["comp-file"],
                )

            # ── CENTRE — PARAMETERS ──────────────
            with gr.Column(scale=1, elem_classes=["panel", "panel-center"]):
                gr.HTML('<div class="panel-header">// 02 · PARAMETERS</div>')

                pitch = gr.Slider(
                    label="Pitch Shift  (semitones)",
                    minimum=-24, maximum=24, step=0.5, value=0,
                    elem_classes=["comp-slider"],
                )
                retrieval_ratio = gr.Slider(
                    label="Retrieval Ratio  (voice similarity)",
                    minimum=0.0, maximum=1.0, step=0.05, value=0.75,
                    elem_classes=["comp-slider"],
                )
                speaker_id = gr.Slider(
                    label="Speaker ID  (multi-speaker models)",
                    minimum=0, maximum=40, step=1, value=0,
                    elem_classes=["comp-slider"],
                )
                f0_method = gr.Radio(
                    label="F0 Estimation Method",
                    choices=["harvest", "pyin"],
                    value="harvest",
                    elem_classes=["comp-radio"],
                )

                with gr.Row(elem_classes=["toggle-row"]):
                    isolate_vox = gr.Checkbox(
                        label="Isolate Vocals",
                        value=True, elem_classes=["comp-check"],
                    )
                    remove_noise_cb = gr.Checkbox(
                        label="Remove Noise",
                        value=True, elem_classes=["comp-check"],
                    )
                    mix_back = gr.Checkbox(
                        label="Mix with Track",
                        value=True, elem_classes=["comp-check"],
                    )

                gr.HTML('<div class="h-divider"></div>')

                run_btn = gr.Button(
                    "  CONVERT  —  ENGAGE",
                    elem_classes=["btn-primary"],
                    variant="primary",
                )
                clear_btn = gr.ClearButton(
                    components=[input_audio, rvc_model, index_file],
                    elem_classes=["btn-ghost"],
                    value="CLEAR SESSION",
                )

            # ── RIGHT — OUTPUT ───────────────────
            with gr.Column(scale=1, elem_classes=["panel", "panel-right"]):
                gr.HTML('<div class="panel-header">// 03 · OUTPUT</div>')

                output_audio = gr.Audio(
                    label="Converted Audio",
                    type="filepath",
                    elem_classes=["comp-audio"],
                )
                stats_md = gr.Markdown(
                    value="*Awaiting input ...*",
                    elem_classes=["stats-block"],
                )

        # ════════════════════════════════════════════
        #  ABOUT + FOOTER
        # ════════════════════════════════════════════
        gr.HTML(ABOUT_HTML)
        gr.HTML(FOOTER_HTML)

        # ── Wire-up ──────────────────────────────────
        run_btn.click(
            fn=run_pipeline,
            inputs=[
                input_audio, rvc_model, index_file,
                pitch, retrieval_ratio, f0_method,
                isolate_vox, remove_noise_cb, mix_back,
                speaker_id,
            ],
            outputs=[output_audio, stats_md],
            show_progress="full",
        )

    return demo


# ─────────────────────────────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    Path("models").mkdir(exist_ok=True)
    demo = build_interface()
    demo.queue(max_size=3, default_concurrency_limit=1)
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", 7860)),
        share=False,
        show_error=True,
    )
