import JSZip from "jszip";
import {
  VOICE_PRESETS,
  type ApsaraVoice,
  type StoryboardProject,
  type VoicePreset,
} from "../data/unifiedCatalog";
import { buildSrtFromScenes } from "./khmerUtils";

export function generateUnifiedManifestJson(
  voices: ApsaraVoice[],
  presets: Record<string, VoicePreset> = VOICE_PRESETS
): string {
  const payload = {
    name: "ApsaraVox Zero-API Unified Voice & Preset Manifest",
    mode: "local-voxcpm2-voice-cloning",
    apiKeyRequired: false,
    voxcpm2DefaultModel: "ravuthz/VoxCPM2-khmer",
    voxcpm2BaseModel: "openbmb/VoxCPM2",
    sampleRateHz: 48000,
    totalVoices: voices.length,
    presets,
    voices: voices.map((v) => ({
      id: v.id,
      name: v.name,
      language: v.language,
      gender: v.gender,
      category: v.category,
      format: v.format,
      filePath: v.filePath,
      refText: v.refText,
      recommendedPreset: v.recommendedPreset,
    })),
  };
  return JSON.stringify(payload, null, 2);
}

export function generateUnifiedVoicesCsv(voices: ApsaraVoice[]): string {
  const header = [
    "id",
    "name",
    "language",
    "gender",
    "category",
    "format",
    "filename",
    "recommended_preset",
    "ref_text",
  ];
  const rows = voices.map((v) =>
    [
      v.id,
      v.name,
      v.language,
      v.gender,
      v.category,
      v.format,
      v.filePath,
      v.recommendedPreset,
      v.refText.replace(/"/g, '""'),
    ]
      .map((cell) => `"${cell}"`)
      .join(",")
  );
  return "\uFEFF" + [header.map((h) => `"${h}"`).join(","), ...rows].join("\r\n") + "\r\n";
}

export function generateInstallVoxcpm2Ps1(): string {
  return `<#
.SYNOPSIS
    Install ApsaraVox (VoxCPM2 Khmer TTS) locally in an isolated Python 3.11 environment.
.DESCRIPTION
    Sets up uv + Python 3.11 + PyTorch + VoxCPM2 without touching system Python.
#>
param(
    [string]$InstallDir = "$env:USERPROFILE\\voxcpm2-khmer",
    [string]$ModelId = "ravuthz/VoxCPM2-khmer",
    [switch]$CpuOnly,
    [switch]$DownloadModel
)

$ErrorActionPreference = "Stop"

Write-Host "=== ApsaraVox (VoxCPM2 Khmer TTS) Local Installer ===" -ForegroundColor Cyan
Write-Host "Install directory: $InstallDir"

# 1. Ensure uv is available (handles Python 3.11 cleanly even if system Python is 3.13+)
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host "[1/5] Installing uv package manager..." -ForegroundColor Yellow
    powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
    $env:Path = "$env:USERPROFILE\\.local\\bin;$env:USERPROFILE\\.cargo\\bin;$env:Path"
    if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
        throw "uv installation failed or is not on PATH. Restart PowerShell and retry."
    }
} else {
    Write-Host "[1/5] uv already installed." -ForegroundColor Green
}

# 2. Check GPU VRAM
$useCuda = -not $CpuOnly
if ($useCuda) {
    $gpuInfo = & nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>$null
    if ($LASTEXITCODE -eq 0 -and $gpuInfo) {
        Write-Host "[2/5] Detected NVIDIA GPU: $gpuInfo" -ForegroundColor Green
        if ($gpuInfo -match "(\\d+)\\s*MiB") {
            $vramMb = [int]$Matches[1]
            if ($vramMb -lt 7500) {
                Write-Warning "GPU VRAM is \${vramMb} MiB (< 8 GB). Standard VoxCPM2 BF16/FP16 usually needs ~8 GB VRAM. CUDA PyTorch will still be installed, but use '--device cpu --no-optimize' or see references/low_vram_gguf_guide.md if CUDA runs out of memory."
            }
        }
    } else {
        Write-Warning "[2/5] No NVIDIA GPU detected via nvidia-smi. Switching to CPU PyTorch."
        $useCuda = $false
    }
} else {
    Write-Host "[2/5] CpuOnly flag set. Installing CPU PyTorch." -ForegroundColor Yellow
}

# 3. Create isolated Python 3.11 virtual environment
New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
$venvPath = Join-Path $InstallDir ".venv"
Write-Host "[3/5] Creating Python 3.11 virtual environment at $venvPath..." -ForegroundColor Cyan
uv venv $venvPath --python 3.11 --seed
$pythonExe = Join-Path $venvPath "Scripts\\python.exe"

# 4. Install PyTorch + VoxCPM
Write-Host "[4/5] Installing PyTorch and VoxCPM packages..." -ForegroundColor Cyan
if ($useCuda) {
    uv pip install --python $pythonExe torch torchaudio --index-url https://download.pytorch.org/whl/cu124
} else {
    uv pip install --python $pythonExe torch torchaudio
}
uv pip install --python $pythonExe voxcpm soundfile numpy "huggingface_hub[cli]"

# 5. Verify installation & optionally download model
Write-Host "[5/5] Verifying installation..." -ForegroundColor Cyan
& $pythonExe -c "import torch, soundfile; from voxcpm import VoxCPM; print('PyTorch:', torch.__version__, '| CUDA available:', torch.cuda.is_available())"

if ($DownloadModel) {
    Write-Host "Pre-downloading model weights for $ModelId..." -ForegroundColor Cyan
    & $pythonExe -c "from huggingface_hub import snapshot_download; print('Downloaded to:', snapshot_download('$ModelId'))"
}

Write-Host ""
Write-Host "=== Installation Complete ===" -ForegroundColor Green
Write-Host "Python executable: $pythonExe"
Write-Host "To run Khmer TTS with Apsara voice cloning: & \`"$pythonExe\`" \`"$PSScriptRoot\\khmer_tts.py\`" --voice Sophon --text \`"សួស្តី!\`" --output test.wav"
`;
}

export function generateUnifiedKhmerTtsPy(): string {
  return `"""Zero-API-Key Khmer TTS & Voice Cloning Engine (VoxCPM2 48 kHz + 23 Apsara Voice Profiles)."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

ROOT_DIR = Path(__file__).resolve().parent.parent
MANIFEST_PATH = ROOT_DIR / "resources" / "unified_voices.json"
PRESETS_PATH = ROOT_DIR / "resources" / "voice_presets.json"
DEFAULT_MODEL = "ravuthz/VoxCPM2-khmer"


def load_unified_manifest(
    manifest_path: Path = MANIFEST_PATH,
    presets_path: Path = PRESETS_PATH,
) -> dict[str, Any]:
    data: dict[str, Any] = {"presets": {}, "voices": []}
    if manifest_path.exists():
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not data.get("presets") and presets_path.exists():
        data["presets"] = json.loads(presets_path.read_text(encoding="utf-8"))
    return data


def find_voice_entry(manifest: dict[str, Any], voice_name: str | None) -> dict[str, Any] | None:
    if not voice_name:
        return None
    target = voice_name.strip().lower()
    for voice in manifest.get("voices", []):
        if voice.get("name", "").lower() == target or str(voice.get("id", "")) == target:
            return voice
    return None


def split_khmer_sentences(text: str, max_chars: int = 180) -> list[str]:
    """Split Khmer/multilingual text into natural chunks on sentence boundaries."""
    cleaned = re.sub(r"\\r\\n?", "\\n", text).strip()
    if not cleaned:
        return []

    raw_parts = re.split(r"(?:\\.{3,}|(?<=[។៕?!;\\n]))\\s*", cleaned)
    chunks: list[str] = []
    buffer = ""

    for part in raw_parts:
        part = part.strip()
        if not part:
            continue
        if len(part) > max_chars:
            if buffer:
                chunks.append(buffer)
                buffer = ""
            words = re.split(r"([\\s\\u200b]+)", part)
            sub = ""
            for token in words:
                if len(sub) + len(token) <= max_chars:
                    sub += token
                else:
                    if sub.strip():
                        chunks.append(sub.strip())
                    sub = token.strip()
                    while len(sub) > max_chars:
                        chunks.append(sub[:max_chars])
                        sub = sub[max_chars:]
            if sub.strip():
                chunks.append(sub.strip())
            continue

        candidate = f"{buffer} {part}".strip() if buffer else part
        if len(candidate) <= max_chars:
            buffer = candidate
        else:
            if buffer:
                chunks.append(buffer)
            buffer = part

    if buffer:
        chunks.append(buffer)
    return chunks


def trim_silence(
    audio: np.ndarray,
    sample_rate: int,
    threshold: float = 0.008,
    pad_ms: int = 60,
) -> np.ndarray:
    """Trim leading and trailing silence while preserving a short natural pad."""
    if audio.size == 0:
        return audio
    mask = np.abs(audio) > threshold
    if not np.any(mask):
        return audio
    indices = np.where(mask)[0]
    pad = int(sample_rate * (pad_ms / 1000.0))
    return audio[max(0, int(indices[0]) - pad) : min(audio.shape[0], int(indices[-1]) + pad + 1)]


def build_prompt_text(text: str, style: str | None) -> str:
    """Prepend VoxCPM2 natural-language voice design tag if provided."""
    if style and not text.lstrip().startswith("("):
        return f"({style.strip()}) {text}"
    return text


def load_voxcpm_model(
    model_id: str,
    device: str,
    optimize: bool,
    lora_path: str | None = None,
    lora_r: int = 32,
    lora_alpha: int = 16,
    fallback_cpu: bool = True,
):
    """Load VoxCPM2 with optional LoRA weights and automatic CPU fallback on OOM."""
    import torch
    from voxcpm import VoxCPM

    chosen_device = device
    if chosen_device == "auto" and torch.cuda.is_available():
        _free, total_bytes = torch.cuda.mem_get_info(0)
        total_gb = total_bytes / (1024**3)
        if total_gb < 7.2:
            print(
                f"[Notice] GPU VRAM is {total_gb:.1f} GB (< ~8 GB). Attempting load; use --device cpu --no-optimize or GGUF Q8_0 if OOM occurs.",
                file=sys.stderr,
            )

    kwargs: dict[str, Any] = {
        "load_denoiser": False,
        "device": chosen_device,
        "optimize": optimize,
    }
    if lora_path:
        from voxcpm.model.voxcpm import LoRAConfig

        kwargs["lora_config"] = LoRAConfig(
            enable_lm=True, enable_dit=True, r=lora_r, alpha=lora_alpha
        )
        kwargs["lora_weights_path"] = lora_path

    try:
        return VoxCPM.from_pretrained(model_id, **kwargs)
    except RuntimeError as exc:
        if fallback_cpu and "out of memory" in str(exc).lower() and chosen_device != "cpu":
            print("[Fallback] CUDA OOM. Reloading on CPU...", file=sys.stderr)
            torch.cuda.empty_cache()
            kwargs["device"] = "cpu"
            kwargs["optimize"] = False
            return VoxCPM.from_pretrained(model_id, **kwargs)
        raise


def synthesize_voxcpm_text(
    model: Any,
    text: str,
    style: str | None = None,
    reference_wav: str | None = None,
    prompt_wav: str | None = None,
    prompt_text: str | None = None,
    cfg_value: float = 2.0,
    inference_timesteps: int = 10,
    max_chars: int = 180,
    sentence_pause_ms: int = 180,
    do_trim: bool = True,
) -> tuple[np.ndarray, int]:
    sample_rate = getattr(getattr(model, "tts_model", None), "sample_rate", 48000)
    chunks = split_khmer_sentences(text, max_chars=max_chars)
    if not chunks:
        return np.zeros(int(sample_rate * 0.2), dtype=np.float32), sample_rate

    pause_samples = int(sample_rate * (sentence_pause_ms / 1000.0))
    silence = np.zeros(pause_samples, dtype=np.float32)
    segments: list[np.ndarray] = []

    for idx, chunk in enumerate(chunks):
        rendered_text = build_prompt_text(chunk, style)
        gen_kwargs: dict[str, Any] = {
            "text": rendered_text,
            "cfg_value": cfg_value,
            "inference_timesteps": inference_timesteps,
        }
        if reference_wav:
            gen_kwargs["reference_wav_path"] = reference_wav
        if prompt_wav and prompt_text:
            gen_kwargs["prompt_wav_path"] = prompt_wav
            gen_kwargs["prompt_text"] = prompt_text

        wav = np.asarray(model.generate(**gen_kwargs), dtype=np.float32).squeeze()
        segments.append(trim_silence(wav, sample_rate) if do_trim else wav)
        if idx < len(chunks) - 1 and pause_samples > 0:
            segments.append(silence)

    return np.concatenate(segments), sample_rate


def resolve_voice_and_style(
    item: dict[str, Any],
    manifest: dict[str, Any],
    ref_dir: Path,
    default_preset: str | None,
    default_voice: str | None,
    cli_ref_wav: str | None = None,
    cli_prompt_wav: str | None = None,
    cli_prompt_text: str | None = None,
    cli_cfg_value: float | None = None,
    cli_steps: int | None = None,
) -> dict[str, Any]:
    presets = manifest.get("presets", {})
    voice_name = item.get("voice") or default_voice
    voice_entry = find_voice_entry(manifest, voice_name)

    preset_key = (
        item.get("preset")
        or (voice_entry.get("recommendedPreset") if voice_entry else None)
        or default_preset
    )
    preset = presets.get(preset_key or "", {})

    style = item.get("style") if "style" in item else preset.get("style")
    cfg_value = (
        float(item["cfg_value"])
        if item.get("cfg_value") is not None
        else (
            cli_cfg_value
            if cli_cfg_value is not None
            else float(preset.get("cfg_value", 2.0))
        )
    )
    steps = (
        int(item["inference_timesteps"])
        if item.get("inference_timesteps") is not None
        else (
            cli_steps
            if cli_steps is not None
            else int(preset.get("inference_timesteps", 10))
        )
    )

    clone_mode = item.get("clone_mode", "continuation")
    prompt_wav = item.get("prompt_wav") or cli_prompt_wav
    prompt_text = item.get("prompt_text") or cli_prompt_text
    reference_wav = item.get("reference_wav") or cli_ref_wav

    # Auto-wire Apsara voice sample + refText from unified_voices.json for local VoxCPM2 cloning
    if clone_mode != "style_only" and voice_entry and not (prompt_wav or reference_wav):
        candidate = ref_dir / voice_entry["filePath"]
        if candidate.exists():
            if clone_mode == "zeroshot":
                reference_wav = str(candidate)
            else:
                prompt_wav = str(candidate)
                prompt_text = voice_entry["refText"]
        else:
            print(
                f"[Style Fallback] Sample '{candidate}' not found locally; synthesizing with VoxCPM2 style preset '{preset_key}'.",
                file=sys.stderr,
            )

    return {
        "voice_name": voice_entry["name"] if voice_entry else (voice_name or "Custom"),
        "style": style,
        "cfg_value": cfg_value,
        "inference_timesteps": steps,
        "prompt_wav": prompt_wav,
        "prompt_text": prompt_text,
        "reference_wav": reference_wav,
    }


def run_batch(args: argparse.Namespace, manifest: dict[str, Any]) -> None:
    """Synthesize a batch JSON list of items in one model load (with skip/resume + merge)."""
    items = json.loads(Path(args.batch_json).read_text(encoding="utf-8"))
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ref_dir = Path(args.reference_dir)

    vox_model = load_voxcpm_model(
        model_id=args.model,
        device=args.device,
        optimize=not args.no_optimize,
        lora_path=args.lora_path,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        fallback_cpu=not args.no_cpu_fallback,
    )

    results: list[dict[str, Any]] = []
    merged_segments: list[np.ndarray] = []
    merged_sr = 48000

    for idx, item in enumerate(items):
        item_id = item.get("id") or f"line_{idx + 1:03d}"
        if "clone_mode" not in item:
            item["clone_mode"] = args.clone_mode
        resolved = resolve_voice_and_style(
            item,
            manifest,
            ref_dir,
            args.preset,
            args.voice,
            args.reference_wav,
            args.prompt_wav,
            args.prompt_text,
            args.cfg_value,
            args.inference_timesteps,
        )
        out_wav = out_dir / f"{item_id}.wav"

        if not args.overwrite and out_wav.exists():
            wav, sr = sf.read(str(out_wav), dtype="float32")
            dur = round(float(wav.shape[0]) / float(sr), 3)
            print(f"[{idx + 1}/{len(items)}] [SKIP] {out_wav.name} ({dur:.2f}s) | voice={resolved['voice_name']}")
        else:
            wav, sr = synthesize_voxcpm_text(
                vox_model,
                item["text"],
                style=item["style"] if "style" in item else (args.style if args.style is not None else resolved["style"]),
                reference_wav=resolved["reference_wav"],
                prompt_wav=resolved["prompt_wav"],
                prompt_text=resolved["prompt_text"],
                cfg_value=resolved["cfg_value"],
                inference_timesteps=resolved["inference_timesteps"],
                max_chars=args.max_chars,
                sentence_pause_ms=args.sentence_pause_ms,
                do_trim=not args.no_trim,
            )
            sf.write(str(out_wav), wav, sr)
            dur = round(float(wav.shape[0]) / float(sr), 3)
            print(f"[{idx + 1}/{len(items)}] {out_wav.name} ({dur:.2f}s) | voice={resolved['voice_name']}")

        merged_sr = sr
        merged_segments.append(np.asarray(wav, dtype=np.float32).squeeze())
        pause_ms = int(item.get("pause_ms", args.sentence_pause_ms))
        if idx < len(items) - 1 and pause_ms > 0:
            merged_segments.append(np.zeros(int(sr * (pause_ms / 1000.0)), dtype=np.float32))

        results.append({
            "id": item_id,
            "voice": resolved["voice_name"],
            "wav_path": str(out_wav),
            "sample_rate": sr,
            "duration_sec": dur,
            "text": item["text"],
        })

    manifest_path = out_dir / "audio_manifest.json"
    manifest_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Batch complete: {len(results)} WAV files written to {out_dir}")

    if args.merge_output and merged_segments:
        merged_wav = np.concatenate(merged_segments)
        merge_path = Path(args.merge_output)
        merge_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(merge_path), merged_wav, merged_sr)
        print(f"Merged audio: {merge_path} ({merged_wav.shape[0] / merged_sr:.2f}s)")


def main() -> None:
    parser = argparse.ArgumentParser(description="ApsaraVox Zero-API Khmer TTS (VoxCPM2 + 23 Apsara Voice Profiles)")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text", help="Khmer/multilingual text to speak")
    source.add_argument("--text-file", help="Path to UTF-8 text file")
    source.add_argument("--batch-json", help="Batch JSON file")

    parser.add_argument("--voice", default="Sophon", help="Apsara voice profile name (e.g. Sophon, Maly, Sota)")
    parser.add_argument("--clone-mode", default="continuation", choices=["continuation", "zeroshot", "style_only"])
    parser.add_argument("--preset", default=None, help="VoxCPM2 preset (news_anchor, storyteller, short_reel, teacher)")
    parser.add_argument("--style", default=None, help="Explicit VoxCPM2 style description")
    parser.add_argument("--reference-wav", default=None, help="Override zero-shot reference WAV/MP3")
    parser.add_argument("--prompt-wav", default=None, help="Override continuation prompt WAV/MP3")
    parser.add_argument("--prompt-text", default=None, help="Override transcript of --prompt-wav")

    parser.add_argument("--manifest", default=str(MANIFEST_PATH), help="Unified voices JSON manifest")
    parser.add_argument("--reference-dir", default="voices", help="Folder holding local Apsara .mp3/.wav samples")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Hugging Face model ID or local folder")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--no-optimize", action="store_true", help="Disable torch.compile")
    parser.add_argument("--no-cpu-fallback", action="store_true", help="Fail instead of CPU fallback on OOM")
    parser.add_argument("--lora-path", default=None, help="Optional LoRA weights path or HF repo")
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--cfg-value", type=float, default=None)
    parser.add_argument("--inference-timesteps", type=int, default=None)
    parser.add_argument("--output", default="output.wav")
    parser.add_argument("--output-dir", default="tts_out")
    parser.add_argument("--merge-output", default=None, help="Optional merged WAV path in batch mode")
    parser.add_argument("--overwrite", action="store_true", help="Re-synthesize existing batch WAVs")
    parser.add_argument("--max-chars", type=int, default=180)
    parser.add_argument("--sentence-pause-ms", type=int, default=180)
    parser.add_argument("--no-trim", action="store_true")
    args = parser.parse_args()

    manifest = load_unified_manifest(Path(args.manifest))
    if args.batch_json:
        run_batch(args, manifest)
        return

    ref_dir = Path(args.reference_dir)
    vox_model = load_voxcpm_model(
        model_id=args.model,
        device=args.device,
        optimize=not args.no_optimize,
        lora_path=args.lora_path,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        fallback_cpu=not args.no_cpu_fallback,
    )

    text = args.text if args.text is not None else Path(args.text_file).read_text(encoding="utf-8")
    resolved = resolve_voice_and_style(
        {"clone_mode": args.clone_mode, **({"style": args.style} if args.style is not None else {})},
        manifest,
        ref_dir,
        args.preset,
        args.voice,
        args.reference_wav,
        args.prompt_wav,
        args.prompt_text,
        args.cfg_value,
        args.inference_timesteps,
    )
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    wav, sr = synthesize_voxcpm_text(
        vox_model,
        text,
        style=resolved["style"],
        reference_wav=resolved["reference_wav"],
        prompt_wav=resolved["prompt_wav"],
        prompt_text=resolved["prompt_text"],
        cfg_value=resolved["cfg_value"],
        inference_timesteps=resolved["inference_timesteps"],
        max_chars=args.max_chars,
        sentence_pause_ms=args.sentence_pause_ms,
        do_trim=not args.no_trim,
    )
    sf.write(str(out_path), wav, sr)
    print(f"Saved {out_path} ({wav.shape[0] / sr:.2f}s @ {sr} Hz) using '{resolved['voice_name']}'")


if __name__ == "__main__":
    main()
`;
}

export function generateUnifiedVideoPipelinePy(): string {
  return `"""Zero-API-Key Khmer Video Assembly Pipeline (VoxCPM2 + 23 Apsara Voice Profiles + FFmpeg + SRT + BGM)."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".avi"}
SCRIPT_DIR = Path(__file__).resolve().parent


def run_cmd(cmd: list[str], dry_run: bool = False) -> None:
    """Execute a subprocess command and raise a clear error on failure."""
    if dry_run:
        print("[DRY-RUN]", " ".join(cmd))
        return
    result = subprocess.run(cmd, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"Command failed ({result.returncode}): {' '.join(cmd)}")


def format_srt_time(seconds: float) -> str:
    """Format seconds as HH:MM:SS,mmm for SRT subtitles."""
    total_ms = max(0, int(round(seconds * 1000)))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def probe_duration(media_path: Path) -> float:
    """Read exact media duration in seconds using ffprobe."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(media_path),
    ]
    out = subprocess.check_output(cmd, text=True).strip()
    return float(out)


def parse_resolution(value: str) -> tuple[int, int]:
    """Parse WxH resolution string."""
    parts = value.lower().split("x")
    if len(parts) != 2:
        raise ValueError(f"Invalid resolution '{value}'. Expected WxH (e.g. 1920x1080).")
    return int(parts[0]), int(parts[1])


def generate_batch_audio(
    storyboard: dict[str, Any],
    storyboard_dir: Path,
    audio_dir: Path,
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    """Invoke khmer_tts.py once in batch mode to synthesize all scene voiceovers."""
    batch_items: list[dict[str, Any]] = []
    default_preset = storyboard.get("default_preset")
    default_voice = storyboard.get("default_voice", "Sophon")

    for idx, scene in enumerate(storyboard["scenes"]):
        scene_id = scene.get("id") or f"scene_{idx + 1:02d}"
        item: dict[str, Any] = {
            "id": scene_id,
            "text": scene["text"],
            "voice": scene.get("voice") or default_voice,
            "clone_mode": scene.get("clone_mode", "continuation"),
        }
        if scene.get("preset") or default_preset:
            item["preset"] = scene.get("preset") or default_preset
        if scene.get("customStyle"):
            item["style"] = scene["customStyle"]
        for key in ("style", "cfg_value", "inference_timesteps", "prompt_text"):
            if key in scene and key not in item:
                item[key] = scene[key]
        for path_key in ("reference_wav", "prompt_wav"):
            if scene.get(path_key):
                p = Path(scene[path_key])
                item[path_key] = str(p if p.is_absolute() else (storyboard_dir / p).resolve())
        batch_items.append(item)

    audio_dir.mkdir(parents=True, exist_ok=True)
    batch_json_path = audio_dir / "batch_tts.json"
    batch_json_path.write_text(json.dumps(batch_items, ensure_ascii=False, indent=2), encoding="utf-8")

    manifest_arg = storyboard.get("voices_manifest", "resources/unified_voices.json")
    manifest_path = Path(manifest_arg)
    if not manifest_path.is_absolute():
        manifest_path = (storyboard_dir.parent / manifest_path).resolve()

    ref_dir_arg = storyboard.get("reference_dir", "voices")
    ref_dir = Path(ref_dir_arg)
    if not ref_dir.is_absolute():
        ref_dir = (storyboard_dir.parent / ref_dir).resolve()

    device = args.device if args.device != "auto" else storyboard.get("device", "auto")

    cmd = [
        sys.executable,
        str(SCRIPT_DIR / "khmer_tts.py"),
        "--batch-json",
        str(batch_json_path),
        "--output-dir",
        str(audio_dir),
        "--manifest",
        str(manifest_path),
        "--reference-dir",
        str(ref_dir),
        "--model",
        args.model or storyboard.get("model", "ravuthz/VoxCPM2-khmer"),
        "--device",
        device,
    ]
    if args.no_optimize or device == "cpu":
        cmd.append("--no-optimize")
    if args.lora_path or storyboard.get("lora_path"):
        cmd.extend(["--lora-path", args.lora_path or storyboard["lora_path"]])

    run_cmd(cmd, dry_run=args.dry_run)
    if args.dry_run:
        return [
            {
                "id": x["id"],
                "wav_path": str(audio_dir / f"{x['id']}.wav"),
                "duration_sec": 3.0,
                "text": x["text"],
            }
            for x in batch_items
        ]
    return json.loads((audio_dir / "audio_manifest.json").read_text(encoding="utf-8"))


def render_scene_clip(
    scene: dict[str, Any],
    wav_path: Path,
    audio_dur: float,
    out_clip: Path,
    storyboard_dir: Path,
    width: int,
    height: int,
    fps: int,
    dry_run: bool = False,
) -> float:
    """Render one normalized MP4 segment matching exact audio duration + pause."""
    pause_sec = float(scene.get("pause_ms", 350)) / 1000.0
    total_dur = round(audio_dur + pause_sec, 3)

    media_rel = scene.get("media", "")
    media_path = Path(media_rel)
    if media_rel and not media_path.is_absolute():
        media_path = (storyboard_dir / media_path).resolve()

    if media_path.suffix.lower() in IMAGE_EXTS:
        video_candidate = media_path.with_suffix(".mp4")
        if video_candidate.exists():
            media_path = video_candidate

    if not dry_run and (not media_rel or not media_path.exists()):
        raise FileNotFoundError(f"Scene '{scene.get('id', '?')}' media not found: {media_path}")

    scale_pad = (
        f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color=black,setsar=1,format=yuv420p"
    )

    cmd = ["ffmpeg", "-y"]
    ext = media_path.suffix.lower() if media_rel else ""

    if ext in IMAGE_EXTS or not ext:
        cmd.extend(["-loop", "1", "-t", f"{total_dur:.3f}", "-i", str(media_path)])
        if scene.get("ken_burns"):
            frames = max(1, int(round(total_dur * fps)))
            vf = (
                f"scale={int(width * 1.15)}:{int(height * 1.15)}:force_original_aspect_ratio=increase,"
                f"crop={int(width * 1.15)}:{int(height * 1.15)},"
                f"zoompan=z='min(zoom+0.0008,1.12)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
                f"d={frames}:s={width}x{height}:fps={fps},format=yuv420p"
            )
        else:
            vf = f"fps={fps},{scale_pad}"
    elif ext in VIDEO_EXTS:
        cmd.extend(["-stream_loop", "-1", "-t", f"{total_dur:.3f}", "-i", str(media_path)])
        vf = f"fps={fps},{scale_pad}"
    else:
        raise ValueError(f"Unsupported media extension '{ext}' for {media_path}")

    cmd.extend(["-i", str(wav_path)])
    af = f"apad=whole_dur={total_dur:.3f},aformat=sample_rates=48000:channel_layouts=stereo"
    cmd.extend(
        [
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-vf",
            vf,
            "-af",
            af,
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "19",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
            str(out_clip),
        ]
    )
    run_cmd(cmd, dry_run=dry_run)
    return total_dur


def write_srt(entries: list[tuple[float, float, str]], srt_path: Path) -> None:
    """Write an SRT subtitle file from (start, end, text) tuples."""
    blocks = []
    for idx, (start, end, text) in enumerate(entries, start=1):
        blocks.append(f"{idx}\\n{format_srt_time(start)} --> {format_srt_time(end)}\\n{text.strip()}\\n")
    srt_path.write_text("\\n".join(blocks), encoding="utf-8")


def escape_ffmpeg_filter_path(path: Path) -> str:
    """Escape Windows path colons and backslashes for FFmpeg filter arguments."""
    return str(path.resolve()).replace("\\\\", "/").replace(":", "\\\\:")


def assemble_video(args: argparse.Namespace) -> None:
    """Orchestrate TTS synthesis, scene rendering, SRT generation, BGM mix, and final muxing."""
    if not args.dry_run:
        for binary in ("ffmpeg", "ffprobe"):
            if not shutil.which(binary):
                raise EnvironmentError(f"Required binary '{binary}' not found on PATH.")

    storyboard_path = Path(args.storyboard).resolve()
    storyboard = json.loads(storyboard_path.read_text(encoding="utf-8"))
    storyboard_dir = storyboard_path.parent
    out_dir = Path(args.output_dir).resolve()
    audio_dir = out_dir / "audio"
    clips_dir = out_dir / "clips"
    out_dir.mkdir(parents=True, exist_ok=True)
    clips_dir.mkdir(parents=True, exist_ok=True)

    width, height = parse_resolution(storyboard.get("resolution", "1920x1080"))
    fps = int(storyboard.get("fps", 30))

    if args.skip_tts:
        manifest = []
        for idx, scene in enumerate(storyboard["scenes"]):
            scene_id = scene.get("id") or f"scene_{idx + 1:02d}"
            wav_path = Path(scene.get("audio_path") or (audio_dir / f"{scene_id}.wav"))
            if not wav_path.is_absolute():
                wav_path = (storyboard_dir / wav_path).resolve()
            dur = 3.0 if args.dry_run else probe_duration(wav_path)
            manifest.append(
                {
                    "id": scene_id,
                    "wav_path": str(wav_path),
                    "duration_sec": dur,
                    "text": scene["text"],
                }
            )
    else:
        manifest = generate_batch_audio(storyboard, storyboard_dir, audio_dir, args)

    clip_paths: list[Path] = []
    srt_entries: list[tuple[float, float, str]] = []
    cursor = 0.0

    for scene, audio_info in zip(storyboard["scenes"], manifest):
        scene_id = audio_info["id"]
        wav_path = Path(audio_info["wav_path"])
        audio_dur = float(audio_info["duration_sec"])
        clip_path = clips_dir / f"{scene_id}.mp4"
        scene_dur = render_scene_clip(
            scene=scene,
            wav_path=wav_path,
            audio_dur=audio_dur,
            out_clip=clip_path,
            storyboard_dir=storyboard_dir,
            width=width,
            height=height,
            fps=fps,
            dry_run=args.dry_run,
        )
        clip_paths.append(clip_path)
        srt_entries.append((cursor, cursor + audio_dur, scene["text"]))
        cursor += scene_dur

    srt_path = out_dir / "subtitles.srt"
    write_srt(srt_entries, srt_path)

    concat_list_path = out_dir / "concat_list.txt"
    concat_list_path.write_text("\\n".join(f"file '{p.as_posix()}'" for p in clip_paths) + "\\n", encoding="utf-8")

    merged_path = out_dir / "merged_no_bgm.mp4"
    run_cmd(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_list_path), "-c", "copy", str(merged_path)],
        dry_run=args.dry_run,
    )

    final_path = out_dir / "final_video.mp4"
    bgm_rel = storyboard.get("bgm_path", "")
    bgm_path = Path(bgm_rel)
    if bgm_rel and not bgm_path.is_absolute():
        bgm_path = (storyboard_dir / bgm_path).resolve()

    burn_subs = bool(storyboard.get("burn_subtitles", False) or args.burn_subtitles)
    has_bgm = bool(bgm_rel and bgm_path.exists())

    if not has_bgm and not burn_subs:
        if not args.dry_run:
            shutil.copyfile(merged_path, final_path)
    else:
        cmd = ["ffmpeg", "-y", "-i", str(merged_path)]
        if has_bgm:
            cmd.extend(["-stream_loop", "-1", "-i", str(bgm_path)])

        vf_opt: list[str] = []
        if burn_subs:
            sub_escaped = escape_ffmpeg_filter_path(srt_path)
            vf_opt = ["-vf", f"subtitles='{sub_escaped}'"]

        if has_bgm:
            bgm_vol = float(storyboard.get("bgm_volume", 0.12))
            cmd.extend(
                [
                    "-filter_complex",
                    f"[1:a]volume={bgm_vol}[bgm];[0:a][bgm]amix=inputs=2:duration=first:dropout_transition=2:normalize=0[aout]",
                    "-map",
                    "0:v",
                    "-map",
                    "[aout]",
                ]
            )
            cmd.extend(vf_opt)
            cmd.extend(["-c:v", "libx264" if burn_subs else "copy", "-c:a", "aac", "-b:a", "192k", "-shortest"])
        else:
            cmd.extend(vf_opt)
            cmd.extend(["-c:v", "libx264", "-preset", "medium", "-crf", "19", "-c:a", "copy"])

        cmd.append(str(final_path))
        run_cmd(cmd, dry_run=args.dry_run)

    print(f"Done! Video: {final_path} | Subtitles: {srt_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ApsaraVox Zero-API Video Pipeline (VoxCPM2 + FFmpeg + BGM + SRT)")
    parser.add_argument("--storyboard", required=True, help="Path to storyboard JSON")
    parser.add_argument("--output-dir", default="build_video", help="Output folder")
    parser.add_argument("--model", default=None, help="Override HF model ID")
    parser.add_argument("--lora-path", default=None, help="Optional LoRA adapter path")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--no-optimize", action="store_true")
    parser.add_argument("--burn-subtitles", action="store_true")
    parser.add_argument("--skip-tts", action="store_true", help="Reuse existing WAV files")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without running")
    return parser.parse_args()


if __name__ == "__main__":
    assemble_video(parse_args())
`;
}

export function generateLowVramGuideMd(): string {
  return `# Low-VRAM (4 GB GPU) & CPU Optimization Guide (Zero API Cost)

Standard PyTorch \`ravuthz/VoxCPM2-khmer\` / \`openbmb/VoxCPM2\` (2B parameters) typically uses ~8 GB VRAM.
If your GPU has **4 GB VRAM** (e.g., RTX 3050 Laptop) or no GPU:

## Option 1: CPU Mode in Python (\`voxcpm\`)
Pass \`--device cpu --no-optimize\` to \`scripts/khmer_tts.py\` or \`scripts/video_pipeline.py\`.
Uses system RAM (~6–8 GB RAM) with zero VRAM limits and zero API keys.

## Option 2: Quantized GGUF via \`llama.cpp-omni\` (Recommended for 4 GB VRAM)
Using GGUF \`Q8_0\` (~1.6 GB BaseLM) + \`F16\` Acoustic weights fits comfortably within 4 GB VRAM or runs fast on CPU:

1. Install prerequisites: **Git**, **CMake >= 3.20**, and **Visual Studio (Desktop development with C++)**.
2. Clone and build \`llama.cpp-omni\`:
   \`\`\`powershell
   git clone https://github.com/tc-mb/llama.cpp-omni.git
   cd llama.cpp-omni
   cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON
   cmake --build build --target voxcpm2-cli --config Release -j
   \`\`\`
   *(For AMD/Intel iGPU, replace \`-DGGML_CUDA=ON\` with \`-DGGML_VULKAN=ON\`; omit for CPU-only.)*
3. Download GGUF weights (e.g. \`ggml-org/VoxCPM2-GGUF\` or \`DennisHuang648/VoxCPM2-GGUF\`):
   \`\`\`powershell
   huggingface-cli download ggml-org/VoxCPM2-GGUF --local-dir .\\models\\voxcpm2-gguf
   \`\`\`
4. Run inference:
   \`\`\`powershell
   .\\build\\bin\\Release\\voxcpm2-cli \`
     --baselm .\\models\\voxcpm2-gguf\\VoxCPM2-BaseLM-Q8_0.gguf \`
     --acoustic .\\models\\voxcpm2-gguf\\VoxCPM2-Acoustic-F16.gguf \`
     --prompt "(Warm clear voice) សួស្តី!" \`
     --output output.wav
   \`\`\`
`;
}

export function generateUnifiedReadmeMd(): string {
  return `# ApsaraVox Zero-API Khmer TTS & Video Kit (VoxCPM2 + 23 Apsara Voices)

កញ្ចប់បញ្ចូលគ្នាដោយ **មិនប្រើ API Key (0 API Cost ១០០%)** រវាង **chomroeun123/voxcpm2-khmer-tts-** (48 kHz Local TTS, Windows PowerShell Installer, FFmpeg Video + BGM + Burned SRT Pipeline) និង **បញ្ជីសំឡេង Apsara ទាំង ២៣** (\`Maly\`, \`Arun\`, \`Bora\`, \`Sophon\`, \`Sota\`...) ដែលមានឯកសារសំឡេងដើមភ្ជាប់មកជាមួយស្រាប់ក្នុង \`voices/\`។

## ១. រចនាសម្ព័ន្ធឯកសារបញ្ចូលគ្នា
- \`voices/\` — **ឯកសារសំឡេងដើម Apsara ទាំង ២៣ (\`.mp3\` / \`.wav\`)** ភ្ជាប់មកស្រាប់សម្រាប់ Auto Voice Cloning
- \`scripts/install_voxcpm2.ps1\` — Script ដំឡើង \`uv\`, Python \`3.11\`, PyTorch CUDA/CPU និង VoxCPM2 ដោយស្វ័យប្រវត្តិ (ពី \`voxcpm2-khmer-tts-\`)
- \`scripts/khmer_tts.py\` — បម្លែងអក្សរខ្មែរទៅជា WAV 48 kHz, **Auto Voice Cloning** ជាមួយ \`voices/\` + \`refText\`, ព្រមទាំង \`--merge-output\` និង \`--overwrite\`
- \`scripts/video_pipeline.py\` — ផ្គុំរូបភាព/វីដេអូ + សំឡេង + BGM \`amix\` + Subtitle \`.srt\` (រួមទាំង \`--burn-subtitles\` និង \`--skip-tts\`)
- \`resources/unified_voices.json\` & \`resources/voice_presets.json\` — សំឡេងទាំង ២៣ + Preset ទាំង ៤ (\`news_anchor\`, \`storyteller\`, \`short_reel\`, \`teacher\`)
- \`resources/voices.csv\` — តារាង Excel / Google Sheets (UTF-8 BOM)
- \`examples/storyboard.json\` និង \`examples/subtitles.srt\` — គម្រោងវីដេអូ និង Subtitle សម្រាប់ CapCut / Premiere Pro / DaVinci Resolve
- \`references/low_vram_gguf_guide.md\` — ការណែនាំសម្រាប់ GPU 4 GB (GGUF Q8_0) ឬ CPU

## ២. របៀបដំឡើង និងប្រើប្រាស់ (ឥតគិតថ្លៃ API ១០០%)
### A. ដំឡើងបរិស្ថានស្វ័យប្រវត្តិ (Windows PowerShell)
\`\`\`powershell
powershell -ExecutionPolicy Bypass -File .\\scripts\\install_voxcpm2.ps1 -DownloadModel
\`\`\`

### B. បង្កើតសំឡេងពីសំឡេងគំរូ Apsara ទាំង ២៣ (Voice Cloning ភ្លាមៗ)
\`\`\`bash
python scripts/khmer_tts.py --voice Sophon --text "សួស្តីអ្នកទាំងអស់គ្នា!" --output sophon_out.wav
\`\`\`

### C. ផលិតវីដេអូ + BGM + Subtitle ស្វ័យប្រវត្តិ
\`\`\`bash
python scripts/video_pipeline.py --storyboard examples/storyboard.json --output-dir build_video --device auto
\`\`\`
`;
}

export async function buildMergedZipBlob(
  voices: ApsaraVoice[],
  storyboard: StoryboardProject
): Promise<Blob> {
  const zip = new JSZip();
  zip.file("README.md", generateUnifiedReadmeMd());
  zip.file("scripts/install_voxcpm2.ps1", generateInstallVoxcpm2Ps1());
  zip.file("scripts/khmer_tts.py", generateUnifiedKhmerTtsPy());
  zip.file("scripts/video_pipeline.py", generateUnifiedVideoPipelinePy());
  zip.file("resources/unified_voices.json", generateUnifiedManifestJson(voices));
  zip.file("resources/voices.csv", generateUnifiedVoicesCsv(voices));
  zip.file("resources/voice_presets.json", JSON.stringify(VOICE_PRESETS, null, 2));
  zip.file("references/low_vram_gguf_guide.md", generateLowVramGuideMd());

  const cleanStoryboard = {
    ...storyboard,
    scenes: storyboard.scenes.map(
      ({
        localMediaUrl: _m,
        localMediaType: _t,
        localAudioUrl: _a,
        measuredDurationSec: _d,
        ...rest
      }) => rest
    ),
  };
  zip.file("examples/storyboard.json", JSON.stringify(cleanStoryboard, null, 2));
  zip.file("examples/subtitles.srt", buildSrtFromScenes(storyboard.scenes));

  await Promise.all(
    voices.map(async (voice) => {
      if (!voice.sampleUrl) return;
      try {
        const res = await fetch(voice.sampleUrl);
        if (!res.ok) return;
        const buf = await res.arrayBuffer();
        if (buf.byteLength > 0) {
          zip.file(`voices/${voice.filePath}`, buf);
        }
      } catch {
        // Skip individual file fetch failures gracefully so the ZIP still exports
      }
    })
  );

  return zip.generateAsync({ type: "blob" });
}
