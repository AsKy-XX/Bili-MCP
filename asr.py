"""Local faster-whisper ASR engine with CUDA DLL injection and background job queue."""

from __future__ import annotations

import json
import logging
import os
import site
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from config import MODELS_DIR, TRANSCRIPT_DIR, WhisperConfig

logger = logging.getLogger("bilimcp.asr")

_DLL_HANDLES: list[Any] = []
_MODEL_LOCK = threading.Lock()
_CACHED_MODEL: Any = None
_CACHED_MODEL_SPEC: tuple[str, str, str] | None = None
_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="whisper-asr")

_JOBS_LOCK = threading.Lock()
_JOBS: dict[str, dict[str, Any]] = {}


def _inject_nvidia_dlls() -> None:
    """Register nvidia/*/bin inside venv site-packages before importing faster_whisper/ctranslate2."""
    candidates: list[Path] = []
    for sp in site.getsitepackages():
        nvidia_dir = Path(sp) / "nvidia"
        if nvidia_dir.is_dir():
            candidates.extend(p for p in nvidia_dir.glob("*/bin") if p.is_dir())
    # Also check relative to sys.prefix
    prefix_nvidia = Path(sys.prefix) / "Lib" / "site-packages" / "nvidia"
    if prefix_nvidia.is_dir():
        candidates.extend(p for p in prefix_nvidia.glob("*/bin") if p.is_dir())

    seen: set[str] = set()
    path_parts = os.environ.get("PATH", "").split(os.pathsep)
    for bin_dir in candidates:
        resolved = str(bin_dir.resolve())
        if resolved in seen:
            continue
        seen.add(resolved)
        if hasattr(os, "add_dll_directory"):
            try:
                _DLL_HANDLES.append(os.add_dll_directory(resolved))
            except OSError:
                pass
        if resolved not in path_parts:
            path_parts.insert(0, resolved)
    os.environ["PATH"] = os.pathsep.join(path_parts)


def configure_hf_env(cfg: WhisperConfig) -> None:
    os.environ["HF_HOME"] = str(MODELS_DIR)
    if cfg.hf_endpoint:
        os.environ["HF_ENDPOINT"] = cfg.hf_endpoint
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")


def _resolve_model_ref(model_name: str) -> str:
    """Return local model directory if pre-downloaded, otherwise model_name."""
    local_dir = MODELS_DIR / f"faster-whisper-{model_name}"
    if (local_dir / "model.bin").is_file():
        return str(local_dir)
    return model_name


def get_whisper_model(cfg: WhisperConfig) -> tuple[Any, str | None]:
    """Lazy-load and cache WhisperModel; fallback to CPU small int8 if CUDA fails."""
    global _CACHED_MODEL, _CACHED_MODEL_SPEC

    configure_hf_env(cfg)
    _inject_nvidia_dlls()
    from faster_whisper import WhisperModel

    desired = (cfg.model, cfg.device, cfg.compute_type)
    with _MODEL_LOCK:
        if _CACHED_MODEL is not None and _CACHED_MODEL_SPEC == desired:
            return _CACHED_MODEL, None

        try:
            model_ref = _resolve_model_ref(cfg.model)
            logger.info("Loading WhisperModel %s (%s, %s) from %s...", cfg.model, cfg.device, cfg.compute_type, model_ref)
            model = WhisperModel(
                model_ref,
                device=cfg.device,
                compute_type=cfg.compute_type,
                download_root=str(MODELS_DIR),
            )
            _CACHED_MODEL = model
            _CACHED_MODEL_SPEC = desired
            return model, None
        except Exception as exc:
            if cfg.device == "cpu":
                raise
            logger.warning("CUDA Whisper load failed (%s), falling back to CPU small int8.", exc)
            fb_spec = ("small", "cpu", "int8")
            if _CACHED_MODEL is not None and _CACHED_MODEL_SPEC == fb_spec:
                return _CACHED_MODEL, f"CUDA 加载失败（{exc}），已回退至 CPU small int8。"
            fb_ref = _resolve_model_ref("small")
            model = WhisperModel(
                fb_ref,
                device="cpu",
                compute_type="int8",
                download_root=str(MODELS_DIR),
            )
            _CACHED_MODEL = model
            _CACHED_MODEL_SPEC = fb_spec
            return model, f"CUDA 加载失败（{exc}），已回退至 CPU small int8。"


def _decode_audio_ffmpeg(src: Path) -> Any:
    """Decode audio file to 16kHz mono float32 numpy array via ffmpeg (avoids PyAV version issues)."""
    import numpy as np

    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-i",
        str(src),
        "-ar",
        "16000",
        "-ac",
        "1",
        "-f",
        "f32le",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True, timeout=180)
    if proc.returncode != 0 or not proc.stdout:
        stderr_msg = proc.stderr.decode("utf-8", errors="replace")[-500:]
        raise RuntimeError(f"ffmpeg 解码音频失败：{stderr_msg}")
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def _run_transcribe_sync(
    audio_path: Path,
    cfg: WhisperConfig,
    duration_hint: int = 0,
    job_id: str | None = None,
) -> dict[str, Any]:
    model, fallback_note = get_whisper_model(cfg)
    lang = cfg.language.strip() or None
    kwargs: dict[str, Any] = {
        "vad_filter": True,
        "beam_size": 5,
        "initial_prompt": "以下是普通话的句子，使用简体中文和标点。",
    }
    if lang:
        kwargs["language"] = lang

    audio_array = _decode_audio_ffmpeg(audio_path)
    segments_iter, info = model.transcribe(audio_array, **kwargs)
    segments = _collect_segments(segments_iter, duration_hint, job_id)

    return {
        "source": "whisper",
        "language": getattr(info, "language", lang or "zh"),
        "note": fallback_note,
        "segments": segments,
    }


def _collect_segments(segments_iter: Any, duration_hint: int, job_id: str | None) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for seg in segments_iter:
        text = str(seg.text or "").strip()
        if text:
            out.append({"from": float(seg.start), "to": float(seg.end), "content": text})
        if job_id and duration_hint > 0:
            pct = min(99, int(seg.end / duration_hint * 100))
            with _JOBS_LOCK:
                if job_id in _JOBS:
                    _JOBS[job_id]["progress"] = f"{pct}% ({int(seg.end)}s/{duration_hint}s)"
    return out


def transcript_cache_path(bvid: str, cid: int) -> Path:
    return TRANSCRIPT_DIR / f"{bvid}_{cid}.json"


def load_cached_transcript(bvid: str, cid: int) -> dict[str, Any] | None:
    p = transcript_cache_path(bvid, cid)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def save_cached_transcript(bvid: str, cid: int, payload: dict[str, Any]) -> None:
    p = transcript_cache_path(bvid, cid)
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def submit_transcription_job(
    bvid: str,
    cid: int,
    audio_path: Path,
    cfg: WhisperConfig,
    meta: dict[str, Any],
) -> str:
    """Submit a background transcription job and return job_id."""
    job_id = uuid.uuid4().hex[:12]
    done_event = threading.Event()
    with _JOBS_LOCK:
        _JOBS[job_id] = {
            "status": "running",
            "progress": "0% (准备模型/音频中)",
            "result": None,
            "error": None,
            "meta": meta,
            "created_at": time.time(),
            "event": done_event,
        }

    def _worker() -> None:
        try:
            duration_hint = int(meta.get("duration") or 0)
            asr_res = _run_transcribe_sync(audio_path, cfg, duration_hint=duration_hint, job_id=job_id)
            full_payload = {
                "bvid": bvid,
                "cid": cid,
                "source": asr_res["source"],
                "language": asr_res["language"],
                "note": asr_res["note"],
                "segments": asr_res["segments"],
            }
            save_cached_transcript(bvid, cid, full_payload)
            with _JOBS_LOCK:
                _JOBS[job_id]["status"] = "done"
                _JOBS[job_id]["progress"] = "100%"
                _JOBS[job_id]["result"] = full_payload
        except Exception as exc:
            logger.exception("Transcription job %s failed", job_id)
            with _JOBS_LOCK:
                _JOBS[job_id]["status"] = "error"
                _JOBS[job_id]["error"] = str(exc)
        finally:
            done_event.set()

    _EXECUTOR.submit(_worker)
    return job_id


def wait_job(job_id: str, timeout_seconds: float) -> dict[str, Any] | None:
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if not job:
            return None
        event: threading.Event = job["event"]

    if timeout_seconds > 0:
        event.wait(timeout=timeout_seconds)

    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if not job:
            return None
        return {
            "status": job["status"],
            "progress": job["progress"],
            "result": job["result"],
            "error": job["error"],
            "meta": job["meta"],
        }
