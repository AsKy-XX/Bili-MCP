"""Configuration loader and generator for BiliMCP."""

from __future__ import annotations

import secrets
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import tomli_w

BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "config.toml"
CACHE_DIR = BASE_DIR / "cache"
AUDIO_DIR = CACHE_DIR / "audio"
TRANSCRIPT_DIR = CACHE_DIR / "transcripts"
MODELS_DIR = BASE_DIR / "models"
LOGS_DIR = BASE_DIR / "logs"


@dataclass
class ServerConfig:
    host: str = "127.0.0.1"
    port: int = 8765
    token: str = ""


@dataclass
class TunnelConfig:
    provider: str = "ngrok"
    ngrok_authtoken: str = ""
    ngrok_domain: str = ""


@dataclass
class BilibiliConfig:
    sessdata: str = ""


@dataclass
class WhisperConfig:
    model: str = "large-v3-turbo"
    device: str = "cuda"
    compute_type: str = "float16"
    language: str = "zh"
    hf_endpoint: str = "https://hf-mirror.com"


@dataclass
class AppConfig:
    server: ServerConfig = field(default_factory=ServerConfig)
    tunnel: TunnelConfig = field(default_factory=TunnelConfig)
    bilibili: BilibiliConfig = field(default_factory=BilibiliConfig)
    whisper: WhisperConfig = field(default_factory=WhisperConfig)


def ensure_directories() -> None:
    for d in (CACHE_DIR, AUDIO_DIR, TRANSCRIPT_DIR, MODELS_DIR, LOGS_DIR):
        d.mkdir(parents=True, exist_ok=True)


def load_or_create_config(path: Path = CONFIG_PATH) -> AppConfig:
    ensure_directories()
    if not path.exists():
        cfg = AppConfig(server=ServerConfig(token=secrets.token_urlsafe(24)))
        save_config(cfg, path)
        return cfg

    with path.open("rb") as f:
        raw = tomllib.load(f)

    srv_raw = raw.get("server") or {}
    tun_raw = raw.get("tunnel")
    bili_raw = raw.get("bilibili") or {}
    wh_raw = raw.get("whisper") or {}

    token = str(srv_raw.get("token") or "").strip()
    dirty = False
    if not token:
        token = secrets.token_urlsafe(24)
        dirty = True
    if tun_raw is None:
        tun_raw = {}
        dirty = True

    cfg = AppConfig(
        server=ServerConfig(
            host=str(srv_raw.get("host") or "127.0.0.1"),
            port=int(srv_raw.get("port") or 8765),
            token=token,
        ),
        tunnel=TunnelConfig(
            provider=str(tun_raw.get("provider") or "ngrok").strip().lower(),
            ngrok_authtoken=str(tun_raw.get("ngrok_authtoken") or "").strip(),
            ngrok_domain=str(tun_raw.get("ngrok_domain") or "").strip(),
        ),
        bilibili=BilibiliConfig(
            sessdata=str(bili_raw.get("sessdata") or "").strip(),
        ),
        whisper=WhisperConfig(
            model=str(wh_raw.get("model") or "large-v3-turbo"),
            device=str(wh_raw.get("device") or "cuda"),
            compute_type=str(wh_raw.get("compute_type") or "float16"),
            language=str(wh_raw.get("language") if "language" in wh_raw else "zh"),
            hf_endpoint=str(wh_raw.get("hf_endpoint") if "hf_endpoint" in wh_raw else "https://hf-mirror.com").strip(),
        ),
    )
    if dirty:
        save_config(cfg, path)
    return cfg


def save_config(cfg: AppConfig, path: Path = CONFIG_PATH) -> None:
    data = {
        "server": {
            "host": cfg.server.host,
            "port": cfg.server.port,
            "token": cfg.server.token,
        },
        "tunnel": {
            "provider": cfg.tunnel.provider,
            "ngrok_authtoken": cfg.tunnel.ngrok_authtoken,
            "ngrok_domain": cfg.tunnel.ngrok_domain,
        },
        "bilibili": {
            "sessdata": cfg.bilibili.sessdata,
        },
        "whisper": {
            "model": cfg.whisper.model,
            "device": cfg.whisper.device,
            "compute_type": cfg.whisper.compute_type,
            "language": cfg.whisper.language,
            "hf_endpoint": cfg.whisper.hf_endpoint,
        },
    }
    path.write_text(tomli_w.dumps(data), encoding="utf-8")
