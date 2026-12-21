"""Launcher that starts the local BiliMCP server and exposes it via ngrok (or cloudflared/none)."""

from __future__ import annotations

import logging
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
os.environ.setdefault("UV_CACHE_DIR", str(BASE_DIR / ".uv" / "cache"))
os.environ.setdefault("UV_PYTHON_INSTALL_DIR", str(BASE_DIR / ".uv" / "python"))
os.environ.setdefault("HF_HOME", str(BASE_DIR / "models"))

from config import CONFIG_PATH, LOGS_DIR, AppConfig, ensure_directories, load_or_create_config, save_config

TUNNEL_RE = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com")


def _setup_logging() -> logging.Logger:
    ensure_directories()
    log_path = LOGS_DIR / "launcher.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(log_path, encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )
    return logging.getLogger("bilimcp.launcher")


def _wait_for_port(host: str, port: int, timeout: float = 25.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(0.5)
            if sock.connect_ex((host, port)) == 0:
                return True
        time.sleep(0.3)
    return False


def _copy_to_clipboard(text: str) -> bool:
    try:
        subprocess.run(["clip"], input=text.encode("utf-8"), check=True)
        return True
    except Exception:
        return False


def _terminate_proc(proc: subprocess.Popen[Any] | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=5)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def _find_cloudflared() -> str | None:
    exe = shutil.which("cloudflared")
    if exe:
        return exe
    candidates = [
        Path(r"C:\Program Files (x86)\cloudflared\cloudflared.exe"),
        Path(r"C:\Program Files\cloudflared\cloudflared.exe"),
        Path.home() / "AppData" / "Local" / "Microsoft" / "WinGet" / "Links" / "cloudflared.exe",
    ]
    for p in candidates:
        if p.is_file():
            return str(p)
    return None


def _ensure_ngrok_authtoken(cfg: AppConfig, logger: logging.Logger) -> str | None:
    token = cfg.tunnel.ngrok_authtoken or os.environ.get("NGROK_AUTHTOKEN", "").strip()
    if token:
        return token

    print(
        "\n"
        + "=" * 68
        + "\n"
        + "  首次使用 ngrok 需要填写免费 Authtoken：\n"
        + "  1. 打开 https://dashboard.ngrok.com/get-started/your-authtoken\n"
        + "     （可用 Google / GitHub 账号一键免费登录）\n"
        + "  2. 复制页面里的 Your Authtoken\n"
        + "  3. 可选：在左侧 Domains 页面免费领取 1 个永久固定域名\n"
        + f"     之后填进 {CONFIG_PATH} 的 ngrok_domain 即可永久固定 URL\n"
        + "=" * 68,
        flush=True,
    )

    if not sys.stdin.isatty():
        logger.error("未配置 ngrok_authtoken，请在 config.toml 的 [tunnel] 下填写 ngrok_authtoken 后重试。")
        return None

    try:
        entered = input("\n请直接粘贴你的 ngrok Authtoken（回车保存并启动，直接回车退出）: ").strip()
    except EOFError:
        return None

    if not entered:
        logger.error("未输入 ngrok Authtoken，已取消启动。")
        return None

    cfg.tunnel.ngrok_authtoken = entered
    try:
        dom = input("可选：粘贴你的 ngrok 免费固定域名（如 xxx.ngrok-free.app，没有可直接回车跳过）: ").strip()
        if dom:
            dom = dom.removeprefix("https://").removeprefix("http://").rstrip("/")
            cfg.tunnel.ngrok_domain = dom
    except EOFError:
        pass

    save_config(cfg)
    logger.info("已将 ngrok 配置保存到 config.toml。")
    return entered


def _print_banner(full_url: str, copied: bool, is_static: bool, provider: str) -> None:
    if provider == "none":
        note = "  提示：当前为仅本地模式（未开启公网隧道）。"
    elif is_static:
        note = "  提示：已使用固定域名，重启后 URL 保持不变。"
    else:
        note = "  提示：当前为随机临时域名，重启后 URL 会变化（建议在 ngrok 后台免费领一个固定域名填进 config.toml）。"
    banner = (
        "\n"
        + "=" * 70
        + "\n"
        + "  BiliMCP 已启动！请复制下方连接器 URL 到 Gemini 网页端：\n"
        + "  路径：gemini.google.com -> 关联应用 -> + 自定义\n\n"
        + f"  {full_url}\n\n"
        + ("  (已自动复制到剪贴板，也可随时查看 current_url.txt)\n" if copied else "  (已保存到 current_url.txt)\n")
        + note
        + "\n"
        + "  保持本窗口开启即可使用；按 Ctrl+C 停止服务。\n"
        + "=" * 70
        + "\n"
    )
    print(banner, flush=True)


def main() -> int:
    logger = _setup_logging()
    cfg = load_or_create_config()
    provider = cfg.tunnel.provider

    ngrok_token: str | None = None
    if provider == "ngrok":
        ngrok_token = _ensure_ngrok_authtoken(cfg, logger)
        if not ngrok_token:
            return 1

    server_proc: subprocess.Popen[str] | None = None
    cf_proc: subprocess.Popen[str] | None = None
    ngrok_mod: Any = None
    ngrok_listener: Any = None
    stop_event = threading.Event()

    def _handle_sig(_signum: int, _frame: object) -> None:
        stop_event.set()

    signal.signal(signal.SIGINT, _handle_sig)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_sig)

    try:
        logger.info("正在启动本地 BiliMCP 服务 (http://%s:%d)...", cfg.server.host, cfg.server.port)
        server_proc = subprocess.Popen(
            [sys.executable, "-u", str(BASE_DIR / "server.py")],
            cwd=str(BASE_DIR),
            env=os.environ.copy(),
        )

        if not _wait_for_port(cfg.server.host, cfg.server.port, timeout=25.0):
            logger.error("本地 MCP 服务在 25 秒内未就绪，请查看 logs\\server.log。")
            return 1

        tunnel_url: str | None = None
        is_static = False

        if provider == "ngrok":
            import ngrok as _ngrok

            ngrok_mod = _ngrok
            logger.info("本地服务已就绪，正在通过 ngrok 建立公网 HTTPS 隧道...")
            opts: dict[str, Any] = {"authtoken": ngrok_token}
            if cfg.tunnel.ngrok_domain:
                opts["domain"] = cfg.tunnel.ngrok_domain
                is_static = True
            ngrok_listener = _ngrok.forward(f"http://{cfg.server.host}:{cfg.server.port}", **opts)
            tunnel_url = str(ngrok_listener.url()).rstrip("/")

        elif provider == "cloudflared":
            cf_exe = _find_cloudflared()
            if not cf_exe:
                logger.error("未找到 cloudflared，请先安装 Cloudflare.cloudflared 或在 config.toml 中改用 ngrok。")
                return 1
            logger.info("本地服务已就绪，正在启动 Cloudflare Quick Tunnel...")
            cf_log_path = LOGS_DIR / "cloudflared.log"
            cf_proc = subprocess.Popen(
                [
                    cf_exe,
                    "tunnel",
                    "--url",
                    f"http://{cfg.server.host}:{cfg.server.port}",
                    "--protocol",
                    "http2",
                    "--no-autoupdate",
                ],
                cwd=str(BASE_DIR),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
            url_ready = threading.Event()

            def _read_cf() -> None:
                nonlocal tunnel_url
                assert cf_proc is not None and cf_proc.stdout is not None
                with cf_log_path.open("a", encoding="utf-8") as cf_log:
                    for line in cf_proc.stdout:
                        cf_log.write(line)
                        cf_log.flush()
                        if tunnel_url is None:
                            m = TUNNEL_RE.search(line)
                            if m:
                                tunnel_url = m.group(0)
                                url_ready.set()

            threading.Thread(target=_read_cf, daemon=True).start()
            if not url_ready.wait(timeout=30.0):
                logger.error("等待 cloudflared 分配公网域名超时，请检查网络连接或改用 ngrok。")
                return 1

        elif provider == "none":
            tunnel_url = f"http://{cfg.server.host}:{cfg.server.port}"
            is_static = True
        else:
            logger.error("未知的 tunnel.provider=%s（仅支持 ngrok / cloudflared / none）。", provider)
            return 1

        assert tunnel_url is not None
        full_url = f"{tunnel_url}/{cfg.server.token}/mcp"
        (BASE_DIR / "current_url.txt").write_text(full_url + "\n", encoding="utf-8")
        copied = _copy_to_clipboard(full_url)
        _print_banner(full_url, copied, is_static, provider)

        while not stop_event.is_set():
            if server_proc.poll() is not None:
                logger.error("本地 MCP 服务意外退出（exit=%s），请查看 logs\\server.log。", server_proc.returncode)
                return 1
            if cf_proc is not None and cf_proc.poll() is not None:
                logger.error("cloudflared 隧道意外退出（exit=%s），请查看 logs\\cloudflared.log。", cf_proc.returncode)
                return 1
            time.sleep(1.0)

        logger.info("正在停止服务...")
        return 0
    finally:
        if ngrok_mod is not None:
            try:
                if ngrok_listener is not None:
                    ngrok_mod.disconnect(ngrok_listener.url())
                ngrok_mod.kill()
            except Exception:
                pass
        _terminate_proc(cf_proc)
        _terminate_proc(server_proc)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        ensure_directories()
        err_text = traceback.format_exc()
        (LOGS_DIR / "launcher.log").write_text(err_text, encoding="utf-8")
        print(f"\n[错误] BiliMCP 启动失败：{exc}\n详细日志：{LOGS_DIR / 'launcher.log'}", flush=True)
        sys.exit(1)
