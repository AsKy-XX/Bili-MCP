"""Direct HTTP model downloader with Range resume (bypasses hf-xet)."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import httpx

from config import MODELS_DIR, load_or_create_config

FILES = [
    "config.json",
    "preprocessor_config.json",
    "tokenizer.json",
    "vocabulary.json",
    "model.bin",
]

MIN_MODEL_BIN_BYTES = 1_500_000_000


def download_file(client: httpx.Client, url: str, dest: Path, max_retries: int = 5) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[SKIP] {dest.name} ({dest.stat().st_size:,} bytes)")
        return

    part = dest.with_name(dest.name + ".part")
    for attempt in range(1, max_retries + 1):
        downloaded = part.stat().st_size if part.exists() else 0
        headers: dict[str, str] = {}
        if downloaded > 0:
            headers["Range"] = f"bytes={downloaded}-"
            print(f"[RESUME] {dest.name} from {downloaded / (1024 * 1024):.1f} MB (attempt {attempt}/{max_retries})")
        else:
            print(f"[DOWNLOAD] {dest.name} from {url} (attempt {attempt}/{max_retries})")

        try:
            with client.stream("GET", url, headers=headers) as resp:
                if resp.status_code == 416:
                    # Already complete on disk
                    part.replace(dest)
                    return
                resp.raise_for_status()

                # If server ignored Range and returned 200, restart from 0
                if resp.status_code == 200 and downloaded > 0:
                    downloaded = 0
                    mode = "wb"
                else:
                    mode = "ab" if downloaded > 0 else "wb"

                total = resp.headers.get("Content-Length")
                total_bytes = (int(total) + downloaded) if (total and resp.status_code == 206) else (int(total) if total else None)
                last_report = downloaded

                with part.open(mode) as f:
                    for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                        if not chunk:
                            continue
                        f.write(chunk)
                        downloaded += len(chunk)
                        if downloaded - last_report >= 50 * 1024 * 1024:
                            last_report = downloaded
                            if total_bytes:
                                pct = downloaded / total_bytes * 100
                                print(f"  {dest.name}: {downloaded / (1024 * 1024):.1f} / {total_bytes / (1024 * 1024):.1f} MB ({pct:.1f}%)")
                            else:
                                print(f"  {dest.name}: {downloaded / (1024 * 1024):.1f} MB")

            part.replace(dest)
            print(f"[DONE] {dest.name} ({dest.stat().st_size:,} bytes)")
            return
        except Exception as exc:
            print(f"[WARN] {dest.name} attempt {attempt} failed: {exc}")
            if attempt >= max_retries:
                raise
            time.sleep(2 * attempt)


def main() -> int:
    parser = argparse.ArgumentParser(description="Download faster-whisper model files via HTTP.")
    parser.add_argument("--repo", default="mobiuslabsgmbh/faster-whisper-large-v3-turbo")
    parser.add_argument("--dest", default=str(MODELS_DIR / "faster-whisper-large-v3-turbo"))
    args = parser.parse_args()

    cfg = load_or_create_config()
    endpoint = (cfg.whisper.hf_endpoint or "https://huggingface.co").rstrip("/")
    dest_dir = Path(args.dest)
    dest_dir.mkdir(parents=True, exist_ok=True)

    print(f"Endpoint: {endpoint}")
    print(f"Repo:     {args.repo}")
    print(f"Dest:     {dest_dir}")

    timeout = httpx.Timeout(connect=30.0, read=120.0, write=30.0, pool=30.0)
    with httpx.Client(follow_redirects=True, timeout=timeout) as client:
        for fname in FILES:
            url = f"{endpoint}/{args.repo}/resolve/main/{fname}"
            download_file(client, url, dest_dir / fname)

    model_bin = dest_dir / "model.bin"
    size = model_bin.stat().st_size if model_bin.exists() else 0
    if size <= MIN_MODEL_BIN_BYTES:
        print(f"[ERROR] model.bin size {size} bytes is smaller than expected (> {MIN_MODEL_BIN_BYTES})", file=sys.stderr)
        return 1

    print(f"[SUCCESS] All files ready in {dest_dir} (model.bin={size / (1024**3):.2f} GB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
