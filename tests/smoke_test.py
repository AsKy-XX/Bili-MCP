"""End-to-end smoke tests for BiliMCP (local & public tunnel)."""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from pathlib import Path

import httpx
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import load_or_create_config


def _extract_text(result) -> str:
    parts: list[str] = []
    for item in result.content:
        text = getattr(item, "text", None)
        if text:
            parts.append(text)
    return "\n".join(parts)


async def run_tests(mcp_url: str, mode: str) -> None:
    print(f"[TEST] Target MCP URL: {mcp_url}")

    # 1. Test invalid token -> 404
    base, suffix = mcp_url.rsplit("/", 2)[0], "mcp"
    bad_url = f"{base}/invalid-token-xyz/{suffix}"
    async with httpx.AsyncClient(timeout=15.0) as hc:
        bad_resp = await hc.post(
            bad_url,
            json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        )
        print(f"[PASS] Invalid token check: HTTP {bad_resp.status_code}")
        assert bad_resp.status_code == 404, f"Expected 404 for wrong token, got {bad_resp.status_code}"

    # 2. Connect via Streamable HTTP MCP client
    async with streamable_http_client(mcp_url) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            tools_res = await session.list_tools()
            tool_names = sorted(t.name for t in tools_res.tools)
            print(f"[PASS] list_tools: {tool_names}")
            assert "get_bilibili_video" in tool_names
            assert "get_transcription_result" in tool_names

            # Case 1: Multi-page URL with ?p=2 (metadata + comments)
            r1 = await session.call_tool(
                "get_bilibili_video",
                {
                    "url": "https://www.bilibili.com/video/BV14wmdzKEwX?p=2",
                    "include_comments": True,
                    "transcribe_if_no_subtitle": False,
                },
            )
            t1 = _extract_text(r1)
            assert "第 2/2 P" in t1, f"Expected page 2/2 in output, got:\n{t1[:400]}"
            print(f"[PASS] Case 1 (?p=2 metadata & comments): {len(t1)} chars")

            if mode == "tunnel":
                print("[PASS] Tunnel smoke test completed!")
                return

            # Case 2: Short video transcription via faster-whisper CUDA
            t_start = time.time()
            r2 = await session.call_tool(
                "get_bilibili_video",
                {"url": "BV1uDmRzCEyV", "include_comments": True, "transcribe_if_no_subtitle": True},
            )
            t2 = _extract_text(r2)
            # If background job was returned, poll until done
            if "get_transcription_result(job_id=" in t2:
                import re
                m = re.search(r'job_id="([a-f0-9]+)"', t2)
                assert m, f"Missing job_id in: {t2}"
                job_id = m.group(1)
                print(f"[INFO] Background job started: {job_id}, polling...")
                for _ in range(10):
                    r_poll = await session.call_tool(
                        "get_transcription_result",
                        {"job_id": job_id, "wait_seconds": 30},
                    )
                    t2 = _extract_text(r_poll)
                    if "仍在进行中" not in t2:
                        break
            elapsed2 = time.time() - t_start
            assert "视频文稿" in t2 and "本地 Whisper 转写" in t2, f"Unexpected ASR output:\n{t2[:500]}"
            assert "CUDA 加载失败" not in t2, f"CUDA fallback triggered unexpectedly:\n{t2[:500]}"
            print(f"[PASS] Case 2 (Whisper CUDA ASR): {len(t2)} chars in {elapsed2:.1f}s")
            print("--- Transcript Preview ---")
            print(t2[:400])
            print("--------------------------")

            # Case 3: Cache hit check
            t_start = time.time()
            r3 = await session.call_tool(
                "get_bilibili_video",
                {"url": "BV1uDmRzCEyV", "include_comments": False, "transcribe_if_no_subtitle": True},
            )
            t3 = _extract_text(r3)
            elapsed3 = time.time() - t_start
            assert "缓存" in t3, f"Expected cache hit, got:\n{t3[:400]}"
            assert elapsed3 < 5.0, f"Cache hit took too long: {elapsed3:.1f}s"
            print(f"[PASS] Case 3 (Transcript cache hit): {elapsed3:.2f}s")

            # Case 4: Invalid BV id -> clean Chinese error
            r4 = await session.call_tool(
                "get_bilibili_video",
                {"url": "BV1invalid0000"},
            )
            t4 = _extract_text(r4)
            assert "失败" in t4 or "不存在" in t4, f"Expected readable error, got:\n{t4}"
            print(f"[PASS] Case 4 (Invalid BV error): {t4}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="", help="Override MCP endpoint URL")
    parser.add_argument("--mode", choices=["full", "tunnel"], default="full")
    args = parser.parse_args()

    url = args.url.strip()
    if not url:
        cfg = load_or_create_config()
        url = f"http://{cfg.server.host}:{cfg.server.port}/{cfg.server.token}/mcp"

    asyncio.run(run_tests(url, args.mode))


if __name__ == "__main__":
    main()
