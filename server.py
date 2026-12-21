"""BiliMCP Streamable HTTP server for Gemini web Custom Connector."""

from __future__ import annotations

import asyncio
import datetime
import logging
import os
import sys
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
os.environ.setdefault("HF_HOME", str(BASE_DIR / "models"))

from mcp.server.mcpserver import MCPServer
from mcp.server.transport_security import TransportSecuritySettings

from asr import (
    configure_hf_env,
    load_cached_transcript,
    submit_transcription_job,
    wait_job,
)
from bili import BiliClient, BiliError, VideoInfo
from config import AUDIO_DIR, LOGS_DIR, ensure_directories, load_or_create_config

ensure_directories()
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.FileHandler(LOGS_DIR / "server.log", encoding="utf-8"),
        logging.StreamHandler(sys.stderr),
    ],
)
logger = logging.getLogger("bilimcp.server")

CFG = load_or_create_config()
configure_hf_env(CFG.whisper)

MAX_TRANSCRIPT_CHARS = 80_000

mcp = MCPServer(
    name="BiliMCP",
    instructions=(
        "当用户提供 B 站（bilibili.com、b23.tv、BV号或av号）视频链接时，"
        "调用 get_bilibili_video 获取视频元信息、字幕或本地语音转写文稿以及热门评论，并基于返回内容为用户做结构化总结。"
    ),
)


def _fmt_ts(seconds: float) -> str:
    sec = max(0, int(seconds))
    m, s = divmod(sec, 60)
    h, m = divmod(m, 60)
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def _format_segments(segments: list[dict[str, Any]], max_chars: int = MAX_TRANSCRIPT_CHARS) -> tuple[str, bool]:
    """Merge segments into ~30s timestamped lines and enforce character cap."""
    if not segments:
        return "", False

    lines: list[str] = []
    bucket_start: float | None = None
    bucket_texts: list[str] = []

    for seg in segments:
        start = float(seg.get("from", 0.0))
        text = str(seg.get("content") or "").strip()
        if not text:
            continue
        if bucket_start is None:
            bucket_start = start
        if start - bucket_start >= 30.0 and bucket_texts:
            lines.append(f"[{_fmt_ts(bucket_start)}] {' '.join(bucket_texts)}")
            bucket_start = start
            bucket_texts = [text]
        else:
            bucket_texts.append(text)

    if bucket_start is not None and bucket_texts:
        lines.append(f"[{_fmt_ts(bucket_start)}] {' '.join(bucket_texts)}")

    joined = "\n".join(lines)
    if len(joined) > max_chars:
        joined = joined[:max_chars] + "\n\n...(文稿过长，已截断至 80,000 字符)"
        return joined, True
    return joined, False


def _format_header(info: VideoInfo) -> str:
    pub_str = (
        datetime.datetime.fromtimestamp(info.pubdate).strftime("%Y-%m-%d %H:%M")
        if info.pubdate
        else "未知"
    )
    page_info = (
        f"第 {info.page}/{info.total_pages} P：{info.page_title}"
        if info.total_pages > 1
        else "单 P"
    )
    lines = [
        f"# {info.title}",
        "",
        "## 视频信息",
        f"- **BV/AV 号**：{info.bvid} / av{info.aid}（{page_info}）",
        f"- **UP 主**：{info.owner_name}",
        f"- **发布时间**：{pub_str}",
        f"- **时长**：{_fmt_ts(info.duration)}（{info.duration} 秒）",
        (
            f"- **数据统计**：播放 {info.stat.get('view', 0):,} | "
            f"点赞 {info.stat.get('like', 0):,} | "
            f"投币 {info.stat.get('coin', 0):,} | "
            f"收藏 {info.stat.get('favorite', 0):,} | "
            f"弹幕 {info.stat.get('danmaku', 0):,} | "
            f"评论 {info.stat.get('reply', 0):,}"
        ),
    ]
    if info.tags:
        lines.append(f"- **标签**：{', '.join(info.tags[:15])}")
    if info.desc:
        lines.extend(["", "## 视频简介", info.desc])
    return "\n".join(lines)


def _format_comments(comments: list[dict[str, Any]]) -> str:
    if not comments:
        return ""
    lines = ["", "## 热门评论"]
    for idx, c in enumerate(comments, start=1):
        msg = c["message"].replace("\n", " ")
        lines.append(f"{idx}. **{c['user']}**（👍 {c['like']}）：{msg}")
    return "\n".join(lines)


def _format_transcript_section(source_label: str, segments: list[dict[str, Any]], note: str | None = None) -> str:
    body, _ = _format_segments(segments)
    lines = ["", "## 视频文稿", f"- **文本来源**：{source_label}"]
    if note:
        lines.append(f"- **说明**：{note}")
    lines.append("")
    lines.append(body if body else "（未提取到有效语音或字幕内容）")
    return "\n".join(lines)


@mcp.tool()
async def get_bilibili_video(
    url: str,
    page: int | None = None,
    include_comments: bool = True,
    transcribe_if_no_subtitle: bool = True,
) -> str:
    """获取 B 站（Bilibili）视频信息、字幕或本地语音转写文稿以及热门评论，用于总结视频内容。
    Fetch Bilibili video metadata, subtitles (or local faster-whisper ASR transcript if no subtitle exists), and top comments.
    Use this tool whenever the user shares a bilibili.com URL, b23.tv short link, BV id, or av id.

    Args:
        url: B 站视频链接、b23.tv 短链、分享文本，或 BV/av 号（如 BV1xx... / av12345）。
        page: 可选分 P 编号（从 1 开始），不传则自动读取链接中的 ?p=N 或默认第 1 P。
        include_comments: 是否附带前 10 条热门评论，默认 True。
        transcribe_if_no_subtitle: 无字幕时是否下载音频并使用本地 Whisper 转写，默认 True。
    """
    client = BiliClient(sessdata=CFG.bilibili.sessdata, audio_dir=AUDIO_DIR)
    try:
        info = await client.get_video_info(url, page_override=page)
        comments = await client.get_hot_comments(info.aid, limit=10) if include_comments else []

        parts = [_format_header(info)]

        # 1. Check transcript cache
        cached = load_cached_transcript(info.bvid, info.cid)
        if cached and cached.get("segments"):
            src = f"本地 Whisper 转写（缓存，语言：{cached.get('language', 'zh')}）"
            parts.append(_format_transcript_section(src, cached["segments"], cached.get("note")))
            if comments:
                parts.append(_format_comments(comments))
            parts.append("\n---\n请基于以上内容为用户做结构化总结。")
            return "\n".join(parts)

        # 2. Try official / CC / AI subtitles
        sub_label, segments = await client.get_subtitle(info.bvid, info.cid)
        if segments:
            parts.append(_format_transcript_section(f"B 站字幕（{sub_label}）", segments))
            if comments:
                parts.append(_format_comments(comments))
            parts.append("\n---\n请基于以上内容为用户做结构化总结。")
            return "\n".join(parts)

        # 3. Fallback to local faster-whisper ASR
        if not transcribe_if_no_subtitle:
            parts.append("\n## 视频文稿\n- **文本来源**：无（该视频未提供公开字幕，且已禁用语音转写）")
            if comments:
                parts.append(_format_comments(comments))
            parts.append("\n---\n请基于以上内容为用户做结构化总结。")
            return "\n".join(parts)

        audio_path = await client.download_audio(info.bvid, info.cid)
        meta = {
            "bvid": info.bvid,
            "aid": info.aid,
            "cid": info.cid,
            "title": info.title,
            "duration": info.duration,
            "header": _format_header(info),
            "comments_text": _format_comments(comments) if comments else "",
        }
        job_id = submit_transcription_job(info.bvid, info.cid, audio_path, CFG.whisper, meta)
        job_state = await asyncio.to_thread(wait_job, job_id, 40.0)

        if job_state and job_state["status"] == "done" and job_state["result"]:
            res = job_state["result"]
            src = f"本地 Whisper 转写（{CFG.whisper.model}，语言：{res.get('language', 'zh')}）"
            parts.append(_format_transcript_section(src, res["segments"], res.get("note")))
            if comments:
                parts.append(_format_comments(comments))
            parts.append("\n---\n请基于以上内容为用户做结构化总结。")
            return "\n".join(parts)

        if job_state and job_state["status"] == "error":
            parts.append(f"\n## 视频文稿\n- **文本来源**：转写失败（{job_state['error']}）")
            if comments:
                parts.append(_format_comments(comments))
            parts.append("\n---\n请基于以上可用信息为用户做总结并说明转写失败原因。")
            return "\n".join(parts)

        # Still running after 40s
        progress = job_state["progress"] if job_state else "处理中"
        parts.append(
            f"\n## 视频文稿\n"
            f"- **文本来源**：无公开字幕，正在进行本地 Whisper 语音转写\n"
            f"- **任务 ID**：`{job_id}`（当前进度：{progress}）\n"
            f"- **下一步**：转写进行中，请稍后用 `get_transcription_result(job_id=\"{job_id}\")` 再次调用获取完整文稿。"
        )
        if comments:
            parts.append(_format_comments(comments))
        return "\n".join(parts)

    except BiliError as exc:
        return f"获取 B 站视频失败：{exc}"
    except Exception as exc:
        logger.exception("Unexpected error in get_bilibili_video")
        return f"处理 B 站视频时发生内部错误：{exc}"
    finally:
        await client.aclose()


@mcp.tool()
async def get_transcription_result(job_id: str, wait_seconds: int = 30) -> str:
    """查询后台语音转写任务的结果。当 get_bilibili_video 返回 job_id 提示转写进行中时调用此工具。
    Poll or wait for a background Whisper transcription job started by get_bilibili_video.

    Args:
        job_id: get_bilibili_video 返回的任务 ID。
        wait_seconds: 最多等待的秒数（0~60），默认 30 秒。
    """
    clamped = max(0, min(60, int(wait_seconds)))
    job_state = await asyncio.to_thread(wait_job, job_id.strip(), float(clamped))
    if not job_state:
        return f"未找到转写任务 `{job_id}`（可能服务已重启，请重新调用 get_bilibili_video）。"

    if job_state["status"] == "running":
        return (
            f"转写任务 `{job_id}` 仍在进行中（当前进度：{job_state['progress']}）。\n"
            f"请稍后再次调用 `get_transcription_result(job_id=\"{job_id}\")`。"
        )

    if job_state["status"] == "error":
        return f"转写任务 `{job_id}` 失败：{job_state['error']}"

    res = job_state["result"] or {}
    meta = job_state["meta"] or {}
    parts = [meta.get("header", f"# {meta.get('title', '未知视频')}")]
    src = f"本地 Whisper 转写（{CFG.whisper.model}，语言：{res.get('language', 'zh')}）"
    parts.append(_format_transcript_section(src, res.get("segments") or [], res.get("note")))
    if meta.get("comments_text"):
        parts.append(meta["comments_text"])
    parts.append("\n---\n请基于以上内容为用户做结构化总结。")
    return "\n".join(parts)


if __name__ == "__main__":
    logger.info(
        "Starting BiliMCP Streamable HTTP server on http://%s:%d/<token>/mcp",
        CFG.server.host,
        CFG.server.port,
    )
    mcp.run(
        transport="streamable-http",
        host=CFG.server.host,
        port=CFG.server.port,
        streamable_http_path=f"/{CFG.server.token}/mcp",
        json_response=True,
        stateless_http=True,
        transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
    )
