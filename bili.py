"""Bilibili API client with WBI signing, subtitle fetching, audio download, and comments."""

from __future__ import annotations

import hashlib
import re
import time
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0.0.0 Safari/537.36"
)

MIXIN_KEY_ENC_TAB = [
    46, 47, 18, 2, 53, 8, 23, 32, 15, 50, 10, 31, 58, 3, 45, 35,
    27, 43, 5, 49, 33, 9, 42, 19, 29, 28, 14, 39, 12, 38, 41, 13,
    37, 48, 7, 16, 24, 55, 40, 61, 26, 17, 0, 1, 60, 51, 30, 4,
    22, 25, 54, 21, 56, 59, 6, 63, 57, 62, 11, 36, 20, 34, 44, 52,
]

BV_PATTERN = re.compile(r"(BV[0-9A-Za-z]{10})")
AV_PATTERN = re.compile(r"(?<![A-Za-z0-9])av(\d+)", re.IGNORECASE)
URL_PATTERN = re.compile(r"https?://[^\s<>\"'）】]+")


class BiliError(Exception):
    """Readable error raised for Bilibili API or parsing failures."""


@dataclass
class VideoPage:
    cid: int
    page: int
    part: str
    duration: int


@dataclass
class VideoInfo:
    bvid: str
    aid: int
    cid: int
    page: int
    page_title: str
    total_pages: int
    title: str
    desc: str
    owner_name: str
    pubdate: int
    duration: int
    stat: dict[str, int]
    tags: list[str] = field(default_factory=list)
    pages: list[VideoPage] = field(default_factory=list)


def _av_to_bv(aid: int) -> str:
    """Fallback only if needed; view API supports aid directly too."""
    return str(aid)


def _format_api_error(code: int, message: str, has_sessdata: bool) -> str:
    if code == -404 or code == 62002:
        return f"视频不存在或已被删除/设为私密（code={code}）。"
    if code == -352:
        hint = "建议在 config.toml 中填写 B 站 SESSDATA Cookie 后重试。" if not has_sessdata else "请检查 SESSDATA 是否已过期。"
        return f"触发 B 站风控校验（code=-352）。{hint}"
    if code == -412:
        return "请求被 B 站暂时拦截（code=-412），请稍后再试。"
    if code == -403:
        return "无权访问该视频（code=-403，可能需要大会员或登录态）。"
    return f"B 站接口返回错误（code={code}）：{message or '未知错误'}"


class BiliClient:
    """Async client for Bilibili public/WBI endpoints."""

    def __init__(self, sessdata: str = "", audio_dir: Path | None = None) -> None:
        self.sessdata = sessdata.strip()
        self.audio_dir = audio_dir or Path("cache/audio")
        self.audio_dir.mkdir(parents=True, exist_ok=True)
        self._img_key: str = ""
        self._sub_key: str = ""
        self._wbi_fetched_at: float = 0.0
        self._buvid3_fetched: bool = False

        cookies: dict[str, str] = {}
        if self.sessdata:
            cookies["SESSDATA"] = self.sessdata

        self._client = httpx.AsyncClient(
            headers={
                "User-Agent": USER_AGENT,
                "Referer": "https://www.bilibili.com/",
                "Origin": "https://www.bilibili.com",
            },
            cookies=cookies,
            follow_redirects=True,
            timeout=httpx.Timeout(20.0, read=60.0),
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def _ensure_buvid3(self) -> None:
        if self._buvid3_fetched:
            return
        try:
            resp = await self._client.get("https://api.bilibili.com/x/frontend/finger/spi")
            data = resp.json()
            if data.get("code") == 0:
                b3 = data.get("data", {}).get("b_3")
                b4 = data.get("data", {}).get("b_4")
                if b3:
                    self._client.cookies.set("buvid3", b3, domain=".bilibili.com")
                if b4:
                    self._client.cookies.set("buvid4", b4, domain=".bilibili.com")
        except Exception:
            pass
        finally:
            self._buvid3_fetched = True

    async def _ensure_wbi_keys(self) -> tuple[str, str]:
        now = time.time()
        if self._img_key and self._sub_key and (now - self._wbi_fetched_at < 3600):
            return self._img_key, self._sub_key

        await self._ensure_buvid3()
        resp = await self._client.get("https://api.bilibili.com/x/web-interface/nav")
        resp.raise_for_status()
        payload = resp.json()
        wbi_img = payload.get("data", {}).get("wbi_img") or {}
        img_url = wbi_img.get("img_url", "")
        sub_url = wbi_img.get("sub_url", "")
        if not img_url or not sub_url:
            raise BiliError("无法获取 B 站 WBI 签名密钥。")
        self._img_key = img_url.rsplit("/", 1)[-1].split(".")[0]
        self._sub_key = sub_url.rsplit("/", 1)[-1].split(".")[0]
        self._wbi_fetched_at = now
        return self._img_key, self._sub_key

    async def _sign_wbi(self, params: dict[str, Any]) -> dict[str, str]:
        img_key, sub_key = await self._ensure_wbi_keys()
        orig = img_key + sub_key
        mixin_key = "".join(orig[i] for i in MIXIN_KEY_ENC_TAB)[:32]

        signed: dict[str, str] = {}
        for k, v in params.items():
            if v is None:
                continue
            cleaned = "".join(ch for ch in str(v) if ch not in "!'()*")
            signed[k] = cleaned
        signed["wts"] = str(round(time.time()))

        sorted_items = sorted(signed.items())
        query = urllib.parse.urlencode(sorted_items)
        w_rid = hashlib.md5((query + mixin_key).encode("utf-8")).hexdigest()
        signed["w_rid"] = w_rid
        return signed

    async def parse_input(self, raw_input: str, page_override: int | None = None) -> tuple[str | None, int | None, int]:
        """Resolve a Bilibili URL, b23.tv short link, BV id, or av id to (bvid, aid, page)."""
        text = raw_input.strip()
        if not text:
            raise BiliError("请提供有效的 B 站视频链接、b23.tv 短链或 BV/av 号。")

        # Extract URL if user pasted a sharing text like "【标题】 https://b23.tv/xxx"
        url_match = URL_PATTERN.search(text)
        target_url = url_match.group(0) if url_match else text

        page = 1
        if "://" in target_url or "b23.tv" in target_url or "bilibili.com" in target_url:
            if not target_url.startswith("http"):
                target_url = "https://" + target_url
            parsed = urllib.parse.urlparse(target_url)
            if "b23.tv" in parsed.netloc.lower() or "bili2233.cn" in parsed.netloc.lower():
                try:
                    resp = await self._client.get(target_url, follow_redirects=True)
                    target_url = str(resp.url)
                    parsed = urllib.parse.urlparse(target_url)
                except httpx.HTTPError as exc:
                    raise BiliError(f"解析短链失败：{exc}") from exc

            qs = urllib.parse.parse_qs(parsed.query)
            if "p" in qs and qs["p"]:
                try:
                    page = max(1, int(qs["p"][0]))
                except ValueError:
                    pass

        if page_override is not None and page_override >= 1:
            page = page_override

        bv_match = BV_PATTERN.search(target_url) or BV_PATTERN.search(text)
        if bv_match:
            return bv_match.group(1), None, page

        av_match = AV_PATTERN.search(target_url) or AV_PATTERN.search(text)
        if av_match:
            return None, int(av_match.group(1)), page

        raise BiliError("未能识别 B 站视频 ID，请提供包含 BV 号、av 号或 b23.tv 短链的地址。")

    async def get_video_info(self, raw_input: str, page_override: int | None = None) -> VideoInfo:
        await self._ensure_buvid3()
        bvid, aid, page = await self.parse_input(raw_input, page_override)

        params: dict[str, Any] = {"bvid": bvid} if bvid else {"aid": aid}
        resp = await self._client.get("https://api.bilibili.com/x/web-interface/view", params=params)
        resp.raise_for_status()
        payload = resp.json()
        code = payload.get("code", -1)
        if code != 0:
            raise BiliError(_format_api_error(code, payload.get("message", ""), bool(self.sessdata)))

        data = payload["data"]
        bvid = data["bvid"]
        aid = int(data["aid"])

        pages: list[VideoPage] = []
        for idx, p in enumerate(data.get("pages") or [], start=1):
            pages.append(
                VideoPage(
                    cid=int(p["cid"]),
                    page=int(p.get("page", idx)),
                    part=str(p.get("part") or f"P{idx}"),
                    duration=int(p.get("duration") or 0),
                )
            )
        if not pages:
            pages.append(VideoPage(cid=int(data["cid"]), page=1, part=data.get("title", ""), duration=int(data.get("duration", 0))))

        if page > len(pages):
            raise BiliError(f"分 P 号超出范围：该视频共 {len(pages)} P，请求第 {page} P。")

        selected = pages[page - 1]

        tags: list[str] = []
        try:
            tag_resp = await self._client.get("https://api.bilibili.com/x/tag/archive/tags", params={"bvid": bvid})
            tag_json = tag_resp.json()
            if tag_json.get("code") == 0:
                tags = [str(t.get("tag_name", "")).strip() for t in (tag_json.get("data") or []) if t.get("tag_name")]
        except Exception:
            pass

        stat_raw = data.get("stat") or {}
        stat = {
            "view": int(stat_raw.get("view", 0)),
            "danmaku": int(stat_raw.get("danmaku", 0)),
            "reply": int(stat_raw.get("reply", 0)),
            "favorite": int(stat_raw.get("favorite", 0)),
            "coin": int(stat_raw.get("coin", 0)),
            "share": int(stat_raw.get("share", 0)),
            "like": int(stat_raw.get("like", 0)),
        }

        return VideoInfo(
            bvid=bvid,
            aid=aid,
            cid=selected.cid,
            page=selected.page,
            page_title=selected.part,
            total_pages=len(pages),
            title=str(data.get("title") or ""),
            desc=str(data.get("desc") or "").strip(),
            owner_name=str((data.get("owner") or {}).get("name") or ""),
            pubdate=int(data.get("pubdate") or 0),
            duration=selected.duration or int(data.get("duration") or 0),
            stat=stat,
            tags=tags,
            pages=pages,
        )

    async def get_subtitle(self, bvid: str, cid: int) -> tuple[str | None, list[dict[str, Any]]]:
        """Return (subtitle_lan_label, segments) where each segment is {from, to, content}."""
        params = await self._sign_wbi({"bvid": bvid, "cid": cid})
        resp = await self._client.get("https://api.bilibili.com/x/player/wbi/v2", params=params)
        resp.raise_for_status()
        payload = resp.json()
        if payload.get("code") != 0:
            return None, []

        subtitles = (payload.get("data") or {}).get("subtitle", {}).get("subtitles") or []
        if not subtitles:
            return None, []

        priority = ["zh-CN", "zh-Hans", "ai-zh", "zh-Hant", "zh-TW", "zh-HK", "en", "en-US"]
        chosen = None
        for lan in priority:
            for item in subtitles:
                if item.get("lan") == lan and item.get("subtitle_url"):
                    chosen = item
                    break
            if chosen:
                break
        if not chosen:
            for item in subtitles:
                if item.get("subtitle_url"):
                    chosen = item
                    break
        if not chosen:
            return None, []

        sub_url = str(chosen["subtitle_url"])
        if sub_url.startswith("//"):
            sub_url = "https:" + sub_url

        sub_resp = await self._client.get(sub_url)
        sub_resp.raise_for_status()
        sub_json = sub_resp.json()
        body = sub_json.get("body") or []
        segments = [
            {
                "from": float(seg.get("from", 0.0)),
                "to": float(seg.get("to", 0.0)),
                "content": str(seg.get("content") or "").strip(),
            }
            for seg in body
            if str(seg.get("content") or "").strip()
        ]
        if not segments:
            return None, []

        lan_doc = str(chosen.get("lan_doc") or chosen.get("lan") or "字幕")
        return lan_doc, segments

    async def download_audio(self, bvid: str, cid: int) -> Path:
        """Download lowest-bitrate DASH audio stream to cache/audio/{bvid}_{cid}.m4s."""
        target = self.audio_dir / f"{bvid}_{cid}.m4s"
        if target.exists() and target.stat().st_size > 1024:
            return target

        params = await self._sign_wbi(
            {"bvid": bvid, "cid": cid, "fnval": 16, "fnver": 0, "fourk": 0}
        )
        resp = await self._client.get("https://api.bilibili.com/x/player/wbi/playurl", params=params)
        resp.raise_for_status()
        payload = resp.json()
        code = payload.get("code", -1)
        if code != 0:
            raise BiliError(_format_api_error(code, payload.get("message", ""), bool(self.sessdata)))

        dash = (payload.get("data") or {}).get("dash") or {}
        audios = dash.get("audio") or []
        if not audios:
            raise BiliError("该视频未返回 DASH 音频流，无法下载音频进行语音转写。")

        # Pick lowest bandwidth audio stream for fastest download & ASR
        audios_sorted = sorted(audios, key=lambda a: int(a.get("bandwidth") or 0))
        chosen = audios_sorted[0]
        urls = [chosen.get("baseUrl") or chosen.get("base_url")]
        urls.extend(chosen.get("backupUrl") or chosen.get("backup_url") or [])
        urls = [u for u in urls if u]
        if not urls:
            raise BiliError("音频流地址为空。")

        tmp = target.with_suffix(".m4s.part")
        last_exc: Exception | None = None
        for url in urls:
            try:
                async with self._client.stream("GET", url, timeout=httpx.Timeout(30.0, read=180.0)) as stream:
                    stream.raise_for_status()
                    with tmp.open("wb") as f:
                        async for chunk in stream.aiter_bytes(chunk_size=65536):
                            f.write(chunk)
                tmp.replace(target)
                return target
            except Exception as exc:
                last_exc = exc
                if tmp.exists():
                    tmp.unlink(missing_ok=True)
        raise BiliError(f"下载音频失败：{last_exc}")

    async def get_hot_comments(self, aid: int, limit: int = 10) -> list[dict[str, Any]]:
        """Fetch top hot comments; silently return empty list on failure."""
        try:
            await self._ensure_buvid3()
            resp = await self._client.get(
                "https://api.bilibili.com/x/v2/reply/main",
                params={"type": 1, "oid": aid, "mode": 3, "ps": limit},
            )
            payload = resp.json()
            if payload.get("code") != 0:
                return []
            replies = (payload.get("data") or {}).get("replies") or []
            result: list[dict[str, Any]] = []
            for r in replies[:limit]:
                msg = str((r.get("content") or {}).get("message") or "").strip()
                if not msg:
                    continue
                result.append(
                    {
                        "user": str((r.get("member") or {}).get("uname") or "匿名用户"),
                        "like": int(r.get("like") or 0),
                        "message": msg,
                    }
                )
            return result
        except Exception:
            return []
