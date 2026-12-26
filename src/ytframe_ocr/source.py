"""Resolve a YouTube link (live or VOD) into something ffmpeg can read."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlparse

DEFAULT_FORMAT = (
    "bv*[height<=720][protocol^=m3u8]/b[height<=720][protocol^=m3u8]/"
    "bv*[height<=720]/b[height<=720]/bv*/b"
)


class SourceError(RuntimeError):
    """The video could not be resolved."""


@dataclass
class StreamSource:
    media_url: str
    title: str = ""
    page_url: str = ""
    is_live: bool = False
    duration: float | None = None
    http_headers: dict[str, str] = field(default_factory=dict)
    local: bool = False


def _looks_like_url(target: str) -> bool:
    parsed = urlparse(target)
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def _pick_video_info(info: dict) -> tuple[str, dict[str, str]]:
    """Find a usable video stream url inside a yt-dlp info dict."""
    requested = info.get("requested_formats") or []
    for fmt in requested:
        if fmt.get("url") and fmt.get("vcodec") != "none":
            return fmt["url"], dict(fmt.get("http_headers") or info.get("http_headers") or {})

    if info.get("url"):
        return info["url"], dict(info.get("http_headers") or {})

    formats = [
        f
        for f in (info.get("formats") or [])
        if f.get("url") and f.get("vcodec") not in (None, "none")
    ]
    if not formats:
        raise SourceError("no playable video stream found for this URL")
    # Prefer HLS (what live streams use) and the highest resolution on offer.
    best = max(
        formats,
        key=lambda f: ("m3u8" in (f.get("protocol") or ""), f.get("height") or 0),
    )
    return best["url"], dict(best.get("http_headers") or info.get("http_headers") or {})


def resolve_source(
    target: str,
    *,
    format_selector: str | None = None,
    cookies: str | None = None,
    cookies_from_browser: str | None = None,
) -> StreamSource:
    """Turn ``target`` into a StreamSource.

    ``target`` may be a YouTube URL (live or regular video, or any other site
    yt-dlp supports) or a path to a local video file.
    """
    if not _looks_like_url(target):
        path = Path(target).expanduser()
        if not path.is_file():
            raise SourceError(f"no such file: {target}")
        return StreamSource(
            media_url=str(path.resolve()),
            title=path.stem,
            page_url=path.as_uri(),
            local=True,
        )

    try:
        import yt_dlp
    except ImportError as exc:  # pragma: no cover - install issue
        raise SourceError("yt-dlp is required to read YouTube links: pip install yt-dlp") from exc

    opts: dict = {
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
        "skip_download": True,
        "socket_timeout": 20,
        "retries": 3,
        "extractor_retries": 3,
        "format": format_selector or DEFAULT_FORMAT,
    }
    if cookies:
        opts["cookiefile"] = cookies
    if cookies_from_browser:
        opts["cookiesfrombrowser"] = (cookies_from_browser,)

    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(target, download=False)
    except Exception as exc:
        raise SourceError(f"yt-dlp could not resolve {target}: {exc}") from exc

    if info is None:
        raise SourceError(f"yt-dlp returned no information for {target}")

    if info.get("_type") in {"playlist", "multi_video"}:
        entries = [e for e in (info.get("entries") or []) if e]
        if not entries:
            raise SourceError("that link is a playlist with no playable entries")
        info = entries[0]

    status = info.get("live_status")
    if status in {"is_upcoming", "post_live"} and not info.get("url"):
        raise SourceError(f"stream is not available right now (live_status={status})")

    media_url, headers = _pick_video_info(info)
    return StreamSource(
        media_url=media_url,
        title=info.get("title") or "",
        page_url=info.get("webpage_url") or target,
        is_live=bool(info.get("is_live") or status == "is_live"),
        duration=info.get("duration"),
        http_headers={k: v for k, v in headers.items() if isinstance(v, str)},
    )


def describe(source: StreamSource) -> str:
    kind = "live stream" if source.is_live else ("local file" if source.local else "video")
    bits = [f"{kind}: {source.title or os.path.basename(source.media_url)}"]
    if source.duration:
        bits.append(f"duration {int(source.duration)}s")
    return " | ".join(bits)
