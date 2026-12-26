"""Stream frames out of a video/live stream with ffmpeg.

ffmpeg is asked to emit raw RGB24 frames at a fixed rate and size, so the
reader can just reassemble fixed-size buffers from stdout. A background thread
pumps frames into a small queue, which makes it possible to notice a stalled
live stream instead of blocking forever.
"""

from __future__ import annotations

import datetime as _dt
import queue
import subprocess
import tempfile
import threading
from dataclasses import dataclass, field

import numpy as np

from .ffmpeg import build_video_filter, find_ffmpeg
from .source import StreamSource
from .util import log

STOP = object()


class StreamStalled(RuntimeError):
    """ffmpeg produced no frame for longer than the stall timeout."""


@dataclass
class Frame:
    index: int
    media_time: float
    wall_time: _dt.datetime
    image: np.ndarray  # HxWx3 uint8, RGB


@dataclass
class ReadOptions:
    interval: float = 2.0
    width: int = 1280
    height: int = 720
    crop: tuple[int, int, int, int] | None = None
    start: float = 0.0
    ffmpeg: str | None = None
    stall_timeout: float = 45.0


def build_command(source: StreamSource, opts: ReadOptions, ffmpeg_exe: str) -> list[str]:
    """Assemble the ffmpeg command line that writes raw frames to stdout."""
    if opts.interval <= 0:
        raise ValueError("interval must be greater than 0")
    args = [ffmpeg_exe, "-hide_banner", "-loglevel", "error", "-nostdin", "-nostats"]

    if not source.local:
        args += [
            "-reconnect",
            "1",
            "-reconnect_streamed",
            "1",
            "-reconnect_delay_max",
            "10",
        ]
        if source.http_headers:
            header_blob = "".join(f"{k}: {v}\r\n" for k, v in source.http_headers.items())
            args += ["-headers", header_blob]

    if opts.start and not source.is_live:
        args += ["-ss", f"{opts.start:.3f}"]

    args += ["-i", source.media_url]

    vf = ["fps=1/" + f"{opts.interval:g}"]
    filter_chain = build_video_filter(opts.width, opts.height, opts.crop)
    vf.extend(filter_chain.split(","))

    args += [
        "-an",
        "-sn",
        "-dn",
        "-vf",
        ",".join(vf),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]
    return args


class FrameReader:
    """Iterator of :class:`Frame` for one ffmpeg process."""

    def __init__(self, source: StreamSource, opts: ReadOptions):
        self.source = source
        self.opts = opts
        self._frame_bytes = opts.width * opts.height * 3
        self._queue: queue.Queue = queue.Queue(maxsize=8)
        self._stderr = tempfile.TemporaryFile()
        self._closed = False
        self._exe = find_ffmpeg(opts.ffmpeg)
        self._cmd = build_command(source, opts, self._exe)
        log.debug("ffmpeg command: %s", " ".join(self._cmd))
        self._proc = subprocess.Popen(
            self._cmd,
            stdout=subprocess.PIPE,
            stderr=self._stderr,
            bufsize=self._frame_bytes * 2,
        )
        self._thread = threading.Thread(target=self._pump, name="frame-pump", daemon=True)
        self._thread.start()

    def _pump(self) -> None:
        stdout = self._proc.stdout
        assert stdout is not None
        index = 0
        try:
            while True:
                buf = self._read_exact(stdout, self._frame_bytes)
                if buf is None:
                    break
                image = np.frombuffer(buf, dtype=np.uint8).reshape(
                    self.opts.height, self.opts.width, 3
                )
                frame = Frame(
                    index=index,
                    media_time=self.opts.start + index * self.opts.interval,
                    wall_time=_dt.datetime.now(),
                    image=image,
                )
                index += 1
                while True:
                    try:
                        self._queue.put(frame, timeout=0.25)
                        break
                    except queue.Full:
                        if self._closed:
                            return
        finally:
            self._queue.put(STOP)

    @staticmethod
    def _read_exact(stream, size: int):
        chunks = []
        remaining = size
        while remaining > 0:
            chunk = stream.read(remaining)
            if not chunk:
                return None
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)

    def __iter__(self):
        while True:
            try:
                item = self._queue.get(timeout=self.opts.stall_timeout)
            except queue.Empty:
                raise StreamStalled(
                    f"no frame received for {self.opts.stall_timeout:.0f}s"
                ) from None
            if item is STOP:
                return
            yield item

    @property
    def returncode(self) -> int | None:
        """ffmpeg's exit code; only meaningful after :meth:`close`."""
        return self._proc.returncode

    def stderr_tail(self, limit: int = 4000) -> str:
        try:
            self._stderr.flush()
            self._stderr.seek(0)
            data = self._stderr.read()
        except Exception:  # pragma: no cover
            return ""
        return data.decode("utf-8", "replace")[-limit:].strip()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self._proc.poll() is None:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
                    self._proc.wait(timeout=5)
        except Exception:  # pragma: no cover
            pass
        try:
            if self._proc.stdout:
                self._proc.stdout.close()
        except Exception:  # pragma: no cover
            pass
        self._thread.join(timeout=5)
        try:
            self._stderr.close()
        except Exception:  # pragma: no cover
            pass

    def __enter__(self) -> "FrameReader":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()
