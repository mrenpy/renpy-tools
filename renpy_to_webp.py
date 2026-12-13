#!/usr/bin/env python3
"""Ren'Py JPG/PNG -> WebP optimizer and .rpy reference updater.

Recursively scans a Ren'Py novel's `game/` directory for JPG/JPEG/PNG images,
converts them to high-quality WebP while minimizing file size, and updates
references to the converted images across all `.rpy` and `.rpym` scripts.

Key safety features:
- Smart quality preservation (`balanced`, `lossless-png`, `lossy`, `lossless`).
- Size guard: never replaces an image if WebP is not smaller (respecting `--min-savings`).
- Atomic template & translation groups: handles Ren'Py templates like
  `gui/button/choice_[prefix_]background.png`, `imagebutton auto "...%s.png"`,
  f-strings/`{}` templates, and `tl/<lang>/...` overrides as atomic all-or-nothing groups.
- Proper `.rpy` string lexer: ignores comments and URLs, supports inline `{image=...}`
  tags, preserves UTF-8 / UTF-8-BOM encoding and CRLF / LF line endings.
- Collision protection, APNG detection, 16-bit PNG handling, max WebP dimension check,
  verification of written WebP files, dry-run mode, and optional full backup.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import ctypes
import fnmatch
import io
import json
import os
import re
import shutil
import sys
import tempfile
import threading
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

try:
    from PIL import Image, ImageCms, features as pil_features
except ImportError:
    Image = None  # type: ignore[assignment]
    ImageCms = None  # type: ignore[assignment]
    pil_features = None  # type: ignore[assignment]


SUPPORTED_SOURCE_EXTS = {".png", ".jpg", ".jpeg"}
SCRIPT_EXTS = {".rpy", ".rpym"}
WEBP_MAX_DIM = 16383

ALWAYS_EXCLUDED_DIRS = {
    "saves",
    "cache",
    "python-packages",
    ".git",
    "__pycache__",
}

DEFAULT_SPECIAL_FILENAMES = {
    "window_icon.png",
}

DEFAULT_ROOT_SPECIAL_PREFIXES = (
    "presplash",
    "android-",
    "ios-",
    "web-",
)

# Subfolders under `game/gui/` (and `game/tl/<lang>/gui/`) whose `.png` filenames are
# hardcoded inside Ren'Py's built-in engine code (`renpy/common/00gui.rpy`), e.g.
# `gui.button_properties()` -> `gui/button/<kind>_[prefix_]background.png`.
DEFAULT_ENGINE_GUI_SUBDIRS = {
    "button",
    "phone",
    "bar",
    "scrollbar",
    "slider",
}

GUI_DIR_NAMES = {"gui", "ui", "interface", "icons", "icon", "cursors", "cursor"}

# In WebP lossless mode, `quality` controls CPU compression effort (output is ALWAYS 100% lossless).
# Mapping effort from `method` avoids libwebp's extreme ~18x slowdown at quality=100/method=6
# while keeping file size within ~0.6% of maximum effort.
LOSSLESS_EFFORT_BY_METHOD = {
    0: 0,
    1: 20,
    2: 35,
    3: 50,
    4: 75,
    5: 85,
    6: 100,
}

ANSI_ENABLED = False

# Thread-safe cache for ICC profile classification: bytes -> (is_srgb, color_space_upper)
_ICC_CACHE_LOCK = threading.Lock()
_ICC_CLASS_CACHE: Dict[bytes, Tuple[bool, str]] = {}
_SRGB_PROBES = (
    (32, 32, 32),
    (128, 128, 128),
    (192, 192, 192),
    (220, 60, 40),
    (40, 200, 60),
    (40, 80, 220),
)

# Matches printf placeholders like %s, %d, %02d, %(name)s
PRINTF_PLACEHOLDER_RE = re.compile(
    r"%(?:\([^)]+\))?[#0\- +]?\d*(?:\.\d+)?[sdifuxX]"
)
# Matches Ren'Py interpolation placeholders like [prefix_], [mood], [i!t]
RENPY_INTERP_RE = re.compile(r"\[[^\[\]\r\n]+\]")
# Matches Python str.format / f-string placeholders like {}, {0}, {mood:02d}
# Excludes Ren'Py closing tags like {/b} and tag attributes like {color=#fff}
BRACE_PLACEHOLDER_RE = re.compile(r"\{[^{}\r\n/=]*\}")
# Common Ren'Py text tags without `=` that can appear in dialogue strings
RENPY_TEXT_TAG_NAMES = {
    "b", "i", "u", "s", "plain", "w", "p", "nw", "fast", "done", "clear", "noalt", "rt", "rb",
}
# Matches inline Ren'Py text tag {image=path/to/file.png}
INLINE_IMAGE_TAG_RE = re.compile(r"\{image=([^}\r\n]+)\}", re.IGNORECASE)
# URL scheme check
URL_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://")
# Glob wildcards that indicate patterns (e.g., build.classify), not image templates
GLOB_WILDCARD_RE = re.compile(r"[*?]")


@dataclass
class ImageAsset:
    abs_path: Path
    rel_posix: str          # Relative to game/, forward slashes, original case
    rel_key: str            # Lowercase rel_posix (used for matching)
    ext: str                # Lowercase extension (.png/.jpg/.jpeg)
    target_abs_path: Path
    target_rel_posix: str
    target_key: str
    orig_size: int
    excluded_reason: Optional[str] = None


@dataclass
class StringToken:
    prefix: str
    quote: str
    content: str
    content_start: int      # Char index in file text where string content begins
    content_end: int        # Char index in file text where string content ends
    lineno: int


@dataclass
class ScriptEdit:
    rpy_rel_posix: str
    lineno: int
    ext_start: int          # Char index in file text where `.png`/`.jpg`/`.jpeg` begins
    ext_end: int            # Char index in file text where extension ends
    old_ext: str
    new_ext: str            # ".webp"
    kind: str               # "exact" | "inline_tag" | "template"
    matched_display: str    # Original literal / tag path for reporting
    group_key: str          # Key representing one file in the required atomic group


@dataclass
class ConversionOutcome:
    rel_key: str
    rel_posix: str
    target_rel_posix: str
    orig_size: int
    webp_size: int = 0
    mode_used: str = ""     # "lossless" | "lossy"
    status: str = "pending" # "converted" | "skipped" | "error"
    reason: str = ""
    temp_path: Optional[Path] = None
    width: int = 0
    height: int = 0
    alpha_stripped: bool = False


@dataclass
class WarningItem:
    category: str
    message: str
    file: Optional[str] = None
    lineno: Optional[int] = None


@dataclass
class RunConfig:
    game_dir: Path
    mode: str = "balanced"
    jpg_quality: int = 88
    png_quality: int = 90
    alpha_quality: int = 100
    method: int = 4
    exact: bool = True
    ui_max_dim: int = 256
    min_savings: float = 0.0
    dry_run: bool = False
    fast_dry_run: bool = False
    keep_originals: bool = False
    backup_dir: Optional[Path] = None
    excludes: List[str] = field(default_factory=list)
    include_special: bool = False
    clean_rpyc: bool = False
    clean_cache: bool = False
    workers: int = field(default_factory=lambda: max(1, os.cpu_count() or 4))
    report_path: Optional[Path] = None
    verbose: bool = False
    show_progress: bool = True
    keep_icc: bool = False


class UnionFind:
    def __init__(self, keys: Iterable[str]) -> None:
        self.parent: Dict[str, str] = {k: k for k in keys}

    def find(self, x: str) -> str:
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            nxt = self.parent[x]
            self.parent[x] = root
            x = nxt
        return root

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb

    def groups(self) -> Dict[str, List[str]]:
        out: Dict[str, List[str]] = defaultdict(list)
        for k in self.parent:
            out[self.find(k)].append(k)
        return dict(out)


def configure_console_encoding() -> None:
    global ANSI_ENABLED
    for stream in (sys.stdout, sys.stderr):
        try:
            if hasattr(stream, "reconfigure"):
                stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    if not sys.stdout.isatty():
        ANSI_ENABLED = False
        return

    if os.name == "nt":
        # Enable VT100 / ANSI escape processing in Windows PowerShell / cmd.exe
        try:
            kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
            handle = kernel32.GetStdHandle(-11)  # STD_OUTPUT_HANDLE
            mode = ctypes.c_uint32()
            if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
                ENABLE_VIRTUAL_TERMINAL_PROCESSING = 0x0004
                if kernel32.SetConsoleMode(handle, mode.value | ENABLE_VIRTUAL_TERMINAL_PROCESSING):
                    ANSI_ENABLED = True
                    return
        except Exception:
            pass
        ANSI_ENABLED = bool(os.environ.get("WT_SESSION") or os.environ.get("TERM_PROGRAM"))
    else:
        ANSI_ENABLED = os.environ.get("TERM", "") != "dumb"


def format_duration(seconds: float) -> str:
    secs = max(0, int(round(seconds)))
    h, rem = divmod(secs, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h:d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def truncate_middle(text: str, max_len: int) -> str:
    if max_len <= 0:
        return ""
    if len(text) <= max_len:
        return text
    if max_len <= 3:
        return text[:max_len]
    keep = max_len - 3
    left = keep // 3
    right = keep - left
    return f"{text[:left]}...{text[-right:]}" if left > 0 else f"...{text[-right:]}"


def _stream_supports_unicode(stream: object) -> bool:
    enc = (getattr(stream, "encoding", None) or getattr(sys.stdout, "encoding", None) or "").lower()
    return "utf" in enc


class LiveProgress:
    """Thread-safe visual terminal progress bar with heartbeat, live savings, active file, and ETA."""

    SPINNER_UNI = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")
    SPINNER_ASCII = ("|", "/", "-", "\\")

    def __init__(
        self,
        label: str,
        total_items: int,
        total_bytes: int = 0,
        *,
        enabled: bool = True,
        show_savings: bool = False,
        verbose_quiet_non_tty: bool = False,
        stream: Optional[object] = None,
        force_ansi: Optional[bool] = None,
    ) -> None:
        self.label = label
        self.total_items = max(0, total_items)
        self.total_bytes = max(0, total_bytes)
        self.enabled = enabled
        self.show_savings = show_savings
        self.verbose_quiet_non_tty = verbose_quiet_non_tty
        self.stream = stream if stream is not None else sys.stdout

        is_tty = bool(getattr(self.stream, "isatty", lambda: False)())
        self.interactive = enabled and is_tty
        if force_ansi is not None:
            self.use_ansi = self.interactive and force_ansi
        else:
            self.use_ansi = self.interactive and (ANSI_ENABLED if self.stream is sys.stdout else False)
        self.use_unicode = _stream_supports_unicode(self.stream)

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._heartbeat_thread: Optional[threading.Thread] = None

        self.start_time = time.monotonic()
        self.done_items = 0
        self.done_bytes = 0
        self.ok_count = 0
        self.skip_count = 0
        self.err_count = 0
        self.orig_bytes_ok = 0
        self.webp_bytes_ok = 0

        self._active_files: List[str] = []
        self._last_completed_file: str = ""
        self._frame = 0
        self._rendered_lines = 0
        self._last_non_tty_time = 0.0
        self._last_non_tty_pct = -10
        self._closed = False

        if self.interactive:
            self._render_locked()
            self._heartbeat_thread = threading.Thread(
                target=self._heartbeat_loop,
                name="renpy-webp-progress",
                daemon=True,
            )
            self._heartbeat_thread.start()

    def _heartbeat_loop(self) -> None:
        while not self._stop_event.wait(0.15):
            with self._lock:
                if self._closed:
                    break
                self._frame += 1
                self._render_locked()

    def _write(self, s: str) -> None:
        self.stream.write(s)  # type: ignore[attr-defined]
        self.stream.flush()   # type: ignore[attr-defined]

    def _term_width(self) -> int:
        try:
            cols = shutil.get_terminal_size((110, 30)).columns
            return max(60, min(cols, 200))
        except Exception:
            return 110

    def _bar_str(self, ratio: float, width: int) -> str:
        clamped = max(0.0, min(1.0, ratio))
        filled = int(round(clamped * width))
        fill_ch = "█" if self.use_unicode else "#"
        empty_ch = "░" if self.use_unicode else "-"
        if self.use_ansi:
            return f"\x1b[32m{fill_ch * filled}\x1b[90m{empty_ch * (width - filled)}\x1b[0m"
        return (fill_ch * filled) + (empty_ch * (width - filled))

    def _estimate_eta(self, elapsed: float) -> Optional[float]:
        if self.done_items <= 0 or elapsed < 0.25:
            return None
        if self.done_items >= self.total_items:
            return 0.0
        eta_count = elapsed * (self.total_items - self.done_items) / self.done_items
        if self.total_bytes > 0 and self.done_bytes > 0:
            rem_bytes = max(0, self.total_bytes - self.done_bytes)
            eta_bytes = elapsed * rem_bytes / self.done_bytes
            return 0.75 * eta_bytes + 0.25 * eta_count
        return eta_count

    def _format_lines_locked(self, final: bool = False) -> List[str]:
        cols = self._term_width()
        max_line = cols - 1
        elapsed = time.monotonic() - self.start_time

        if self.total_items > 0:
            ratio = self.done_items / self.total_items
            pct = ratio * 100.0
        else:
            ratio = 1.0 if final else 0.0
            pct = 100.0 if final else 0.0

        if final:
            icon = "✓" if self.use_unicode else "OK"
            if self.use_ansi:
                icon = f"\x1b[32m{icon}\x1b[0m"
        else:
            frames = self.SPINNER_UNI if self.use_unicode else self.SPINNER_ASCII
            raw_icon = frames[self._frame % len(frames)]
            icon = f"\x1b[36m{raw_icon}\x1b[0m" if self.use_ansi else raw_icon

        speed_items = self.done_items / elapsed if elapsed >= 0.2 else 0.0
        eta = self._estimate_eta(elapsed)
        eta_str = (
            f"осталось ~{format_duration(eta)}"
            if (eta is not None and not final)
            else ("готово" if final else "расчёт...")
        )

        bar_width = 24 if cols >= 108 else (18 if cols >= 88 else (12 if cols >= 72 else 8))
        bar = self._bar_str(ratio, bar_width)

        size_part = ""
        if self.total_bytes > 0:
            size_part = f" | {format_bytes(self.done_bytes)}/{format_bytes(self.total_bytes)}"

        speed_part = f" | {speed_items:.1f} шт/с" if elapsed >= 0.3 and self.done_items > 0 else ""

        def _build_line1(use_size: bool, use_speed: bool, use_eta: bool) -> str:
            sp = size_part if use_size else ""
            spd = speed_part if use_speed else ""
            et = f" | {eta_str}" if use_eta else ""
            return (
                f"{icon} {self.label} [{bar}] {pct:5.1f}% "
                f"| {self.done_items}/{self.total_items}{sp}{spd} "
                f"| {format_duration(elapsed)}{et}"
            )

        line1 = _build_line1(True, True, True)
        visible1 = re.sub(r"\x1b\[[0-9;]*m", "", line1)
        if len(visible1) > max_line:
            line1 = _build_line1(False, True, True)
            visible1 = re.sub(r"\x1b\[[0-9;]*m", "", line1)
        if len(visible1) > max_line:
            line1 = _build_line1(False, False, True)
            visible1 = re.sub(r"\x1b\[[0-9;]*m", "", line1)
        if len(visible1) > max_line:
            line1 = _build_line1(False, False, False)
            visible1 = re.sub(r"\x1b\[[0-9;]*m", "", line1)

        if not self.use_ansi:
            if self.show_savings and self.orig_bytes_ok > 0:
                saved_pct = (self.orig_bytes_ok - self.webp_bytes_ok) * 100.0 / self.orig_bytes_ok
                delta_str = f"-{saved_pct:.1f}%" if saved_pct >= 0 else f"+{abs(saved_pct):.1f}%"
                compact = f"{visible1} | {delta_str}"
                if len(compact) <= max_line:
                    return [compact]
            return [truncate_middle(visible1, max_line)]

        if self.show_savings:
            if self.orig_bytes_ok > 0:
                saved_pct = (self.orig_bytes_ok - self.webp_bytes_ok) * 100.0 / self.orig_bytes_ok
                delta_str = f"-{saved_pct:.1f}%" if saved_pct >= 0 else f"+{abs(saved_pct):.1f}%"
                sav_str = (
                    f"Вес: {format_bytes(self.orig_bytes_ok)} -> {format_bytes(self.webp_bytes_ok)} "
                    f"({delta_str})"
                )
            else:
                sav_str = "Вес: расчёт..."

            counters = f"OK: {self.ok_count}  проп: {self.skip_count}"
            if self.err_count > 0:
                counters += f"  ошиб: {self.err_count}"

            if final:
                cur_part = "завершено"
            elif self._active_files:
                extra = f" (+{len(self._active_files) - 1})" if len(self._active_files) > 1 else ""
                cur_part = f"в работе: {self._active_files[0]}{extra}"
            elif self._last_completed_file:
                cur_part = f"файл: {self._last_completed_file}"
            else:
                cur_part = "подготовка..."

            prefix2 = f"  {sav_str} | {counters} | "
            avail = max(12, max_line - len(prefix2))
            cur_trunc = truncate_middle(cur_part, avail)
            line2 = f"  \x1b[90m{sav_str} | {counters} | {cur_trunc}\x1b[0m"
            return [line1, line2]

        if not final and (self._active_files or self._last_completed_file):
            cur = self._active_files[0] if self._active_files else self._last_completed_file
            avail = max(10, max_line - len(visible1) - 3)
            if avail >= 14:
                line1 = f"{line1} | \x1b[90m{truncate_middle(cur, avail)}\x1b[0m"
        return [line1]

    def _clear_locked(self) -> None:
        if not self.interactive or self._rendered_lines == 0:
            return
        if self.use_ansi:
            if self._rendered_lines > 1:
                self._write(f"\x1b[{self._rendered_lines - 1}A")
            buf = []
            for idx in range(self._rendered_lines):
                buf.append("\r\x1b[2K")
                if idx < self._rendered_lines - 1:
                    buf.append("\n")
            if self._rendered_lines > 1:
                buf.append(f"\x1b[{self._rendered_lines - 1}A")
            self._write("".join(buf))
        else:
            self._write("\r" + (" " * (self._term_width() - 1)) + "\r")
        self._rendered_lines = 0

    def _render_locked(self, final: bool = False) -> None:
        if not self.interactive:
            return
        lines = self._format_lines_locked(final=final)
        if self.use_ansi:
            buf: List[str] = []
            if self._rendered_lines > 1:
                buf.append(f"\x1b[{self._rendered_lines - 1}A")
            for idx, line in enumerate(lines):
                buf.append("\r\x1b[2K" + line)
                if idx < len(lines) - 1:
                    buf.append("\n")
            extra = self._rendered_lines - len(lines)
            for _ in range(extra):
                buf.append("\n\r\x1b[2K")
            if extra > 0:
                buf.append(f"\x1b[{extra}A")
            if final:
                buf.append("\n")
            self._write("".join(buf))
            self._rendered_lines = 0 if final else len(lines)
        else:
            text = lines[0]
            pad = max(0, self._term_width() - 1 - len(text))
            end = "\n" if final else ""
            self._write("\r" + text + (" " * pad) + end)
            self._rendered_lines = 0 if final else 1

    def start_item(self, rel_posix: str) -> None:
        with self._lock:
            self._active_files.append(rel_posix)

    def advance(
        self,
        *,
        rel_posix: str = "",
        orig_bytes: int = 0,
        webp_bytes: int = 0,
        status: str = "converted",
    ) -> None:
        with self._lock:
            if rel_posix and rel_posix in self._active_files:
                self._active_files.remove(rel_posix)
            if rel_posix:
                self._last_completed_file = rel_posix

            self.done_items += 1
            self.done_bytes += max(0, orig_bytes)
            if status == "converted":
                self.ok_count += 1
                self.orig_bytes_ok += max(0, orig_bytes)
                self.webp_bytes_ok += max(0, webp_bytes)
            elif status == "skipped":
                self.skip_count += 1
            elif status == "error":
                self.err_count += 1

            if self.interactive:
                self._render_locked()
            elif self.enabled and self.total_items > 0 and not self.verbose_quiet_non_tty:
                now = time.monotonic()
                pct = int((self.done_items * 100) / self.total_items)
                should_emit = (
                    self.done_items == self.total_items
                    or (pct >= self._last_non_tty_pct + 10)
                    or (now - self._last_non_tty_time >= 2.0)
                )
                if should_emit:
                    self._last_non_tty_time = now
                    self._last_non_tty_pct = pct
                    elapsed = now - self.start_time
                    eta = self._estimate_eta(elapsed)
                    eta_s = f" | осталось ~{format_duration(eta)}" if eta is not None else ""
                    speed_s = f" | {self.done_items / elapsed:.1f} шт/с" if elapsed >= 0.2 else ""
                    sav = ""
                    if self.show_savings and self.orig_bytes_ok > 0:
                        sp = (self.orig_bytes_ok - self.webp_bytes_ok) * 100.0 / self.orig_bytes_ok
                        delta_s = f"-{sp:.1f}%" if sp >= 0 else f"+{abs(sp):.1f}%"
                        sav = (
                            f" | {format_bytes(self.orig_bytes_ok)} -> "
                            f"{format_bytes(self.webp_bytes_ok)} ({delta_s})"
                        )
                    self._write(
                        f"  {self.label} [{pct:3d}%] {self.done_items}/{self.total_items}"
                        f"{speed_s} | {format_duration(elapsed)}{eta_s}{sav}\n"
                    )

    def log(self, message: str) -> None:
        """Print a message cleanly above the live progress bar."""
        with self._lock:
            if self.interactive:
                self._clear_locked()
                self._write(message + "\n")
                if not self._closed:
                    self._render_locked()
            else:
                self._write(message + "\n")

    def close(self, aborted: bool = False) -> None:
        self._stop_event.set()
        if self._heartbeat_thread is not None:
            self._heartbeat_thread.join(timeout=1.0)
            self._heartbeat_thread = None
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self.interactive:
                if aborted:
                    self._clear_locked()
                else:
                    self._render_locked(final=True)


def format_bytes(num_bytes: int) -> str:
    sign = "-" if num_bytes < 0 else ""
    value = float(abs(num_bytes))
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024.0 or unit == "TB":
            if unit == "B":
                return f"{sign}{int(value)} {unit}"
            return f"{sign}{value:.2f} {unit}"
        value /= 1024.0
    return f"{sign}{value:.2f} TB"


def resolve_game_dir(raw_path: Path) -> Path:
    path = raw_path.expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Путь не найден: {path}")
    if not path.is_dir():
        raise NotADirectoryError(f"Указанный путь не является папкой: {path}")

    # Helpful auto-resolution if user passes the novel root folder containing `game/`
    nested_game = path / "game"
    if path.name.lower() != "game" and nested_game.is_dir():
        has_root_rpy = any(p.suffix.lower() in SCRIPT_EXTS for p in path.iterdir() if p.is_file())
        has_nested_rpy = any(p.suffix.lower() in SCRIPT_EXTS for p in nested_game.iterdir() if p.is_file())
        if not has_root_rpy and ((path / "renpy").is_dir() or has_nested_rpy):
            print(f"[INFO] Обнаружена папка проекта Ren'Py, используется подпапка: {nested_game}")
            return nested_game

    return path


def normalize_rel_posix(path: Path, base: Path) -> str:
    return path.relative_to(base).as_posix()


def glob_matches_posix(rel_posix: str, pattern: str) -> bool:
    """Case-insensitive glob matching supporting `**` across POSIX paths."""
    rel_l = rel_posix.lower()
    pat_l = pattern.replace("\\", "/").lstrip("./").lower()
    if "**" not in pat_l:
        return fnmatch.fnmatchcase(rel_l, pat_l)
    # Translate glob with ** to regex
    parts: List[str] = []
    i = 0
    n = len(pat_l)
    while i < n:
        if pat_l[i:i + 2] == "**":
            if i + 2 < n and pat_l[i + 2] == "/":
                parts.append("(?:.*/)?")
                i += 3
            else:
                parts.append(".*")
                i += 2
        elif pat_l[i] == "*":
            parts.append("[^/]*")
            i += 1
        elif pat_l[i] == "?":
            parts.append("[^/]")
            i += 1
        else:
            parts.append(re.escape(pat_l[i]))
            i += 1
    regex = "^" + "".join(parts) + "$"
    return re.match(regex, rel_l) is not None


def is_in_excluded_dir(rel_parts_lower: Tuple[str, ...]) -> bool:
    return any(part in ALWAYS_EXCLUDED_DIRS for part in rel_parts_lower[:-1])


def is_engine_managed_gui_path(rel_parts_lower: Tuple[str, ...]) -> bool:
    """Return True for `gui/{button,phone,bar,scrollbar,slider}/...` (and `tl/<lang>/gui/...`)."""
    sub = rel_parts_lower[2:] if (len(rel_parts_lower) >= 3 and rel_parts_lower[0] == "tl") else rel_parts_lower
    return len(sub) >= 3 and sub[0] == "gui" and sub[1] in DEFAULT_ENGINE_GUI_SUBDIRS


def is_inside_gui_root(rel_key: str) -> bool:
    parts = rel_key.split("/")
    sub = parts[2:] if (len(parts) >= 3 and parts[0] == "tl") else parts
    return len(sub) >= 2 and sub[0] == "gui"


def get_exclusion_reason(rel_posix: str, cfg: RunConfig) -> Optional[str]:
    parts_lower = tuple(rel_posix.lower().split("/"))
    filename_lower = parts_lower[-1]

    if is_in_excluded_dir(parts_lower):
        return "system_dir"

    if not cfg.include_special:
        if filename_lower in DEFAULT_SPECIAL_FILENAMES:
            return "special_renpy_file"
        if is_engine_managed_gui_path(parts_lower):
            return "engine_gui_asset"
        if len(parts_lower) == 1:
            if any(filename_lower.startswith(pref) for pref in DEFAULT_ROOT_SPECIAL_PREFIXES):
                return "special_renpy_file"

    for pat in cfg.excludes:
        if glob_matches_posix(rel_posix, pat):
            return f"excluded_by_pattern:{pat}"

    return None


def scan_game_directory(
    cfg: RunConfig,
    on_scan_tick: Optional[Callable[[int, int], None]] = None,
) -> Tuple[
    Dict[str, ImageAsset],
    List[Path],
    List[Path],
    List[Path],
    List[WarningItem],
]:
    """Scan `game/` for source images, `.rpy`/`.rpym` scripts, `.rpyc`, and `.rpa` files."""
    game_dir = cfg.game_dir
    assets: Dict[str, ImageAsset] = {}
    existing_webps: Set[str] = set()
    script_files: List[Path] = []
    rpyc_files: List[Path] = []
    rpa_files: List[Path] = []
    warnings: List[WarningItem] = []
    seen_files = 0

    for root, dirs, files in os.walk(game_dir):
        root_path = Path(root)
        # Prune always-excluded directories so we never walk saves/cache/etc.
        dirs[:] = sorted(
            d for d in dirs if d.lower() not in ALWAYS_EXCLUDED_DIRS
        )
        for fname in sorted(files):
            seen_files += 1
            fpath = root_path / fname
            ext = fpath.suffix.lower()
            rel_posix = normalize_rel_posix(fpath, game_dir)
            rel_key = rel_posix.lower()

            if ext == ".webp":
                existing_webps.add(rel_key)
            elif ext in SUPPORTED_SOURCE_EXTS:
                target_abs = fpath.with_suffix(".webp")
                target_rel_posix = normalize_rel_posix(target_abs, game_dir)
                target_key = target_rel_posix.lower()
                excl = get_exclusion_reason(rel_posix, cfg)
                try:
                    size = fpath.stat().st_size
                except OSError as exc:
                    warnings.append(
                        WarningItem("io_error", f"Не удалось прочитать размер файла: {exc}", rel_posix)
                    )
                    continue
                assets[rel_key] = ImageAsset(
                    abs_path=fpath,
                    rel_posix=rel_posix,
                    rel_key=rel_key,
                    ext=ext,
                    target_abs_path=target_abs,
                    target_rel_posix=target_rel_posix,
                    target_key=target_key,
                    orig_size=size,
                    excluded_reason=excl,
                )
            elif ext in SCRIPT_EXTS:
                script_files.append(fpath)
            elif ext in {".rpyc", ".rpymc"}:
                rpyc_files.append(fpath)
            elif ext == ".rpa":
                rpa_files.append(fpath)

            if on_scan_tick is not None and seen_files % 250 == 0:
                on_scan_tick(len(assets), len(script_files))

    # Detect collisions with already-existing .webp files
    for asset in assets.values():
        if asset.excluded_reason is None and asset.target_key in existing_webps:
            asset.excluded_reason = "target_webp_exists"
            warnings.append(
                WarningItem(
                    "collision",
                    f"Пропущен '{asset.rel_posix}': целевой файл '{asset.target_rel_posix}' уже существует.",
                    asset.rel_posix,
                )
            )

    # Detect multi-source stem collisions (e.g., foo.png and foo.jpg in same dir)
    by_target: Dict[str, List[ImageAsset]] = defaultdict(list)
    for asset in assets.values():
        if asset.excluded_reason is None:
            by_target[asset.target_key].append(asset)

    for target_key, colliding in by_target.items():
        if len(colliding) > 1:
            names = ", ".join(a.rel_posix for a in colliding)
            for a in colliding:
                a.excluded_reason = "source_stem_collision"
            warnings.append(
                WarningItem(
                    "collision",
                    f"Коллизия имён ({names}) -> '{target_key}'. Все конфликтующие файлы пропущены.",
                )
            )

    # Check for `.rpa` archives
    if rpa_files:
        rpa_names = ", ".join(normalize_rel_posix(p, game_dir) for p in rpa_files[:5])
        extra = f" (и ещё {len(rpa_files) - 5})" if len(rpa_files) > 5 else ""
        warnings.append(
            WarningItem(
                "rpa_archive",
                f"Найдены архивы .rpa ({rpa_names}{extra}). Скрипт работает только с распакованными файлами в game/. "
                f"Если внутри .rpa есть скрипты, ссылающиеся на картинки на диске, предварительно распакуйте архивы.",
            )
        )

    # Check for orphan `.rpyc` without matching `.rpy`
    script_keys = {normalize_rel_posix(p, game_dir).lower() for p in script_files}
    orphan_rpyc: List[str] = []
    for rpyc_path in rpyc_files:
        expected_src_ext = ".rpy" if rpyc_path.suffix.lower() == ".rpyc" else ".rpym"
        expected_src = normalize_rel_posix(rpyc_path.with_suffix(expected_src_ext), game_dir).lower()
        if expected_src not in script_keys:
            orphan_rpyc.append(normalize_rel_posix(rpyc_path, game_dir))
    if orphan_rpyc:
        sample = ", ".join(orphan_rpyc[:5])
        extra = f" (и ещё {len(orphan_rpyc) - 5})" if len(orphan_rpyc) > 5 else ""
        warnings.append(
            WarningItem(
                "orphan_rpyc",
                f"Найдены скомпилированные скрипты без исходников .rpy: {sample}{extra}. "
                f"Ссылки внутри .rpyc без .rpy обновить невозможно!",
            )
        )

    return assets, script_files, rpyc_files, rpa_files, warnings


def scan_rpy_strings(text: str) -> List[StringToken]:
    """Lightweight Python/Ren'Py lexer that extracts string literals while ignoring comments."""
    tokens: List[StringToken] = []
    n = len(text)
    i = 0
    lineno = 1

    while i < n:
        ch = text[i]

        if ch == "\n":
            lineno += 1
            i += 1
            continue

        # Comment outside strings
        if ch == "#":
            nl = text.find("\n", i)
            if nl == -1:
                break
            i = nl + 1
            lineno += 1
            continue

        # Check for string literal (with optional prefix like r, u, f, b, rf, fr, etc.)
        quote_pos = -1
        prefix = ""
        if ch in ("'", '"'):
            quote_pos = i
        elif ch.isalpha() and (i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_")):
            # Possible 1- or 2-char string prefix followed immediately by quote
            if i + 1 < n and text[i + 1] in ("'", '"') and ch.lower() in ("r", "u", "f", "b"):
                prefix = ch
                quote_pos = i + 1
            elif (
                i + 2 < n
                and text[i + 2] in ("'", '"')
                and text[i:i + 2].lower() in ("rf", "fr", "rb", "br")
            ):
                prefix = text[i:i + 2]
                quote_pos = i + 2

        if quote_pos != -1:
            qchar = text[quote_pos]
            if text[quote_pos:quote_pos + 3] == qchar * 3:
                quote = qchar * 3
            else:
                quote = qchar
            qlen = len(quote)
            start_lineno = lineno
            content_start = quote_pos + qlen
            j = content_start
            is_triple = qlen == 3

            while j < n:
                c = text[j]
                if c == "\\":
                    if j + 1 < n:
                        if text[j + 1] == "\n":
                            lineno += 1
                        j += 2
                        continue
                    j += 1
                    break
                if c == "\n":
                    lineno += 1
                    if not is_triple:
                        # Unterminated single-line string; bail out safely to avoid desync
                        j += 1
                        break
                    j += 1
                    continue
                if text[j:j + qlen] == quote:
                    content_end = j
                    tokens.append(
                        StringToken(
                            prefix=prefix,
                            quote=quote,
                            content=text[content_start:content_end],
                            content_start=content_start,
                            content_end=content_end,
                            lineno=start_lineno,
                        )
                    )
                    j += qlen
                    break
                j += 1

            i = j
            continue

        i += 1

    return tokens


def read_text_preserving_format(path: Path) -> Tuple[str, str]:
    """Read UTF-8 (with or without BOM) preserving exact line endings.

    Returns `(text, encoding_used)`.
    """
    raw = path.read_bytes()
    if raw.startswith(b"\xef\xbb\xbf"):
        encoding = "utf-8-sig"
    else:
        encoding = "utf-8"
    try:
        text = raw.decode(encoding)
    except UnicodeDecodeError:
        # Fallback for legacy cp1251/latin-1 if encountered
        encoding = "cp1251"
        text = raw.decode(encoding, errors="strict")
    return text, encoding


def write_text_atomic(path: Path, text: str, encoding: str) -> None:
    data = text.encode(encoding)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def normalize_script_path(raw_content: str, is_raw_string: bool) -> str:
    """Normalize a string literal path to a relative POSIX key for matching against `game/`."""
    s = raw_content.strip()
    if not is_raw_string:
        s = s.replace("\\\\", "/")
    s = s.replace("\\", "/")
    while s.startswith("./"):
        s = s[2:]
    s = s.lstrip("/")
    return s


def extract_extension_span(text_slice: str) -> Optional[Tuple[int, int, str]]:
    """Return `(start, end, ext_lower)` for trailing `.png`/`.jpg`/`.jpeg` in `text_slice`."""
    m = re.search(r"(\.(?:png|jpe?g))$", text_slice, re.IGNORECASE)
    if not m:
        return None
    return m.start(1), m.end(1), m.group(1).lower()


def template_to_regex(norm_template: str) -> Optional[re.Pattern[str]]:
    """Convert a Ren'Py/Python path template into a compiled case-insensitive regex.

    Recognizes `[...]`, `%s`/`%d`/`%(...)s`, and `{...}` placeholders.
    Returns `None` if no placeholder is found or if the template is too broad
    (e.g., starts immediately with a placeholder and has no directory prefix).
    """
    combined = re.compile(
        r"(\[[^\[\]\r\n]+\]|%(?:\([^)]+\))?[#0\- +]?\d*(?:\.\d+)?[sdifuxX]|\{[^{}\r\n/=]*\})"
    )
    matches = list(combined.finditer(norm_template))
    if not matches:
        return None

    # Reject overly generic templates like `[img].png` or `%s.jpg` without any path/prefix context
    stripped_static = combined.sub("", norm_template)
    stem_static = re.sub(r"\.(?:png|jpe?g)$", "", stripped_static, flags=re.IGNORECASE)
    if not stem_static or stem_static in {"/", "_"}:
        return None

    parts: List[str] = ["^"]
    last = 0
    for m in matches:
        before = norm_template[last:m.start()]
        parts.append(re.escape(before))
        # If placeholder occupies an entire path segment before '/', allow multi-segment or single-segment
        after_ch = norm_template[m.end():m.end() + 1]
        before_ch = norm_template[m.start() - 1:m.start()] if m.start() > 0 else ""
        if after_ch == "/" and (before_ch == "" or before_ch == "/"):
            parts.append("[^/]+(?:/[^/]+)*")
        else:
            parts.append("[^/]*")
        last = m.end()
    parts.append(re.escape(norm_template[last:]))
    parts.append("$")
    return re.compile("".join(parts), re.IGNORECASE)


def has_format_brace_placeholder(norm_path: str, is_fstr: bool, followed_by_format: bool) -> bool:
    """Return True if `norm_path` contains a real Python format/f-string `{...}` placeholder."""
    for m in BRACE_PLACEHOLDER_RE.finditer(norm_path):
        inner = m.group(0)[1:-1].strip()
        if is_fstr or followed_by_format:
            return True
        # Outside f-string / .format(), ignore common Ren'Py text formatting tags like {b}, {w}, {p}
        if inner.lower() in RENPY_TEXT_TAG_NAMES:
            continue
        return True
    return False


def looks_like_dialogue_sentence(s: str) -> bool:
    """Heuristic to avoid warning on normal dialogue prose that happens to end in `.png`/`.jpg`."""
    if "/" not in s and "\\" not in s:
        if " " in s or any(ch in s for ch in (",", "!", "?", ";", ":")):
            return True
    return False


def resolve_asset_key(norm_key: str, assets: Dict[str, ImageAsset]) -> Optional[str]:
    """Resolve a `.rpy` image path using Ren'Py's built-in search order: `game/` then `game/images/`."""
    if norm_key in assets:
        return norm_key
    if not norm_key.startswith("images/"):
        img_key = f"images/{norm_key}"
        if img_key in assets:
            return img_key
    return None


def asset_key_matches_template(rel_key: str, tpl_re: re.Pattern[str]) -> bool:
    """Match direct `game/` path, implicit `game/images/` subpath, or `tl/<lang>/` overrides."""
    if tpl_re.match(rel_key):
        return True
    if rel_key.startswith("images/") and tpl_re.match(rel_key[7:]):
        return True
    parts = rel_key.split("/", 2)
    if len(parts) == 3 and parts[0] == "tl":
        sub = parts[2]
        if tpl_re.match(sub):
            return True
        if sub.startswith("images/") and tpl_re.match(sub[7:]):
            return True
    return False


def build_translation_links(assets: Dict[str, ImageAsset], uf: UnionFind) -> None:
    """Link `tl/<lang>/<subpath>` override images with their base `<subpath>` image."""
    for rel_key in assets:
        parts = rel_key.split("/")
        if len(parts) >= 3 and parts[0] == "tl":
            base_key = "/".join(parts[2:])
            if base_key in assets:
                uf.union(rel_key, base_key)


def analyze_scripts(
    cfg: RunConfig,
    assets: Dict[str, ImageAsset],
    script_files: List[Path],
    progress: Optional[LiveProgress] = None,
) -> Tuple[
    Dict[str, List[ScriptEdit]],
    UnionFind,
    List[WarningItem],
    Dict[str, Tuple[str, str]],
]:
    """Parse all `.rpy`/`.rpym` scripts, collect candidate edits, atomic groups, and warnings."""
    uf = UnionFind(assets.keys())
    build_translation_links(assets, uf)

    # Index suffixes for helpful warnings about partial/relative paths
    by_suffix: Dict[str, List[str]] = defaultdict(list)
    for rel_key in assets:
        parts = rel_key.split("/")
        for idx in range(1, len(parts)):
            suffix = "/".join(parts[idx:])
            by_suffix[suffix].append(rel_key)

    edits_by_file: Dict[str, List[ScriptEdit]] = defaultdict(list)
    warnings: List[WarningItem] = []
    cached_scripts: Dict[str, Tuple[str, str]] = {}

    has_build_classify_img = False
    has_build_classify_webp = False

    for script_path in script_files:
        rpy_rel = normalize_rel_posix(script_path, cfg.game_dir)
        if progress is not None:
            progress.start_item(rpy_rel)
        try:
            text, encoding = read_text_preserving_format(script_path)
        except Exception as exc:
            warnings.append(
                WarningItem("script_read_error", f"Не удалось прочитать скрипт: {exc}", rpy_rel)
            )
            if progress is not None:
                progress.advance(rel_posix=rpy_rel, status="error")
            continue

        cached_scripts[rpy_rel] = (text, encoding)
        tokens = scan_rpy_strings(text)

        # Quick build.classify check in options.rpy (or any script)
        if "build.classify" in text:
            if re.search(r"build\.classify\s*\([^)]*\.(?:png|jpe?g)", text, re.IGNORECASE):
                has_build_classify_img = True
            if re.search(r"build\.classify\s*\([^)]*\.webp", text, re.IGNORECASE):
                has_build_classify_webp = True

        for tok in tokens:
            content = tok.content
            if not content:
                continue

            is_raw = "r" in tok.prefix.lower()
            is_fstr = "f" in tok.prefix.lower()
            stripped = content.strip()

            # 1) Check inline `{image=...}` text tags inside any string literal
            for tag_m in INLINE_IMAGE_TAG_RE.finditer(content):
                raw_tag_path = tag_m.group(1)
                tag_trimmed = raw_tag_path.strip()
                if not tag_trimmed or URL_SCHEME_RE.match(tag_trimmed):
                    continue
                ext_info = extract_extension_span(raw_tag_path.rstrip())
                if not ext_info:
                    continue
                norm_tag = normalize_script_path(tag_trimmed, is_raw).lower()
                resolved_tag_key = resolve_asset_key(norm_tag, assets)
                if resolved_tag_key is not None:
                    e_start, e_end, old_ext = ext_info
                    abs_start = tok.content_start + tag_m.start(1) + e_start
                    abs_end = tok.content_start + tag_m.start(1) + e_end
                    edits_by_file[rpy_rel].append(
                        ScriptEdit(
                            rpy_rel_posix=rpy_rel,
                            lineno=tok.lineno,
                            ext_start=abs_start,
                            ext_end=abs_end,
                            old_ext=old_ext,
                            new_ext=".webp",
                            kind="inline_tag",
                            matched_display=tag_trimmed,
                            group_key=resolved_tag_key,
                        )
                    )

            # Skip multiline strings or URLs for standalone path matching
            if "\n" in content or "\r" in content or URL_SCHEME_RE.match(stripped):
                continue

            # 2) Detect bare extension strings like ".png", ".jpg" used in dynamic concatenation
            if stripped.lower() in SUPPORTED_SOURCE_EXTS:
                # Ignore obvious non-path checks? Still useful to report concisely
                warnings.append(
                    WarningItem(
                        "dynamic_ext",
                        f"Найдено отдельное расширение '{stripped}' (возможна динамическая сборка пути или проверка типа).",
                        rpy_rel,
                        tok.lineno,
                    )
                )
                continue

            # 3) Check standalone path ending in .png/.jpg/.jpeg
            rstripped = content.rstrip()
            ext_info = extract_extension_span(rstripped)
            if not ext_info:
                continue

            e_start, e_end, old_ext = ext_info
            norm_path = normalize_script_path(stripped, is_raw)
            norm_key = norm_path.lower()

            # 3a) Exact path match (checked BEFORE template matching in case filename contains '[' or '{')
            # Resolves both `game/<path>` and Ren'Py's implicit `game/images/<path>`
            resolved_key = resolve_asset_key(norm_key, assets)
            if resolved_key is not None:
                edits_by_file[rpy_rel].append(
                    ScriptEdit(
                        rpy_rel_posix=rpy_rel,
                        lineno=tok.lineno,
                        ext_start=tok.content_start + e_start,
                        ext_end=tok.content_start + e_end,
                        old_ext=old_ext,
                        new_ext=".webp",
                        kind="exact",
                        matched_display=stripped,
                        group_key=resolved_key,
                    )
                )
                continue

            # Ignore glob patterns like `game/**.png` in build.classify
            if GLOB_WILDCARD_RE.search(norm_path):
                continue

            # 3b) Template path match (`[prefix_]`, `%s`, `{...}`)
            after_tok_pos = tok.content_end + len(tok.quote)
            followed_by_format = text[after_tok_pos:after_tok_pos + 16].lstrip().startswith(".format(")
            has_placeholder = bool(
                RENPY_INTERP_RE.search(norm_path)
                or PRINTF_PLACEHOLDER_RE.search(norm_path)
                or has_format_brace_placeholder(norm_path, is_fstr, followed_by_format)
            )
            if has_placeholder:
                if looks_like_dialogue_sentence(stripped):
                    continue
                tpl_re = template_to_regex(norm_path)
                if tpl_re is None:
                    warnings.append(
                        WarningItem(
                            "dynamic_template",
                            f"Слишком общий шаблон пути '{stripped}' — пропущен, проверьте вручную.",
                            rpy_rel,
                            tok.lineno,
                        )
                    )
                    continue

                matched_keys = [k for k in assets if asset_key_matches_template(k, tpl_re)]
                if matched_keys:
                    # Union all matched assets into a single atomic group
                    anchor = matched_keys[0]
                    for mk in matched_keys[1:]:
                        uf.union(anchor, mk)
                    edits_by_file[rpy_rel].append(
                        ScriptEdit(
                            rpy_rel_posix=rpy_rel,
                            lineno=tok.lineno,
                            ext_start=tok.content_start + e_start,
                            ext_end=tok.content_start + e_end,
                            old_ext=old_ext,
                            new_ext=".webp",
                            kind="template",
                            matched_display=stripped,
                            group_key=anchor,
                        )
                    )
                else:
                    warnings.append(
                        WarningItem(
                            "unmatched_template",
                            f"Шаблон пути '{stripped}' не совпал ни с одним изображением в game/ — оставлен без изменений.",
                            rpy_rel,
                            tok.lineno,
                        )
                    )
                continue

            # 3c) Unmatched path: check if it looks like a subpath of an existing image (e.g. `cg/a.png` for `images/cg/a.png`)
            if norm_key in by_suffix and " " not in norm_key.split("/")[0]:
                candidates = by_suffix[norm_key]
                sample = ", ".join(assets[c].rel_posix for c in candidates[:3])
                warnings.append(
                    WarningItem(
                        "partial_path",
                        f"Ссылка '{stripped}' не найдена от корня game/, но похожа на: {sample}. "
                        f"Если используется префикс пути или config.searchpath, проверьте вручную.",
                        rpy_rel,
                        tok.lineno,
                    )
                )

        if progress is not None:
            progress.advance(rel_posix=rpy_rel, status="converted")

    if has_build_classify_img and not has_build_classify_webp:
        warnings.append(
            WarningItem(
                "build_classify",
                "В build.classify найдены правила для .png/.jpg, но нет правила для .webp. "
                "При сборке релиза добавьте, например: build.classify('game/**.webp', 'archive').",
            )
        )

    return dict(edits_by_file), uf, warnings, cached_scripts


def is_gui_or_flat_png(asset: ImageAsset, img: "Image.Image", ui_max_dim: int) -> bool:
    """Heuristic for `balanced` mode: decide whether a PNG should use lossless WebP.

    Keeps small icons/buttons, GUI strips/frames, 1-bit masks, and ultra-flat graphics
    (<= 32 colors) 100% lossless, while sending large HD renders/sprites — including
    8-bit indexed (`mode="P"`, e.g. pngquant) animation frames and full-screen menu
    backgrounds — to fast high-quality lossy WebP (with lossless alpha).
    """
    w, h = img.size
    if max(w, h) <= ui_max_dim:
        return True
    if img.mode == "1":
        return True

    parts_lower = asset.rel_key.split("/")[:-1]
    in_gui = any(p in GUI_DIR_NAMES for p in parts_lower)
    if in_gui:
        # Keep UI strips (e.g. textbox 1280x185, bars, buttons) and medium frames lossless,
        # but avoid forcing lossless on huge full-screen photographic menu backgrounds.
        if min(w, h) <= ui_max_dim or (w * h) <= (ui_max_dim * 2) ** 2:
            return True

    # Only treat genuinely flat/simple masks or overlays (<= 32 unique colors) as lossless.
    # Avoids trapping 256-color pngquant/PNG-8 HD renders and animation frames in lossless.
    try:
        if img.getcolors(maxcolors=32) is not None:
            return True
    except Exception:
        pass
    return False


def classify_icc_profile(icc_bytes: bytes) -> Tuple[bool, str]:
    """Classify an ICC profile as `(is_standard_srgb, color_space_upper)` (cached)."""
    with _ICC_CACHE_LOCK:
        cached = _ICC_CLASS_CACHE.get(icc_bytes)
    if cached is not None:
        return cached

    result = (True, "UNKNOWN")
    if ImageCms is not None and Image is not None:
        try:
            prof = ImageCms.ImageCmsProfile(io.BytesIO(icc_bytes))
            cs = str(prof.profile.xcolor_space).strip().upper()
            if cs == "RGB":
                srgb = ImageCms.createProfile("sRGB")
                xform = ImageCms.buildTransformFromOpenProfiles(prof, srgb, "RGB", "RGB")
                probe_img = Image.new("RGB", (len(_SRGB_PROBES), 1))
                for idx, rgb in enumerate(_SRGB_PROBES):
                    probe_img.putpixel((idx, 0), rgb)
                converted = ImageCms.applyTransform(probe_img, xform)
                max_diff = 0
                for idx, rgb in enumerate(_SRGB_PROBES):
                    out_rgb = converted.getpixel((idx, 0))
                    max_diff = max(
                        max_diff,
                        abs(out_rgb[0] - rgb[0]),
                        abs(out_rgb[1] - rgb[1]),
                        abs(out_rgb[2] - rgb[2]),
                    )
                result = (max_diff <= 2, cs)
            else:
                result = (False, cs)
        except Exception:
            result = (True, "UNKNOWN")

    with _ICC_CACHE_LOCK:
        _ICC_CLASS_CACHE[icc_bytes] = result
    return result


def convert_to_srgb_pixels(img: "Image.Image", icc_bytes: bytes) -> "Image.Image":
    """Bake non-sRGB ICC color profiles (CMYK, Linear RGB, Display P3, Adobe RGB) into sRGB pixels."""
    if ImageCms is None or Image is None or not icc_bytes:
        return img
    is_srgb, cs = classify_icc_profile(icc_bytes)
    if is_srgb:
        return img
    try:
        src_prof = ImageCms.ImageCmsProfile(io.BytesIO(icc_bytes))
        srgb_prof = ImageCms.createProfile("sRGB")
        if cs == "CMYK" and img.mode == "CMYK":
            return ImageCms.profileToProfile(img, src_prof, srgb_prof, outputMode="RGB")
        if cs == "RGB" and img.mode == "RGB":
            return ImageCms.profileToProfile(img, src_prof, srgb_prof, outputMode="RGB")
        if cs == "RGB" and img.mode == "RGBA":
            rgb_part = ImageCms.profileToProfile(
                img.convert("RGB"), src_prof, srgb_prof, outputMode="RGB"
            )
            rgb_part.putalpha(img.getchannel("A"))
            return rgb_part
    except Exception:
        return img
    return img


def prepare_image_for_webp(
    img: "Image.Image",
    icc_profile: Optional[bytes] = None,
) -> Tuple["Image.Image", bool]:
    """Convert image to WebP-compatible sRGB (`RGB` or `RGBA`), stripping redundant opaque alpha.

    Returns `(converted_img, alpha_was_stripped)`.
    """
    mode = img.mode
    alpha_stripped = False

    if mode == "CMYK" and icc_profile:
        img = convert_to_srgb_pixels(img, icc_profile)
        return img, False

    if mode.startswith("I;16"):
        # Properly scale 16-bit grayscale down to 8-bit instead of clamping
        img = img.point(lambda x: x >> 8).convert("L").convert("RGB")
        return img, False

    if mode == "P":
        if "transparency" in img.info:
            img = img.convert("RGBA")
        else:
            img = img.convert("RGB")
    elif mode in ("LA", "PA", "RGBa"):
        img = img.convert("RGBA")
    elif mode in ("L", "1"):
        if "transparency" in img.info:
            img = img.convert("RGBA")
        else:
            img = img.convert("RGB")
    elif mode not in ("RGB", "RGBA"):
        img = img.convert("RGB")

    # If RGBA is completely opaque (min alpha == 255), drop alpha for smaller WebP & faster loading
    if img.mode == "RGBA":
        alpha = img.getchannel("A")
        extrema = alpha.getextrema()
        if extrema == (255, 255):
            img = img.convert("RGB")
            alpha_stripped = True

    # Bake non-sRGB RGB profiles (e.g. Display P3 / Adobe RGB / Linear RGB) into sRGB pixels
    if icc_profile and img.mode in ("RGB", "RGBA"):
        img = convert_to_srgb_pixels(img, icc_profile)

    return img, alpha_stripped


def convert_single_image(asset: ImageAsset, cfg: RunConfig) -> ConversionOutcome:
    """Convert one image to WebP (temporary file on disk or in-memory during dry-run)."""
    assert Image is not None

    if asset.excluded_reason is not None:
        return ConversionOutcome(
            rel_key=asset.rel_key,
            rel_posix=asset.rel_posix,
            target_rel_posix=asset.target_rel_posix,
            orig_size=asset.orig_size,
            status="skipped",
            reason=asset.excluded_reason,
        )

    is_jpg = asset.ext in (".jpg", ".jpeg")
    if cfg.mode == "lossless" and is_jpg:
        return ConversionOutcome(
            rel_key=asset.rel_key,
            rel_posix=asset.rel_posix,
            target_rel_posix=asset.target_rel_posix,
            orig_size=asset.orig_size,
            status="skipped",
            reason="lossless_mode_skips_jpg",
        )

    tmp_path: Optional[Path] = None
    try:
        with Image.open(asset.abs_path) as raw_img:
            if getattr(raw_img, "is_animated", False) and getattr(raw_img, "n_frames", 1) > 1:
                return ConversionOutcome(
                    rel_key=asset.rel_key,
                    rel_posix=asset.rel_posix,
                    target_rel_posix=asset.target_rel_posix,
                    orig_size=asset.orig_size,
                    status="skipped",
                    reason="animated_png",
                )

            w, h = raw_img.size
            if w > WEBP_MAX_DIM or h > WEBP_MAX_DIM:
                return ConversionOutcome(
                    rel_key=asset.rel_key,
                    rel_posix=asset.rel_posix,
                    target_rel_posix=asset.target_rel_posix,
                    orig_size=asset.orig_size,
                    status="skipped",
                    reason=f"exceeds_webp_max_dim:{w}x{h}",
                    width=w,
                    height=h,
                )

            raw_img.load()
            raw_icc = raw_img.info.get("icc_profile")
            icc_bytes = bytes(raw_icc) if isinstance(raw_icc, (bytes, bytearray)) and raw_icc else None

            # Choose lossless vs lossy encoding
            if is_jpg:
                use_lossless = False
            elif cfg.mode in ("lossless-png", "lossless"):
                use_lossless = True
            elif cfg.mode == "lossy":
                use_lossless = False
            else:
                # balanced mode
                use_lossless = is_gui_or_flat_png(asset, raw_img, cfg.ui_max_dim)

            # In --keep-icc mode, keep raw pixels without baking ICC; otherwise normalize to sRGB and omit ICCP
            img, alpha_stripped = prepare_image_for_webp(
                raw_img,
                icc_profile=None if cfg.keep_icc else icc_bytes,
            )

        save_kwargs: Dict[str, object] = {
            "format": "WEBP",
            "method": cfg.method,
        }
        if cfg.keep_icc and icc_bytes is not None:
            save_kwargs["icc_profile"] = icc_bytes

        if use_lossless:
            save_kwargs["lossless"] = True
            save_kwargs["quality"] = LOSSLESS_EFFORT_BY_METHOD.get(cfg.method, 75)
            save_kwargs["exact"] = cfg.exact
            mode_used = "lossless"
        else:
            save_kwargs["lossless"] = False
            save_kwargs["quality"] = cfg.jpg_quality if is_jpg else cfg.png_quality
            if img.mode == "RGBA":
                save_kwargs["alpha_quality"] = cfg.alpha_quality
            mode_used = "lossy"

        if cfg.dry_run:
            buf = io.BytesIO()
            img.save(buf, **save_kwargs)
            webp_bytes = buf.getvalue()
            # Verify readable
            with Image.open(io.BytesIO(webp_bytes)) as check_img:
                if check_img.size != (w, h):
                    raise ValueError(f"Dimension mismatch after encode: {check_img.size} != {(w, h)}")
                check_img.verify()
            webp_size = len(webp_bytes)
        else:
            fd, tmp_name = tempfile.mkstemp(
                prefix=f".{asset.target_abs_path.stem}.",
                suffix=".webp.tmp",
                dir=str(asset.target_abs_path.parent),
            )
            os.close(fd)
            tmp_path = Path(tmp_name)
            img.save(tmp_path, **save_kwargs)
            # Verify encoded WebP integrity before accepting
            with Image.open(tmp_path) as check_img:
                if check_img.size != (w, h):
                    raise ValueError(f"Dimension mismatch after encode: {check_img.size} != {(w, h)}")
                check_img.verify()
            webp_size = tmp_path.stat().st_size

        return ConversionOutcome(
            rel_key=asset.rel_key,
            rel_posix=asset.rel_posix,
            target_rel_posix=asset.target_rel_posix,
            orig_size=asset.orig_size,
            webp_size=webp_size,
            mode_used=mode_used,
            status="converted",
            temp_path=tmp_path,
            width=w,
            height=h,
            alpha_stripped=alpha_stripped,
        )
    except Exception as exc:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
        return ConversionOutcome(
            rel_key=asset.rel_key,
            rel_posix=asset.rel_posix,
            target_rel_posix=asset.target_rel_posix,
            orig_size=asset.orig_size,
            status="error",
            reason=str(exc),
        )


def cleanup_temp_file(outcome: ConversionOutcome) -> None:
    if outcome.temp_path is not None:
        try:
            outcome.temp_path.unlink(missing_ok=True)
        except OSError:
            pass
        outcome.temp_path = None


def backup_file(src: Path, game_dir: Path, backup_dir: Path) -> None:
    rel = src.relative_to(game_dir)
    dst = backup_dir / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        shutil.copy2(src, dst)


def apply_script_edits(text: str, edits: List[ScriptEdit]) -> str:
    """Apply non-overlapping extension replacements in reverse offset order."""
    # Deduplicate identical spans (e.g., if a tag and standalone path ever overlapped)
    unique_by_span: Dict[Tuple[int, int], ScriptEdit] = {}
    for edit in edits:
        unique_by_span[(edit.ext_start, edit.ext_end)] = edit

    ordered = sorted(unique_by_span.values(), key=lambda e: e.ext_start, reverse=True)
    result = text
    prev_start = len(text) + 1
    for edit in ordered:
        if edit.ext_end > prev_start:
            continue
        result = result[:edit.ext_start] + edit.new_ext + result[edit.ext_end:]
        prev_start = edit.ext_start
    return result


def evaluate_groups(
    uf: UnionFind,
    outcomes: Dict[str, ConversionOutcome],
    min_savings: float,
) -> Tuple[Set[str], List[WarningItem]]:
    """Apply atomic all-or-nothing group rules and size-guard checks.

    Returns `(accepted_rel_keys, group_warnings)`.
    """
    accepted: Set[str] = set()
    group_warnings: List[WarningItem] = []

    for _root, members in uf.groups().items():
        member_outcomes = [outcomes[m] for m in members]
        not_converted = [o for o in member_outcomes if o.status != "converted"]

        if not_converted:
            # If this was a multi-file atomic group and some converted while others failed/skipped,
            # reject the whole group so templates and tl/ overrides never break!
            converted_in_group = [o for o in member_outcomes if o.status == "converted"]
            if converted_in_group:
                reasons = sorted({f"{o.rel_posix} ({o.reason})" for o in not_converted[:3]})
                for o in converted_in_group:
                    cleanup_temp_file(o)
                    o.status = "skipped"
                    o.reason = "atomic_group_aborted"
                group_warnings.append(
                    WarningItem(
                        "atomic_group",
                        f"Группа из {len(members)} файлов оставлена без изменений (чтобы не сломать шаблон/перевод), "
                        f"т.к. часть файлов пропущена: {', '.join(reasons)}",
                    )
                )
            continue

        total_orig = sum(o.orig_size for o in member_outcomes)
        total_webp = sum(o.webp_size for o in member_outcomes)

        if total_orig <= 0:
            savings_pct = 0.0
        else:
            savings_pct = (total_orig - total_webp) * 100.0 / total_orig

        # Strict size check: must save strictly > 0 bytes AND meet min_savings%
        meets_threshold = (total_webp < total_orig) and (savings_pct >= min_savings)
        if not meets_threshold:
            reason = (
                "webp_not_smaller"
                if total_webp >= total_orig
                else f"below_min_savings:{savings_pct:.1f}%<{min_savings:.1f}%"
            )
            for o in member_outcomes:
                cleanup_temp_file(o)
                o.status = "skipped"
                o.reason = reason
            continue

        for o in member_outcomes:
            accepted.add(o.rel_key)

    return accepted, group_warnings


def run_optimizer(cfg: RunConfig) -> Dict[str, object]:
    """Execute the full scan -> convert -> patch `.rpy` -> cleanup pipeline."""
    t0 = time.monotonic()

    if not cfg.fast_dry_run:
        if Image is None or pil_features is None:
            raise RuntimeError(
                "Библиотека Pillow не установлена.\n"
                "Установите её командой:\n"
                "  pip install Pillow\n"
                "или:\n"
                "  pip install -r requirements.txt"
            )
        if not pil_features.check("webp"):
            raise RuntimeError(
                "Установленная версия Pillow собрана без поддержки WebP (libwebp).\n"
                "Переустановите Pillow из официального wheel: pip install --upgrade --force-reinstall Pillow"
            )

    game_dir = resolve_game_dir(cfg.game_dir)
    cfg.game_dir = game_dir

    if cfg.backup_dir is not None:
        cfg.backup_dir = cfg.backup_dir.expanduser().resolve()
        try:
            cfg.backup_dir.relative_to(game_dir)
            raise ValueError("Папка --backup-dir не должна находиться внутри самой папки game/.")
        except ValueError as exc:
            if "не должна" in str(exc):
                raise

    print(f"=== Ren'Py WebP Optimizer ===")
    print(f"Папка game : {game_dir}")
    print(f"Режим      : {cfg.mode} (jpg_q={cfg.jpg_quality}, png_q={cfg.png_quality}, alpha_q={cfg.alpha_quality}, method={cfg.method})")
    if cfg.dry_run:
        mode_label = "FAST DRY-RUN (без кодирования)" if cfg.fast_dry_run else "DRY-RUN (без изменения файлов)"
        print(f"Статус     : {mode_label}")
    if cfg.backup_dir:
        print(f"Бэкап      : {cfg.backup_dir}")
    print()

    # 1. Scan game/
    scan_tty = cfg.show_progress and sys.stdout.isatty()
    scan_t0 = time.monotonic()

    def _on_scan_tick(img_cnt: int, scr_cnt: int) -> None:
        if scan_tty:
            sys.stdout.write(
                f"\r[1/4] Сканирование game/... найдено: {img_cnt} картинок, {scr_cnt} скриптов   "
            )
            sys.stdout.flush()

    assets, script_files, _rpyc_files, _rpa_files, warnings = scan_game_directory(
        cfg, on_scan_tick=_on_scan_tick if scan_tty else None
    )
    scan_dt = time.monotonic() - scan_t0
    if scan_tty:
        sys.stdout.write("\r\x1b[2K" if ANSI_ENABLED else "\r" + " " * 78 + "\r")
    print(
        f"[1/4] Найдено изображений JPG/PNG: {len(assets)}, скриптов .rpy/.rpym: {len(script_files)} "
        f"({scan_dt:.2f} сек)"
    )

    if not assets:
        print("Подходящих изображений JPG/PNG не найдено. Завершение.")
        return {
            "game_dir": str(game_dir),
            "converted_count": 0,
            "skipped_count": 0,
            "error_count": 0,
            "scripts_modified": 0,
            "references_updated": 0,
            "orig_bytes": 0,
            "webp_bytes": 0,
            "saved_bytes": 0,
            "warnings": [asdict(w) for w in warnings],
        }

    # 2. Analyze scripts & build atomic groups
    script_progress = LiveProgress(
        "[2/4] Анализ скриптов",
        len(script_files),
        enabled=cfg.show_progress and len(script_files) > 0,
    )
    try:
        edits_by_file, uf, script_warnings, cached_scripts = analyze_scripts(
            cfg, assets, script_files, progress=script_progress if script_files else None
        )
    finally:
        script_progress.close()
    warnings.extend(script_warnings)

    multi_groups = [m for m in uf.groups().values() if len(m) > 1]
    total_candidate_refs = sum(len(v) for v in edits_by_file.values())
    print(
        f"      Найдено ссылок в .rpy: {total_candidate_refs} "
        f"(атомарных групп шаблонов/переводов: {len(multi_groups)})"
    )

    # Protect unreferenced images under `game/gui/` (not auto-loaded by Ren'Py's `images/` scanner;
    # if unreferenced in `game/*.rpy`, they are likely loaded by `renpy/common/00gui.rpy` or dynamic code).
    if not cfg.include_special:
        referenced_roots = {
            uf.find(e.group_key)
            for edits in edits_by_file.values()
            for e in edits
        }
        for asset in assets.values():
            if (
                asset.excluded_reason is None
                and is_inside_gui_root(asset.rel_key)
                and uf.find(asset.rel_key) not in referenced_roots
            ):
                asset.excluded_reason = "unreferenced_gui_file"

    # 3. Convert images (or fast-dry-run simulate)
    outcomes: Dict[str, ConversionOutcome] = {}
    work_assets: List[ImageAsset] = []

    # Pre-filter excluded/mode-skipped assets so worker threads & ETA track real conversion work
    for asset in assets.values():
        if asset.excluded_reason is not None:
            outcomes[asset.rel_key] = ConversionOutcome(
                rel_key=asset.rel_key,
                rel_posix=asset.rel_posix,
                target_rel_posix=asset.target_rel_posix,
                orig_size=asset.orig_size,
                status="skipped",
                reason=asset.excluded_reason,
            )
        elif cfg.mode == "lossless" and asset.ext in (".jpg", ".jpeg"):
            outcomes[asset.rel_key] = ConversionOutcome(
                rel_key=asset.rel_key,
                rel_posix=asset.rel_posix,
                target_rel_posix=asset.target_rel_posix,
                orig_size=asset.orig_size,
                status="skipped",
                reason="lossless_mode_skips_jpg",
            )
        else:
            work_assets.append(asset)

    # Longest-Processing-Time-first (largest files first) eliminates idle thread tail latency
    work_assets.sort(key=lambda a: a.orig_size, reverse=True)
    total_work_bytes = sum(a.orig_size for a in work_assets)
    pre_skipped = len(outcomes)

    if cfg.fast_dry_run:
        for asset in work_assets:
            outcomes[asset.rel_key] = ConversionOutcome(
                rel_key=asset.rel_key,
                rel_posix=asset.rel_posix,
                target_rel_posix=asset.target_rel_posix,
                orig_size=asset.orig_size,
                webp_size=max(0, asset.orig_size - 1),
                mode_used="simulated",
                status="converted",
            )
    elif work_assets:
        extra_skip = f", пропущено заранее: {pre_skipped}" if pre_skipped else ""
        print(
            f"[3/4] Конвертация в WebP: {len(work_assets)} файлов "
            f"({format_bytes(total_work_bytes)}), потоков: {cfg.workers}{extra_skip}"
        )
        conv_progress = LiveProgress(
            "[3/4] Конвертация",
            len(work_assets),
            total_work_bytes,
            enabled=cfg.show_progress,
            show_savings=True,
            verbose_quiet_non_tty=cfg.verbose,
        )
        done_count = 0
        total_count = len(work_assets)
        aborted = False

        def _convert_worker(item: ImageAsset) -> ConversionOutcome:
            conv_progress.start_item(item.rel_posix)
            return convert_single_image(item, cfg)

        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=cfg.workers) as executor:
                future_map = {
                    executor.submit(_convert_worker, asset): asset
                    for asset in work_assets
                }
                for fut in concurrent.futures.as_completed(future_map):
                    outcome = fut.result()
                    outcomes[outcome.rel_key] = outcome
                    done_count += 1
                    conv_progress.advance(
                        rel_posix=outcome.rel_posix,
                        orig_bytes=outcome.orig_size,
                        webp_bytes=outcome.webp_size,
                        status=outcome.status,
                    )
                    if cfg.verbose:
                        if outcome.status == "converted":
                            pct = (outcome.orig_size - outcome.webp_size) * 100.0 / max(1, outcome.orig_size)
                            conv_progress.log(
                                f"  [{done_count}/{total_count}] {outcome.rel_posix} -> .webp "
                                f"({outcome.mode_used}, {format_bytes(outcome.orig_size)} -> "
                                f"{format_bytes(outcome.webp_size)}, -{pct:.1f}%)"
                            )
                        else:
                            conv_progress.log(
                                f"  [{done_count}/{total_count}] SKIP {outcome.rel_posix} ({outcome.reason})"
                            )
        except KeyboardInterrupt:
            aborted = True
            conv_progress.close(aborted=True)
            print("\n[ПРЕДУПРЕЖДЕНИЕ] Прервано пользователем, очистка временных файлов...")
            for o in outcomes.values():
                cleanup_temp_file(o)
            raise
        finally:
            if not aborted:
                conv_progress.close()
    else:
        print(f"[3/4] Нет файлов для конвертации (пропущено заранее: {pre_skipped}).")

    # Evaluate atomic groups & size guard
    accepted_keys, group_warnings = evaluate_groups(uf, outcomes, cfg.min_savings)
    warnings.extend(group_warnings)

    # Filter script edits to ONLY those whose target atomic group was accepted
    accepted_edits_by_file: Dict[str, List[ScriptEdit]] = {}
    for rpy_rel, edits in edits_by_file.items():
        valid = [e for e in edits if e.group_key in accepted_keys]
        if valid:
            accepted_edits_by_file[rpy_rel] = valid

    # 4. Commit phase (only when not dry_run):
    #    Order: (a) place final .webp files -> (b) patch .rpy files -> (c) delete originals
    scripts_modified = 0
    total_refs_updated = sum(len(v) for v in accepted_edits_by_file.values())

    if not cfg.dry_run:
        total_apply_ops = len(accepted_keys) + len(accepted_edits_by_file) + len(accepted_keys)
        apply_progress = LiveProgress(
            "[4/4] Применение",
            total_apply_ops,
            enabled=cfg.show_progress and total_apply_ops > 0,
        )
        try:
            # (a) Move temp .webp files into final target paths
            placed_webps: List[Path] = []
            try:
                for key in sorted(accepted_keys):
                    asset = assets[key]
                    outcome = outcomes[key]
                    assert outcome.temp_path is not None
                    apply_progress.start_item(asset.target_rel_posix)
                    os.replace(outcome.temp_path, asset.target_abs_path)
                    outcome.temp_path = None
                    placed_webps.append(asset.target_abs_path)
                    apply_progress.advance(rel_posix=asset.target_rel_posix, status="converted")
            except Exception as exc:
                for o in outcomes.values():
                    cleanup_temp_file(o)
                raise RuntimeError(f"Ошибка при сохранении WebP файла: {exc}") from exc

            # (b) Patch .rpy / .rpym scripts
            for rpy_rel, edits in sorted(accepted_edits_by_file.items()):
                script_path = game_dir / Path(*rpy_rel.split("/"))
                apply_progress.start_item(rpy_rel)
                text, encoding = cached_scripts[rpy_rel]
                new_text = apply_script_edits(text, edits)
                if new_text != text:
                    if cfg.backup_dir is not None:
                        backup_file(script_path, game_dir, cfg.backup_dir)
                    write_text_atomic(script_path, new_text, encoding)
                    scripts_modified += 1

                    # Handle companion .rpyc file
                    rpyc_ext = ".rpyc" if script_path.suffix.lower() == ".rpy" else ".rpymc"
                    rpyc_path = script_path.with_suffix(rpyc_ext)
                    if rpyc_path.exists():
                        if cfg.clean_rpyc:
                            if cfg.backup_dir is not None:
                                backup_file(rpyc_path, game_dir, cfg.backup_dir)
                            try:
                                rpyc_path.unlink()
                            except OSError as exc:
                                warnings.append(
                                    WarningItem("rpyc_clean", f"Не удалось удалить {rpyc_path.name}: {exc}", rpy_rel)
                                )
                        else:
                            # Ensure .rpy mtime is strictly newer than .rpyc so Ren'Py recompiles it
                            try:
                                rpyc_mtime = rpyc_path.stat().st_mtime
                                rpy_mtime = script_path.stat().st_mtime
                                if rpy_mtime <= rpyc_mtime:
                                    new_mtime = rpyc_mtime + 2.0
                                    os.utime(script_path, (new_mtime, new_mtime))
                            except OSError:
                                pass
                apply_progress.advance(rel_posix=rpy_rel, status="converted")

            # (c) Backup and remove original JPG/PNG files (unless --keep-originals)
            for key in sorted(accepted_keys):
                asset = assets[key]
                apply_progress.start_item(asset.rel_posix)
                if cfg.backup_dir is not None:
                    backup_file(asset.abs_path, game_dir, cfg.backup_dir)
                if not cfg.keep_originals:
                    try:
                        asset.abs_path.unlink()
                    except OSError as exc:
                        warnings.append(
                            WarningItem(
                                "delete_original",
                                f"WebP создан, но не удалось удалить оригинал '{asset.rel_posix}': {exc}",
                                asset.rel_posix,
                            )
                        )
                apply_progress.advance(rel_posix=asset.rel_posix, status="converted")

            # (d) Optional bytecode cache cleanup
            if cfg.clean_cache:
                cache_dir = game_dir / "cache"
                if cache_dir.is_dir():
                    for bfile in cache_dir.glob("bytecode*.rpyb"):
                        try:
                            bfile.unlink()
                        except OSError as exc:
                            warnings.append(
                                WarningItem("cache_clean", f"Не удалось удалить кэш {bfile.name}: {exc}")
                            )
        finally:
            apply_progress.close()
        print(
            f"      Применено: WebP файлов = {len(accepted_keys)}, "
            f"обновлено скриптов = {scripts_modified}"
        )
    else:
        scripts_modified = len(accepted_edits_by_file)
        if cfg.verbose and accepted_edits_by_file:
            print("\n[DRY-RUN] Запланированные правки в скриптах:")
            for rpy_rel, edits in sorted(accepted_edits_by_file.items()):
                for e in edits:
                    print(f"  {rpy_rel}:{e.lineno} [{e.kind}] {e.matched_display} ({e.old_ext} -> {e.new_ext})")

    # Summary statistics
    converted_outcomes = [outcomes[k] for k in sorted(accepted_keys)]
    skipped_outcomes = [o for o in outcomes.values() if o.status == "skipped"]
    error_outcomes = [o for o in outcomes.values() if o.status == "error"]

    orig_bytes = sum(o.orig_size for o in converted_outcomes)
    webp_bytes = sum(o.webp_size for o in converted_outcomes)
    saved_bytes = orig_bytes - webp_bytes
    saved_pct = (saved_bytes * 100.0 / orig_bytes) if orig_bytes > 0 else 0.0
    elapsed = time.monotonic() - t0

    lossless_cnt = sum(1 for o in converted_outcomes if o.mode_used == "lossless")
    lossy_cnt = sum(1 for o in converted_outcomes if o.mode_used == "lossy")

    skip_reasons: Dict[str, int] = defaultdict(int)
    for o in skipped_outcomes:
        skip_reasons[o.reason] += 1

    print()
    print("=== Итоги ===")
    prefix = "[DRY-RUN] " if cfg.dry_run else ""
    print(f"{prefix}Конвертировано изображений : {len(converted_outcomes)} (lossy: {lossy_cnt}, lossless: {lossless_cnt})")
    print(f"{prefix}Пропущено изображений      : {len(skipped_outcomes)}")
    if skip_reasons:
        for reason, count in sorted(skip_reasons.items(), key=lambda x: (-x[1], x[0])):
            print(f"    - {reason}: {count}")
    if error_outcomes:
        print(f"{prefix}Ошибок конвертации         : {len(error_outcomes)}")
        for o in error_outcomes[:10]:
            print(f"    - {o.rel_posix}: {o.reason}")
    print(f"{prefix}Обновлено файлов .rpy      : {scripts_modified} (заменено ссылок: {total_refs_updated})")
    if not cfg.fast_dry_run:
        print(
            f"{prefix}Размер до -> после         : {format_bytes(orig_bytes)} -> {format_bytes(webp_bytes)} "
            f"(экономия: {format_bytes(saved_bytes)}, {saved_pct:.1f}%)"
        )
    print(f"Время выполнения           : {elapsed:.2f} сек")

    if warnings:
        print(f"\nПредупреждения ({len(warnings)}):")
        for w in warnings[:25]:
            loc = ""
            if w.file:
                loc = f"{w.file}:{w.lineno} - " if w.lineno else f"{w.file} - "
            print(f"  [!] [{w.category}] {loc}{w.message}")
        if len(warnings) > 25:
            print(f"  ... и ещё {len(warnings) - 25} предупреждений (используйте --report для полного списка)")

    report: Dict[str, object] = {
        "game_dir": str(game_dir),
        "dry_run": cfg.dry_run,
        "mode": cfg.mode,
        "converted_count": len(converted_outcomes),
        "skipped_count": len(skipped_outcomes),
        "error_count": len(error_outcomes),
        "scripts_modified": scripts_modified,
        "references_updated": total_refs_updated,
        "orig_bytes": orig_bytes,
        "webp_bytes": webp_bytes,
        "saved_bytes": saved_bytes,
        "saved_percent": round(saved_pct, 2),
        "elapsed_seconds": round(elapsed, 2),
        "converted_files": [
            {
                "source": o.rel_posix,
                "target": o.target_rel_posix,
                "mode": o.mode_used,
                "orig_bytes": o.orig_size,
                "webp_bytes": o.webp_size,
                "width": o.width,
                "height": o.height,
                "alpha_stripped": o.alpha_stripped,
            }
            for o in converted_outcomes
        ],
        "skipped_files": [
            {
                "source": o.rel_posix,
                "reason": o.reason,
                "orig_bytes": o.orig_size,
            }
            for o in sorted(skipped_outcomes, key=lambda x: x.rel_posix)
        ],
        "error_files": [
            {
                "source": o.rel_posix,
                "error": o.reason,
            }
            for o in sorted(error_outcomes, key=lambda x: x.rel_posix)
        ],
        "script_edits": {
            rpy_rel: [
                {
                    "line": e.lineno,
                    "kind": e.kind,
                    "path": e.matched_display,
                    "old_ext": e.old_ext,
                    "new_ext": e.new_ext,
                }
                for e in edits
            ]
            for rpy_rel, edits in sorted(accepted_edits_by_file.items())
        },
        "warnings": [asdict(w) for w in warnings],
    }

    if cfg.report_path is not None:
        report_abs = cfg.report_path.expanduser().resolve()
        report_abs.parent.mkdir(parents=True, exist_ok=True)
        report_abs.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nОтчёт сохранён: {report_abs}")

    return report


def parse_args(argv: Optional[Sequence[str]] = None) -> RunConfig:
    parser = argparse.ArgumentParser(
        prog="renpy_to_webp.py",
        description=(
            "Конвертирует JPG/PNG в WebP в папке game/ Ren'Py-новеллы с сохранением качества "
            "и обновляет ссылки на сконвертированные картинки во всех .rpy/.rpym файлах."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Примеры:\n"
            "  python renpy_to_webp.py \"D:\\Novel\\game\" --dry-run\n"
            "  python renpy_to_webp.py \"D:\\Novel\\game\" --backup-dir \"D:\\Novel_backup\"\n"
            "  python renpy_to_webp.py \"D:\\Novel\\game\" --mode lossless-png --jpg-quality 90\n"
        ),
    )
    parser.add_argument(
        "game_dir",
        type=Path,
        help="Путь к папке game/ Ren'Py-новеллы (или к корню проекта с подпапкой game/)",
    )
    parser.add_argument(
        "--mode",
        choices=("balanced", "lossless-png", "lossy", "lossless"),
        default="balanced",
        help=(
            "Режим сжатия (по умолчанию: balanced). "
            "balanced: JPG и крупные PNG -> high-quality lossy (альфа lossless), "
            "GUI/мелкие/плоские PNG -> lossless WebP; "
            "lossless-png: все PNG без потерь, JPG -> high-quality lossy; "
            "lossy: всё в lossy WebP; "
            "lossless: только PNG без потерь (JPG пропускаются)."
        ),
    )
    parser.add_argument(
        "--jpg-quality",
        type=int,
        default=88,
        help="Качество WebP для JPG/JPEG (1-100, по умолчанию: 88).",
    )
    parser.add_argument(
        "--png-quality",
        type=int,
        default=90,
        help="Качество WebP для lossy PNG (1-100, по умолчанию: 90).",
    )
    parser.add_argument(
        "--alpha-quality",
        type=int,
        default=100,
        help="Качество альфа-канала для lossy RGBA PNG (0-100, 100 = без потерь, по умолчанию: 100).",
    )
    parser.add_argument(
        "--method",
        type=int,
        default=4,
        choices=range(0, 7),
        metavar="{0..6}",
        help=(
            "Усилие сжатия libwebp (0 = максимально быстро, 4 = оптимальный баланс скорости и веса [по умолчанию], "
            "6 = максимальное сжатие, но в 10-15x медленнее на RGBA/lossless)."
        ),
    )
    parser.add_argument(
        "--no-exact",
        action="store_true",
        help="В lossless WebP разрешить обнуление RGB под полностью прозрачными пикселями (чуть меньше вес).",
    )
    parser.add_argument(
        "--ui-max-dim",
        type=int,
        default=256,
        help="В режиме balanced: PNG со стороной <= N пикселей кодируются lossless (по умолчанию: 256).",
    )
    parser.add_argument(
        "--min-savings",
        type=float,
        default=0.0,
        help="Минимальная экономия размера в %% для замены файла (по умолчанию: 0.0 — любой файл строго меньше оригинала).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Пробный запуск: кодирует в память для точного расчёта экономии, но ничего не меняет на диске.",
    )
    parser.add_argument(
        "--fast-dry-run",
        action="store_true",
        help="Мгновенный пробный запуск без кодирования (проверка найденных файлов, шаблонов и ссылок в .rpy).",
    )
    parser.add_argument(
        "--keep-originals",
        action="store_true",
        help="Не удалять исходные JPG/PNG после успешной конвертации и обновления .rpy.",
    )
    parser.add_argument(
        "--backup-dir",
        type=Path,
        default=None,
        help="Папка для резервных копий исходных картинок и изменённых .rpy (вне папки game/).",
    )
    parser.add_argument(
        "--exclude",
        action="append",
        default=[],
        help="Glob-маска пути относительно game/ для исключения (можно указывать несколько раз, напр. 'gui/special/**').",
    )
    parser.add_argument(
        "--include-special",
        action="store_true",
        help=(
            "Также конвертировать служебные файлы и стандартный GUI Ren'Py "
            "(gui/button, gui/phone, gui/bar, gui/scrollbar, gui/slider, неупомянутые файлы в gui/, "
            "presplash*, window_icon.png, android-*, ios-*, web-*). "
            "Осторожно: стандартный движок Ren'Py (00gui.rpy) ожидает .png в gui/button/!"
        ),
    )
    parser.add_argument(
        "--clean-rpyc",
        action="store_true",
        help="Удалять парные .rpyc/.rpymc файлы для изменённых .rpy (Ren'Py пересоберёт их при запуске).",
    )
    parser.add_argument(
        "--clean-cache",
        action="store_true",
        help="Очистить game/cache/bytecode*.rpyb после обновления скриптов.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, os.cpu_count() or 4),
        help="Количество параллельных потоков кодирования (по умолчанию: число ядер CPU).",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Путь для сохранения подробного JSON-отчёта.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Подробный вывод по каждому файлу.",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Отключить визуальный прогрессбар.",
    )
    parser.add_argument(
        "--keep-icc",
        action="store_true",
        help=(
            "Сохранять исходный ICC-профиль (чанк ICCP) внутри WebP. "
            "По умолчанию цвета приводятся к sRGB и ICCP удаляется (экономит вес и предотвращает потемнение в ряде просмотрщиков Windows)."
        ),
    )

    ns = parser.parse_args(argv)

    for name, val, lo, hi in (
        ("--jpg-quality", ns.jpg_quality, 1, 100),
        ("--png-quality", ns.png_quality, 1, 100),
        ("--alpha-quality", ns.alpha_quality, 0, 100),
    ):
        if not (lo <= val <= hi):
            parser.error(f"Параметр {name} должен быть в диапазоне {lo}..{hi}")
    if ns.min_savings < 0 or ns.min_savings >= 100:
        parser.error("Параметр --min-savings должен быть в диапазоне 0..99.9")
    if ns.workers < 1:
        parser.error("Параметр --workers должен быть >= 1")

    return RunConfig(
        game_dir=ns.game_dir,
        mode=ns.mode,
        jpg_quality=ns.jpg_quality,
        png_quality=ns.png_quality,
        alpha_quality=ns.alpha_quality,
        method=ns.method,
        exact=not ns.no_exact,
        ui_max_dim=ns.ui_max_dim,
        min_savings=ns.min_savings,
        dry_run=ns.dry_run or ns.fast_dry_run,
        fast_dry_run=ns.fast_dry_run,
        keep_originals=ns.keep_originals,
        backup_dir=ns.backup_dir,
        excludes=ns.exclude,
        include_special=ns.include_special,
        clean_rpyc=ns.clean_rpyc,
        clean_cache=ns.clean_cache,
        workers=ns.workers,
        report_path=ns.report,
        verbose=ns.verbose,
        show_progress=not ns.no_progress,
        keep_icc=ns.keep_icc,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    configure_console_encoding()
    try:
        cfg = parse_args(argv)
        run_optimizer(cfg)
        return 0
    except KeyboardInterrupt:
        print("\nОперация прервана пользователем.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
