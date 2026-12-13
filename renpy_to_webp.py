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
import fnmatch
import io
import json
import os
import re
import shutil
import sys
import tempfile
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

try:
    from PIL import Image, features as pil_features
except ImportError:
    Image = None  # type: ignore[assignment]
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

DEFAULT_ROOT_SPECIAL_NAMES = {
    "presplash.png",
    "presplash.jpg",
    "presplash.jpeg",
}

DEFAULT_ROOT_SPECIAL_PREFIXES = (
    "android-",
    "ios-",
    "web-",
)

GUI_DIR_NAMES = {"gui", "ui", "interface", "icons", "icon", "cursors", "cursor"}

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
    method: int = 6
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
    for stream in (sys.stdout, sys.stderr):
        try:
            if hasattr(stream, "reconfigure"):
                stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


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


def get_exclusion_reason(rel_posix: str, cfg: RunConfig) -> Optional[str]:
    parts_lower = tuple(rel_posix.lower().split("/"))
    filename_lower = parts_lower[-1]

    if is_in_excluded_dir(parts_lower):
        return "system_dir"

    if not cfg.include_special:
        if filename_lower in DEFAULT_SPECIAL_FILENAMES:
            return "special_renpy_file"
        if len(parts_lower) == 1:
            if filename_lower in DEFAULT_ROOT_SPECIAL_NAMES:
                return "special_renpy_file"
            if any(filename_lower.startswith(pref) for pref in DEFAULT_ROOT_SPECIAL_PREFIXES):
                return "special_renpy_file"

    for pat in cfg.excludes:
        if glob_matches_posix(rel_posix, pat):
            return f"excluded_by_pattern:{pat}"

    return None


def scan_game_directory(
    cfg: RunConfig,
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

    for root, dirs, files in os.walk(game_dir):
        root_path = Path(root)
        # Prune always-excluded directories so we never walk saves/cache/etc.
        dirs[:] = sorted(
            d for d in dirs if d.lower() not in ALWAYS_EXCLUDED_DIRS
        )
        for fname in sorted(files):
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


def asset_key_matches_template(rel_key: str, tpl_re: re.Pattern[str]) -> bool:
    """Match either the direct path relative to `game/` or its `tl/<lang>/` override subpath."""
    if tpl_re.match(rel_key):
        return True
    parts = rel_key.split("/", 2)
    if len(parts) == 3 and parts[0] == "tl":
        if tpl_re.match(parts[2]):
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
        try:
            text, encoding = read_text_preserving_format(script_path)
        except Exception as exc:
            warnings.append(
                WarningItem("script_read_error", f"Не удалось прочитать скрипт: {exc}", rpy_rel)
            )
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
                if norm_tag in assets:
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
                            group_key=norm_tag,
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
            if norm_key in assets:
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
                        group_key=norm_key,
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
    """Heuristic for `balanced` mode: decide whether a PNG should use lossless WebP."""
    parts_lower = asset.rel_key.split("/")[:-1]
    if any(p in GUI_DIR_NAMES for p in parts_lower):
        return True
    w, h = img.size
    if max(w, h) <= ui_max_dim:
        return True
    if img.mode in ("1", "P"):
        return True
    # Fast check: returns None as soon as > 256 unique colors are encountered
    try:
        if img.getcolors(maxcolors=256) is not None:
            return True
    except Exception:
        pass
    return False


def prepare_image_for_webp(img: "Image.Image") -> Tuple["Image.Image", bool]:
    """Convert image to WebP-compatible mode (`RGB` or `RGBA`), stripping redundant opaque alpha.

    Returns `(converted_img, alpha_was_stripped)`.
    """
    mode = img.mode
    alpha_stripped = False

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
            icc_profile = raw_img.info.get("icc_profile")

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

            img, alpha_stripped = prepare_image_for_webp(raw_img)

        save_kwargs: Dict[str, object] = {
            "format": "WEBP",
            "method": cfg.method,
        }
        if isinstance(icc_profile, (bytes, bytearray)) and icc_profile:
            save_kwargs["icc_profile"] = bytes(icc_profile)

        if use_lossless:
            save_kwargs["lossless"] = True
            save_kwargs["quality"] = 100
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
    assets, script_files, _rpyc_files, _rpa_files, warnings = scan_game_directory(cfg)
    print(f"[1/4] Найдено изображений JPG/PNG: {len(assets)}, скриптов .rpy/.rpym: {len(script_files)}")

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
    edits_by_file, uf, script_warnings, cached_scripts = analyze_scripts(cfg, assets, script_files)
    warnings.extend(script_warnings)

    multi_groups = [m for m in uf.groups().values() if len(m) > 1]
    total_candidate_refs = sum(len(v) for v in edits_by_file.values())
    print(
        f"[2/4] Анализ скриптов завершён: найдено ссылок {total_candidate_refs} "
        f"(атомарных групп шаблонов/переводов: {len(multi_groups)})"
    )

    # 3. Convert images (or fast-dry-run simulate)
    outcomes: Dict[str, ConversionOutcome] = {}
    asset_list = list(assets.values())

    if cfg.fast_dry_run:
        for asset in asset_list:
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
                outcomes[asset.rel_key] = ConversionOutcome(
                    rel_key=asset.rel_key,
                    rel_posix=asset.rel_posix,
                    target_rel_posix=asset.target_rel_posix,
                    orig_size=asset.orig_size,
                    webp_size=max(0, asset.orig_size - 1),
                    mode_used="simulated",
                    status="converted",
                )
    else:
        print(f"[3/4] Конвертация изображений в WebP (потоков: {cfg.workers})...")
        done_count = 0
        total_count = len(asset_list)
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=cfg.workers) as executor:
                future_map = {
                    executor.submit(convert_single_image, asset, cfg): asset
                    for asset in asset_list
                }
                for fut in concurrent.futures.as_completed(future_map):
                    outcome = fut.result()
                    outcomes[outcome.rel_key] = outcome
                    done_count += 1
                    if cfg.verbose:
                        if outcome.status == "converted":
                            pct = (outcome.orig_size - outcome.webp_size) * 100.0 / max(1, outcome.orig_size)
                            print(
                                f"  [{done_count}/{total_count}] {outcome.rel_posix} -> .webp "
                                f"({outcome.mode_used}, {format_bytes(outcome.orig_size)} -> "
                                f"{format_bytes(outcome.webp_size)}, -{pct:.1f}%)"
                            )
                        else:
                            print(
                                f"  [{done_count}/{total_count}] SKIP {outcome.rel_posix} ({outcome.reason})"
                            )
                    elif done_count == total_count or done_count % 50 == 0:
                        print(f"  Обработано {done_count}/{total_count}...")
        except KeyboardInterrupt:
            print("\n[ПРЕДУПРЕЖДЕНИЕ] Прервано пользователем, очистка временных файлов...")
            for o in outcomes.values():
                cleanup_temp_file(o)
            raise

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
        print(f"[4/4] Применение изменений: WebP файлов = {len(accepted_keys)}, скриптов к обновлению = {len(accepted_edits_by_file)}...")

        # (a) Move temp .webp files into final target paths
        placed_webps: List[Path] = []
        try:
            for key in sorted(accepted_keys):
                asset = assets[key]
                outcome = outcomes[key]
                assert outcome.temp_path is not None
                os.replace(outcome.temp_path, asset.target_abs_path)
                outcome.temp_path = None
                placed_webps.append(asset.target_abs_path)
        except Exception as exc:
            # Clean up any leftover temp files
            for o in outcomes.values():
                cleanup_temp_file(o)
            raise RuntimeError(f"Ошибка при сохранении WebP файла: {exc}") from exc

        # (b) Patch .rpy / .rpym scripts
        for rpy_rel, edits in sorted(accepted_edits_by_file.items()):
            script_path = game_dir / Path(*rpy_rel.split("/"))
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

        # (c) Backup and remove original JPG/PNG files (unless --keep-originals)
        for key in sorted(accepted_keys):
            asset = assets[key]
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
        default=6,
        choices=range(0, 7),
        metavar="{0..6}",
        help="Усилие сжатия libwebp (0 = быстро, 6 = минимальный вес при лучшем качестве, по умолчанию: 6).",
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
        help="Также конвертировать служебные файлы Ren'Py (presplash.*, window_icon.png, android-*, ios-*, web-*).",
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
