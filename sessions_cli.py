"""Browse, search, and export saved translation sessions.

A `SessionRecorder` writes each run to `sessions/<UTC-timestamp>/` as a triple
of `session.wav`, `transcript.jsonl`, and `session.sqlite`. This module is the
read-side companion: a small, dependency-free CLI for inspecting that archive
without dropping into raw `sqlite3`.

    python sessions_cli.py list
    python sessions_cli.py show 20260429-014532
    python sessions_cli.py search "thank you"
    python sessions_cli.py export 20260429 --format md > out.md
    python sessions_cli.py stats

Session IDs accept any unique prefix, so `show 20260429` works as long as
exactly one session matches.
"""
from __future__ import annotations

import argparse
import html
import json
import os
import sqlite3
import sys
import wave
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

try:
    # Use the project's storage settings when the runtime deps are present.
    from config import CONFIG as _CONFIG  # type: ignore[assignment]
    _STORAGE = _CONFIG.storage
except ImportError:
    # Standalone fallback: matches StorageConfig defaults so this CLI is
    # usable even on machines without the heavy ASR/TTS deps installed.
    @dataclass(frozen=True)
    class _FallbackStorage:
        base_dir: Path = Path("sessions")
        db_filename: str = "session.sqlite"
        transcript_filename: str = "transcript.jsonl"
        audio_filename: str = "session.wav"
    _STORAGE = _FallbackStorage()


# ANSI color palette cycled across speakers. Disabled when stdout is not a
# TTY or NO_COLOR is set (https://no-color.org/).
_PALETTE = ("\033[36m", "\033[35m", "\033[33m", "\033[32m", "\033[34m", "\033[31m")
_DIM = "\033[2m"
_BOLD = "\033[1m"
_RESET = "\033[0m"


def _color_enabled(stream=sys.stdout) -> bool:
    if os.environ.get("NO_COLOR"):
        return False
    return hasattr(stream, "isatty") and stream.isatty()


@dataclass
class Segment:
    speaker: str
    start: float
    end: float
    source_language: str | None
    target_language: str
    original: str
    translation: str


@dataclass
class SessionInfo:
    session_id: str
    path: Path
    segment_count: int
    duration_seconds: float
    speakers: list[str]
    languages: list[str]   # source languages observed
    target_language: str | None
    started_at: datetime | None


# -------- discovery & loading --------

def _sessions_root() -> Path:
    return _STORAGE.base_dir


def _session_dirs(root: Path) -> list[Path]:
    if not root.exists():
        return []
    return sorted(p for p in root.iterdir() if p.is_dir() and (p / _STORAGE.db_filename).exists())


def _resolve_session(prefix: str) -> Path:
    """Resolve a session id (or unique prefix) to its directory."""
    root = _sessions_root()
    candidates = [p for p in _session_dirs(root) if p.name.startswith(prefix)]
    if not candidates:
        raise SystemExit(f"no session matches '{prefix}' under {root}")
    if len(candidates) > 1:
        names = ", ".join(p.name for p in candidates[:5])
        suffix = "..." if len(candidates) > 5 else ""
        raise SystemExit(f"prefix '{prefix}' is ambiguous: {names}{suffix}")
    return candidates[0]


def _load_segments(session_dir: Path) -> list[Segment]:
    db_path = session_dir / _STORAGE.db_filename
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute(
            """SELECT speaker, start_seconds, end_seconds,
                      source_language, target_language,
                      original_text, translation
                 FROM segments
                ORDER BY start_seconds"""
        ).fetchall()
    return [
        Segment(speaker=r[0], start=r[1], end=r[2], source_language=r[3],
                target_language=r[4], original=r[5], translation=r[6])
        for r in rows
    ]


def _wav_duration(session_dir: Path) -> float:
    wav_path = session_dir / _STORAGE.audio_filename
    if not wav_path.exists():
        return 0.0
    try:
        with wave.open(str(wav_path), "rb") as w:
            frames = w.getnframes()
            rate = w.getframerate() or 1
            return frames / rate
    except wave.Error:
        return 0.0


def _summarize(session_dir: Path) -> SessionInfo:
    segments = _load_segments(session_dir)
    speakers: list[str] = []
    languages: list[str] = []
    target: str | None = None
    for s in segments:
        if s.speaker not in speakers:
            speakers.append(s.speaker)
        if s.source_language and s.source_language not in languages:
            languages.append(s.source_language)
        target = target or s.target_language

    duration = _wav_duration(session_dir)
    if not duration and segments:
        duration = max(s.end for s in segments)

    started_at: datetime | None = None
    try:
        started_at = datetime.strptime(session_dir.name, "%Y%m%d-%H%M%S")
    except ValueError:
        pass

    return SessionInfo(
        session_id=session_dir.name,
        path=session_dir,
        segment_count=len(segments),
        duration_seconds=duration,
        speakers=speakers,
        languages=languages,
        target_language=target,
        started_at=started_at,
    )


# -------- formatting --------

def _format_duration(seconds: float) -> str:
    seconds = max(0.0, seconds)
    h, rem = divmod(int(seconds), 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}:{m:02d}:{s:02d}" if h else f"{m:d}:{s:02d}"


def _format_srt_timestamp(seconds: float) -> str:
    seconds = max(0.0, seconds)
    h, rem = divmod(int(seconds), 3600)
    m, s = divmod(rem, 60)
    ms = int(round((seconds - int(seconds)) * 1000))
    if ms == 1000:
        ms, s = 0, s + 1
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


class SpeakerColors:
    """Stable color assignment per speaker for the current run."""

    def __init__(self, enabled: bool) -> None:
        self.enabled = enabled
        self._assigned: dict[str, str] = {}

    def wrap(self, speaker: str, text: str, *, bold: bool = False) -> str:
        if not self.enabled:
            return text
        color = self._assigned.get(speaker)
        if color is None:
            color = _PALETTE[len(self._assigned) % len(_PALETTE)]
            self._assigned[speaker] = color
        prefix = (_BOLD + color) if bold else color
        return f"{prefix}{text}{_RESET}"

    def dim(self, text: str) -> str:
        return f"{_DIM}{text}{_RESET}" if self.enabled else text


# -------- commands --------

def cmd_list(args: argparse.Namespace) -> int:
    root = _sessions_root()
    dirs = _session_dirs(root)
    if not dirs:
        print(f"no sessions found under {root}/")
        return 0

    if args.limit:
        dirs = dirs[-args.limit:]

    rows: list[tuple[str, str, str, str, str, str]] = []
    for d in dirs:
        info = _summarize(d)
        when = info.started_at.strftime("%Y-%m-%d %H:%M") if info.started_at else "?"
        rows.append((
            info.session_id,
            when,
            _format_duration(info.duration_seconds),
            str(info.segment_count),
            ", ".join(info.speakers) or "—",
            f"{', '.join(info.languages) or '?'} → {info.target_language or '?'}",
        ))

    headers = ("SESSION", "STARTED", "DURATION", "SEGS", "SPEAKERS", "LANGUAGES")
    widths = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(headers)]
    sep = "  "

    enabled = _color_enabled() and not args.no_color
    bold = (lambda t: f"{_BOLD}{t}{_RESET}") if enabled else (lambda t: t)
    print(sep.join(bold(h.ljust(widths[i])) for i, h in enumerate(headers)))
    for row in rows:
        print(sep.join(cell.ljust(widths[i]) for i, cell in enumerate(row)))
    return 0


def cmd_show(args: argparse.Namespace) -> int:
    session_dir = _resolve_session(args.session)
    info = _summarize(session_dir)
    segments = _load_segments(session_dir)

    enabled = _color_enabled() and not args.no_color
    colors = SpeakerColors(enabled)

    print(f"session : {info.session_id}")
    print(f"path    : {info.path}")
    print(f"duration: {_format_duration(info.duration_seconds)}  ({info.segment_count} segments)")
    print(f"speakers: {', '.join(info.speakers) or '—'}")
    print(f"langs   : {', '.join(info.languages) or '?'} → {info.target_language or '?'}")
    print()
    if not segments:
        print("(empty transcript)")
        return 0

    for seg in segments:
        ts = colors.dim(f"[{_format_duration(seg.start)}]")
        speaker = colors.wrap(seg.speaker, seg.speaker, bold=True)
        lang = f"{seg.source_language or '?'} → {seg.target_language}"
        header = f"{ts} {speaker} {colors.dim('(' + lang + ')')}"
        print(header)
        if seg.original:
            print(f"  {seg.original}")
        if seg.translation and seg.translation != seg.original:
            print(f"  {colors.wrap(seg.speaker, '↳ ' + seg.translation)}")
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    needle = args.query
    needle_lower = needle.lower()
    root = _sessions_root()
    dirs = _session_dirs(root)
    if not dirs:
        print(f"no sessions found under {root}/")
        return 0

    enabled = _color_enabled() and not args.no_color
    hi = (lambda t: f"{_BOLD}\033[33m{t}{_RESET}") if enabled else (lambda t: t)
    dim = (lambda t: f"{_DIM}{t}{_RESET}") if enabled else (lambda t: t)

    def highlight(text: str) -> str:
        if not enabled:
            return text
        out, i = [], 0
        lower = text.lower()
        while True:
            j = lower.find(needle_lower, i)
            if j < 0:
                out.append(text[i:])
                break
            out.append(text[i:j])
            out.append(hi(text[j:j + len(needle)]))
            i = j + len(needle)
        return "".join(out)

    hits = 0
    for d in dirs:
        for seg in _load_segments(d):
            if needle_lower in seg.original.lower() or needle_lower in seg.translation.lower():
                hits += 1
                ts = _format_duration(seg.start)
                print(f"{dim(d.name)} {dim('[' + ts + ']')} {seg.speaker}: "
                      f"{highlight(seg.original)}")
                if seg.translation:
                    print(f"  ↳ {highlight(seg.translation)}")
    print(dim(f"\n{hits} match{'es' if hits != 1 else ''}"))
    return 0 if hits else 1


def _export_md(info: SessionInfo, segments: list[Segment]) -> str:
    out: list[str] = []
    out.append(f"# Session {info.session_id}")
    out.append("")
    when = info.started_at.isoformat(sep=" ") if info.started_at else "?"
    out.append(f"- **Started:** {when}")
    out.append(f"- **Duration:** {_format_duration(info.duration_seconds)}")
    out.append(f"- **Segments:** {info.segment_count}")
    out.append(f"- **Speakers:** {', '.join(info.speakers) or '—'}")
    out.append(f"- **Languages:** {', '.join(info.languages) or '?'} → "
               f"{info.target_language or '?'}")
    out.append("")
    out.append("| Time | Speaker | Original | Translation |")
    out.append("|---|---|---|---|")
    for s in segments:
        original = s.original.replace("|", "\\|").replace("\n", " ")
        translation = s.translation.replace("|", "\\|").replace("\n", " ")
        out.append(f"| {_format_duration(s.start)} | {s.speaker} | {original} | {translation} |")
    return "\n".join(out) + "\n"


def _export_txt(info: SessionInfo, segments: list[Segment]) -> str:
    out: list[str] = [f"# {info.session_id} ({_format_duration(info.duration_seconds)})", ""]
    for s in segments:
        out.append(f"[{_format_duration(s.start)}] {s.speaker}: {s.original}")
        if s.translation and s.translation != s.original:
            out.append(f"    -> {s.translation}")
    return "\n".join(out) + "\n"


def _export_srt(_info: SessionInfo, segments: list[Segment]) -> str:
    out: list[str] = []
    for i, s in enumerate(segments, start=1):
        end = max(s.end, s.start + 0.5)  # ensure non-zero duration for players
        text = s.translation or s.original
        if not text.strip():
            continue
        out.append(str(i))
        out.append(f"{_format_srt_timestamp(s.start)} --> {_format_srt_timestamp(end)}")
        out.append(f"{s.speaker}: {text}")
        out.append("")
    return "\n".join(out)


_HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Session {session_id}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
         max-width: 780px; margin: 2rem auto; padding: 0 1rem; color: #222; }}
  header {{ border-bottom: 1px solid #ddd; padding-bottom: .75rem; margin-bottom: 1rem; }}
  header h1 {{ margin: 0 0 .25rem; font-size: 1.4rem; }}
  header .meta {{ color: #666; font-size: .9rem; }}
  .seg {{ margin: .8rem 0; padding-left: .75rem; border-left: 3px solid var(--c, #888); }}
  .seg .head {{ font-size: .8rem; color: #666; }}
  .seg .speaker {{ font-weight: 600; color: var(--c, #333); }}
  .seg .original {{ margin: .15rem 0 0; }}
  .seg .translation {{ margin: .1rem 0 0; color: #555; font-style: italic; }}
</style>
</head>
<body>
<header>
  <h1>Session {session_id}</h1>
  <div class="meta">
    {when} · {duration} · {segments} segments · {speakers} · {langs}
  </div>
</header>
{body}
</body>
</html>
"""


def _export_html(info: SessionInfo, segments: list[Segment]) -> str:
    palette = ["#0a7", "#a40", "#06c", "#a06", "#690", "#c33"]
    speaker_color: dict[str, str] = {}
    for sp in info.speakers:
        speaker_color[sp] = palette[len(speaker_color) % len(palette)]

    body_parts: list[str] = []
    for s in segments:
        color = speaker_color.get(s.speaker, "#444")
        head = (f'<div class="head">[{_format_duration(s.start)}] '
                f'<span class="speaker">{html.escape(s.speaker)}</span> '
                f'· {html.escape(s.source_language or "?")} → '
                f'{html.escape(s.target_language)}</div>')
        original = (f'<p class="original">{html.escape(s.original)}</p>'
                    if s.original else "")
        translation = (f'<p class="translation">↳ {html.escape(s.translation)}</p>'
                       if s.translation and s.translation != s.original else "")
        body_parts.append(
            f'<div class="seg" style="--c:{color}">{head}{original}{translation}</div>'
        )

    when = info.started_at.isoformat(sep=" ") if info.started_at else "?"
    return _HTML_TEMPLATE.format(
        session_id=html.escape(info.session_id),
        when=html.escape(when),
        duration=_format_duration(info.duration_seconds),
        segments=info.segment_count,
        speakers=html.escape(", ".join(info.speakers) or "—"),
        langs=html.escape(f"{', '.join(info.languages) or '?'} → "
                          f"{info.target_language or '?'}"),
        body="\n".join(body_parts),
    )


_EXPORTERS = {
    "md": _export_md,
    "txt": _export_txt,
    "srt": _export_srt,
    "html": _export_html,
}


def cmd_export(args: argparse.Namespace) -> int:
    session_dir = _resolve_session(args.session)
    info = _summarize(session_dir)
    segments = _load_segments(session_dir)
    rendered = _EXPORTERS[args.format](info, segments)

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered, encoding="utf-8")
        print(f"wrote {out_path} ({len(rendered)} bytes)", file=sys.stderr)
    else:
        sys.stdout.write(rendered)
    return 0


def cmd_stats(args: argparse.Namespace) -> int:
    root = _sessions_root()
    dirs = _session_dirs(root)
    if not dirs:
        print(f"no sessions found under {root}/")
        return 0

    total_duration = 0.0
    total_segments = 0
    speakers: dict[str, int] = {}
    sources: dict[str, int] = {}
    targets: dict[str, int] = {}
    word_count = 0

    for d in dirs:
        info = _summarize(d)
        total_duration += info.duration_seconds
        total_segments += info.segment_count
        for seg in _load_segments(d):
            speakers[seg.speaker] = speakers.get(seg.speaker, 0) + 1
            if seg.source_language:
                sources[seg.source_language] = sources.get(seg.source_language, 0) + 1
            targets[seg.target_language] = targets.get(seg.target_language, 0) + 1
            word_count += len(seg.original.split()) + len(seg.translation.split())

    def _top(d: dict[str, int], n: int = 5) -> str:
        items = sorted(d.items(), key=lambda kv: -kv[1])[:n]
        return ", ".join(f"{k} ({v})" for k, v in items) or "—"

    print(f"sessions      : {len(dirs)}")
    print(f"total audio   : {_format_duration(total_duration)}")
    print(f"total segments: {total_segments}")
    print(f"total words   : {word_count}")
    print(f"speakers      : {_top(speakers)}")
    print(f"source langs  : {_top(sources)}")
    print(f"target langs  : {_top(targets)}")
    return 0


# -------- entrypoint --------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="sessions",
        description="Browse, search, and export saved translation sessions.",
    )
    p.add_argument("--no-color", action="store_true", help="disable ANSI colors")
    sub = p.add_subparsers(dest="cmd", required=True)

    s_list = sub.add_parser("list", help="list saved sessions")
    s_list.add_argument("--limit", type=int, default=0,
                        help="show only the most recent N sessions")
    s_list.set_defaults(func=cmd_list)

    s_show = sub.add_parser("show", help="print a session's transcript")
    s_show.add_argument("session", help="session id or unique prefix")
    s_show.set_defaults(func=cmd_show)

    s_search = sub.add_parser("search", help="search across all sessions")
    s_search.add_argument("query", help="case-insensitive substring")
    s_search.set_defaults(func=cmd_search)

    s_export = sub.add_parser("export", help="export a session")
    s_export.add_argument("session", help="session id or unique prefix")
    s_export.add_argument("--format", choices=sorted(_EXPORTERS), default="md")
    s_export.add_argument("--output", "-o", help="write to path instead of stdout")
    s_export.set_defaults(func=cmd_export)

    s_stats = sub.add_parser("stats", help="aggregate stats across all sessions")
    s_stats.set_defaults(func=cmd_stats)

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
