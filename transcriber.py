"""
YouTube Transcriber
-------------------
Get the full transcript of a YouTube video.

Strategy:
  1. Try to fetch the existing captions (human-made preferred, then auto).
     -> Fast, free, no AI, no audio download.
  2. If no captions are available (or --force-whisper is passed),
     download the audio with yt-dlp and transcribe it with Whisper locally.

Usage:
    python transcriber.py <youtube_url> [--lang it] [--out transcript.txt]
                                        [--force-whisper] [--model small]
                                        [--timestamps]
"""

from __future__ import annotations

import argparse
import re
import sys
import tempfile
from pathlib import Path
from urllib.parse import parse_qs, urlparse


# ---------------------------------------------------------------------------
# URL parsing
# ---------------------------------------------------------------------------
def extract_video_id(url: str) -> str:
    """Accepts youtu.be/<id>, youtube.com/watch?v=<id>, /shorts/<id>, /embed/<id>."""
    parsed = urlparse(url.strip())
    host = (parsed.hostname or "").lower()

    if host in {"youtu.be"}:
        return parsed.path.lstrip("/").split("/")[0]

    if "youtube.com" in host or "youtube-nocookie.com" in host:
        if parsed.path == "/watch":
            vid = parse_qs(parsed.query).get("v", [None])[0]
            if vid:
                return vid
        m = re.match(r"^/(shorts|embed|v|live)/([^/?#]+)", parsed.path)
        if m:
            return m.group(2)

    # Last resort: treat the input itself as an ID if it looks like one.
    if re.fullmatch(r"[A-Za-z0-9_-]{11}", url.strip()):
        return url.strip()

    raise ValueError(f"Could not extract a YouTube video ID from: {url!r}")


# ---------------------------------------------------------------------------
# Strategy 1: existing captions (no AI needed)
# ---------------------------------------------------------------------------
def fetch_captions(video_id: str, preferred_lang: str | None) -> tuple[list[dict], str, bool] | None:
    """
    Returns (segments, language_code, is_generated) or None if unavailable.
    Each segment is a dict with keys: text, start, duration.

    Compatible with youtube-transcript-api v1.x (instance API).
    """
    try:
        from youtube_transcript_api import YouTubeTranscriptApi
        from youtube_transcript_api._errors import (
            TranscriptsDisabled,
            NoTranscriptFound,
            VideoUnavailable,
        )
    except ImportError:
        print("[!] youtube-transcript-api not installed. Run: pip install -r requirements.txt",
              file=sys.stderr)
        return None

    api = YouTubeTranscriptApi()
    try:
        listing = api.list(video_id)
    except (TranscriptsDisabled, VideoUnavailable, NoTranscriptFound):
        return None
    except Exception as e:  # network / parsing issue
        print(f"[!] Caption listing failed: {e}", file=sys.stderr)
        return None

    # Build the candidate language list: user-requested first, then a few defaults.
    candidates: list[str] = []
    if preferred_lang:
        candidates.append(preferred_lang)
    candidates += ["it", "en", "en-US", "en-GB"]
    seen: set[str] = set()
    candidates = [c for c in candidates if not (c in seen or seen.add(c))]

    transcript = None
    generated = None
    # Prefer human-made over auto-generated.
    for finder, is_gen in (
        (listing.find_manually_created_transcript, False),
        (listing.find_generated_transcript, True),
    ):
        try:
            transcript = finder(candidates)
            generated = is_gen
            break
        except Exception:
            continue

    # Last resort: any transcript, translated if requested and possible.
    if transcript is None:
        try:
            transcript = next(iter(listing))
            generated = getattr(transcript, "is_generated", True)
        except StopIteration:
            return None
        if preferred_lang and transcript.language_code != preferred_lang and transcript.is_translatable:
            try:
                transcript = transcript.translate(preferred_lang)
            except Exception:
                pass

    try:
        fetched = transcript.fetch()
    except Exception as e:
        print(f"[!] Caption fetch failed: {e}", file=sys.stderr)
        return None

    # v1.x returns a FetchedTranscript; .to_raw_data() gives list[dict].
    if hasattr(fetched, "to_raw_data"):
        segments = fetched.to_raw_data()
        lang_code = fetched.language_code
        generated = fetched.is_generated
    else:
        # v0.x fallback: already list[dict]
        segments = fetched
        lang_code = transcript.language_code

    return segments, lang_code, bool(generated)


# ---------------------------------------------------------------------------
# Strategy 2: Whisper fallback (download audio + transcribe locally)
# ---------------------------------------------------------------------------
def transcribe_with_whisper(url: str, model_name: str, language: str | None) -> dict:
    try:
        import yt_dlp
    except ImportError:
        raise RuntimeError("yt-dlp not installed. Run: pip install -r requirements.txt")
    try:
        import whisper
    except ImportError:
        raise RuntimeError("openai-whisper not installed. Run: pip install -r requirements.txt")

    with tempfile.TemporaryDirectory() as tmp:
        out_template = str(Path(tmp) / "audio.%(ext)s")
        ydl_opts = {
            "format": "bestaudio/best",
            "outtmpl": out_template,
            "noplaylist": True,
            "quiet": True,
            "no_warnings": True,
            # We let Whisper handle decoding via ffmpeg; no need to re-encode.
        }
        print(f"[whisper] Downloading audio from {url} ...", file=sys.stderr)
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
            audio_path = Path(ydl.prepare_filename(info))

        print(f"[whisper] Loading model '{model_name}' (first run downloads weights) ...",
              file=sys.stderr)
        model = whisper.load_model(model_name)

        print("[whisper] Transcribing ...", file=sys.stderr)
        return model.transcribe(
            str(audio_path),
            language=language,
            verbose=False,
            # --- Anti-hallucination options ---
            # Don't use the previous segment's text to condition the next one;
            # this is the main cause of the model "looping" or inventing text
            # on short clips or noisy/music-heavy audio.
            condition_on_previous_text=False,
            # Probability threshold below which a segment is treated as silence.
            # Raising it slightly filters out segments where Whisper is uncertain.
            no_speech_threshold=0.6,
            # Deterministic decoding (temperature=0). If the model detects
            # compression artifacts it will automatically fall back to higher
            # temperatures internally, so this is safe to keep at 0.
            temperature=0.0,
        )


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------
def _fmt_ts(seconds: float) -> str:
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def captions_to_text(segments: list[dict], with_timestamps: bool) -> str:
    if with_timestamps:
        return "\n".join(f"[{_fmt_ts(seg['start'])}] {seg['text'].strip()}"
                         for seg in segments if seg.get("text"))
    return " ".join(seg["text"].strip() for seg in segments if seg.get("text"))


def whisper_to_text(result: dict, with_timestamps: bool) -> str:
    if with_timestamps:
        return "\n".join(f"[{_fmt_ts(seg['start'])}] {seg['text'].strip()}"
                         for seg in result.get("segments", []))
    return result.get("text", "").strip()


def _fmt_vtt_ts(seconds: float) -> str:
    """Format seconds as WebVTT timestamp: HH:MM:SS.mmm"""
    seconds = max(0.0, seconds)
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds % 60
    return f"{h:02d}:{m:02d}:{s:06.3f}"


def captions_to_vtt(segments: list[dict]) -> str:
    """Convert youtube-transcript-api segments to WebVTT string."""
    lines = ["WEBVTT", ""]
    for i, seg in enumerate(segments, 1):
        start = seg.get("start", 0)
        duration = seg.get("duration", 2)
        end = start + duration
        text = seg.get("text", "").strip()
        if not text:
            continue
        lines.append(str(i))
        lines.append(f"{_fmt_vtt_ts(start)} --> {_fmt_vtt_ts(end)}")
        lines.append(text)
        lines.append("")
    return "\n".join(lines)


def whisper_to_vtt(result: dict) -> str:
    """Convert Whisper transcription result to WebVTT string."""
    lines = ["WEBVTT", ""]
    for i, seg in enumerate(result.get("segments", []), 1):
        start = seg.get("start", 0)
        end = seg.get("end", start + 2)
        text = seg.get("text", "").strip()
        if not text:
            continue
        lines.append(str(i))
        lines.append(f"{_fmt_vtt_ts(start)} --> {_fmt_vtt_ts(end)}")
        lines.append(text)
        lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(description="Get the transcript of a YouTube video.")
    parser.add_argument("url", help="YouTube video URL or 11-char video ID")
    parser.add_argument("--lang", default=None,
                        help="Preferred caption language (e.g. 'it', 'en'). Default: auto.")
    parser.add_argument("--out", default=None,
                        help="Write transcript to this file (otherwise stdout).")
    parser.add_argument("--force-whisper", action="store_true",
                        help="Skip the captions API and transcribe with Whisper directly.")
    parser.add_argument("--model", default="small",
                        choices=["tiny", "base", "small", "medium", "large", "turbo"],
                        help="Whisper model size (used only if Whisper runs). Default: small.")
    parser.add_argument("--timestamps", action="store_true",
                        help="Prepend [HH:MM:SS] to each line.")
    args = parser.parse_args()

    try:
        video_id = extract_video_id(args.url)
    except ValueError as e:
        print(f"[error] {e}", file=sys.stderr)
        return 2

    text = None
    source_note = ""

    if not args.force_whisper:
        result = fetch_captions(video_id, args.lang)
        if result is not None:
            segments, lang_code, is_generated = result
            text = captions_to_text(segments, args.timestamps)
            source_note = (f"# Source: YouTube captions ({lang_code}, "
                           f"{'auto-generated' if is_generated else 'human-made'})")
        else:
            print("[i] No captions available — falling back to Whisper.", file=sys.stderr)

    if text is None:
        try:
            result = transcribe_with_whisper(
                f"https://www.youtube.com/watch?v={video_id}",
                model_name=args.model,
                language=args.lang,
            )
        except RuntimeError as e:
            print(f"[error] {e}", file=sys.stderr)
            return 3
        text = whisper_to_text(result, args.timestamps)
        source_note = f"# Source: Whisper local transcription (model={args.model})"

    output = f"{source_note}\n\n{text}\n"

    if args.out:
        Path(args.out).write_text(output, encoding="utf-8")
        print(f"[ok] Wrote {len(text)} chars to {args.out}", file=sys.stderr)
    else:
        sys.stdout.write(output)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
