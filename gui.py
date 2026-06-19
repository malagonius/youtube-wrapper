"""
Simple Tkinter GUI for the YouTube Transcriber.

Run with:
    python gui.py

Paste a YouTube URL, pick options, click "Transcribe".
Uses transcriber.py under the hood (captions first, Whisper fallback).
"""

from __future__ import annotations

import os
import queue
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

# When launched via pythonw.exe (no console), sys.stdout/sys.stderr are None.
# Whisper's tqdm progress bar and yt-dlp both write to stderr, which would crash
# with: AttributeError: 'NoneType' object has no attribute 'write'.
# Redirect missing streams to os.devnull so any incidental writes are silently dropped.
for _name in ("stdout", "stderr"):
    if getattr(sys, _name, None) is None:
        setattr(sys, _name, open(os.devnull, "w", encoding="utf-8"))

# Reuse the library functions from transcriber.py (same folder).
sys.path.insert(0, str(Path(__file__).resolve().parent))
from transcriber import (  # noqa: E402
    captions_to_text,
    captions_to_vtt,
    extract_video_id,
    fetch_captions,
    transcribe_with_whisper,
    whisper_to_text,
    whisper_to_vtt,
)


WHISPER_MODELS = ["tiny", "base", "small", "medium", "large", "turbo"]


class TranscriberApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("YouTube Transcriber")
        self.geometry("820x620")
        self.minsize(640, 480)

        # Thread-safe channel from worker -> UI
        self._log_queue: "queue.Queue[tuple[str, str]]" = queue.Queue()
        self._worker: threading.Thread | None = None
        # Stores the last raw result so Export VTT can re-use it
        self._last_segments: list[dict] | None = None   # captions path
        self._last_whisper: dict | None = None          # whisper path
        self._last_video_id: str = ""

        self._build_ui()
        self.after(100, self._drain_log_queue)

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        pad = {"padx": 8, "pady": 4}

        # --- Top: URL + options ---
        top = ttk.Frame(self)
        top.pack(fill="x", **pad)

        ttk.Label(top, text="YouTube URL:").grid(row=0, column=0, sticky="w")
        self.url_var = tk.StringVar()
        url_entry = ttk.Entry(top, textvariable=self.url_var)
        url_entry.grid(row=0, column=1, columnspan=4, sticky="ew", padx=(4, 0))
        top.columnconfigure(1, weight=1)

        ttk.Label(top, text="Language:").grid(row=1, column=0, sticky="w", pady=(6, 0))
        self.lang_var = tk.StringVar(value="it")
        ttk.Entry(top, textvariable=self.lang_var, width=8).grid(
            row=1, column=1, sticky="w", padx=(4, 12), pady=(6, 0)
        )

        self.timestamps_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(top, text="Timestamps", variable=self.timestamps_var).grid(
            row=1, column=2, sticky="w", pady=(6, 0)
        )

        self.force_whisper_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            top,
            text="Force Whisper (ignore captions)",
            variable=self.force_whisper_var,
        ).grid(row=1, column=3, sticky="w", pady=(6, 0))

        ttk.Label(top, text="Whisper model:").grid(row=1, column=4, sticky="e", pady=(6, 0))
        self.model_var = tk.StringVar(value="small")
        ttk.Combobox(
            top,
            textvariable=self.model_var,
            values=WHISPER_MODELS,
            state="readonly",
            width=8,
        ).grid(row=1, column=5, sticky="w", padx=(4, 0), pady=(6, 0))

        # --- Buttons ---
        btns = ttk.Frame(self)
        btns.pack(fill="x", **pad)
        self.transcribe_btn = ttk.Button(btns, text="Transcribe", command=self._on_transcribe)
        self.transcribe_btn.pack(side="left")
        ttk.Button(btns, text="Save .txt...", command=self._on_save).pack(side="left", padx=(8, 0))
        ttk.Button(btns, text="Export .vtt...", command=self._on_export_vtt).pack(side="left", padx=(8, 0))
        ttk.Button(btns, text="Copy to clipboard", command=self._on_copy).pack(side="left", padx=(8, 0))
        ttk.Button(btns, text="Clear", command=self._on_clear).pack(side="left", padx=(8, 0))

        # --- Output area ---
        out_frame = ttk.LabelFrame(self, text="Transcript")
        out_frame.pack(fill="both", expand=True, **pad)
        self.output = tk.Text(out_frame, wrap="word", font=("Consolas", 10))
        yscroll = ttk.Scrollbar(out_frame, orient="vertical", command=self.output.yview)
        self.output.configure(yscrollcommand=yscroll.set)
        self.output.pack(side="left", fill="both", expand=True)
        yscroll.pack(side="right", fill="y")

        # --- Status bar ---
        status = ttk.Frame(self)
        status.pack(fill="x", side="bottom")
        self.progress = ttk.Progressbar(status, mode="indeterminate")
        self.progress.pack(side="right", padx=8, pady=4)
        self.status_var = tk.StringVar(value="Ready.")
        ttk.Label(status, textvariable=self.status_var, anchor="w").pack(
            side="left", fill="x", expand=True, padx=8, pady=4
        )

    # ----------------------------------------------------------- Actions
    def _on_clear(self) -> None:
        self.output.delete("1.0", "end")
        self._set_status("Cleared.")

    def _on_copy(self) -> None:
        text = self.output.get("1.0", "end").strip()
        if not text:
            return
        self.clipboard_clear()
        self.clipboard_append(text)
        self._set_status("Copied to clipboard.")

    def _on_save(self) -> None:
        text = self.output.get("1.0", "end").strip()
        if not text:
            messagebox.showinfo("Nothing to save", "Run a transcription first.")
            return
        path = filedialog.asksaveasfilename(
            title="Save transcript",
            defaultextension=".txt",
            filetypes=[("Text", "*.txt"), ("Markdown", "*.md"), ("All files", "*.*")],
            initialfile="transcript.txt",
        )
        if not path:
            return
        Path(path).write_text(text + "\n", encoding="utf-8")
        self._set_status(f"Saved to {path}")

    def _on_export_vtt(self) -> None:
        if self._last_segments is None and self._last_whisper is None:
            messagebox.showinfo("Nothing to export", "Run a transcription first.")
            return
        vid = self._last_video_id or "captions"
        path = filedialog.asksaveasfilename(
            title="Export WebVTT caption file",
            defaultextension=".vtt",
            filetypes=[("WebVTT", "*.vtt"), ("All files", "*.*")],
            initialfile=f"{vid}.vtt",
        )
        if not path:
            return
        if self._last_segments is not None:
            vtt = captions_to_vtt(self._last_segments)
        else:
            vtt = whisper_to_vtt(self._last_whisper)  # type: ignore[arg-type]
        Path(path).write_text(vtt, encoding="utf-8")
        self._set_status(f"VTT saved to {path}")

    def _on_transcribe(self) -> None:
        if self._worker and self._worker.is_alive():
            messagebox.showinfo("Busy", "A transcription is already running.")
            return

        url = self.url_var.get().strip()
        if not url:
            messagebox.showwarning("Missing URL", "Please paste a YouTube URL.")
            return

        try:
            video_id = extract_video_id(url)
        except ValueError as e:
            messagebox.showerror("Invalid URL", str(e))
            return

        # Snapshot options before launching the thread.
        opts = {
            "video_id": video_id,
            "lang": self.lang_var.get().strip() or None,
            "force_whisper": self.force_whisper_var.get(),
            "model": self.model_var.get(),
            "timestamps": self.timestamps_var.get(),
        }

        self.output.delete("1.0", "end")
        self._set_busy(True)
        self._set_status("Working...")

        self._worker = threading.Thread(
            target=self._run_transcription, args=(opts,), daemon=True
        )
        self._worker.start()

    # ----------------------------------------------------------- Worker
    def _run_transcription(self, opts: dict) -> None:
        try:
            text: str | None = None
            source_note = ""

            if not opts["force_whisper"]:
                self._log("status", "Fetching YouTube captions...")
                result = fetch_captions(opts["video_id"], opts["lang"])
                if result is not None:
                    segments, lang_code, is_generated = result
                    self._last_segments = segments
                    self._last_whisper = None
                    self._last_video_id = opts["video_id"]
                    text = captions_to_text(segments, opts["timestamps"])
                    source_note = (
                        f"# Source: YouTube captions ({lang_code}, "
                        f"{'auto-generated' if is_generated else 'human-made'})"
                    )
                else:
                    self._log("status", "No captions available — falling back to Whisper.")

            if text is None:
                self._log(
                    "status",
                    f"Downloading audio and transcribing with Whisper ({opts['model']})... "
                    "This can take a while.",
                )
                wh_result = transcribe_with_whisper(
                    f"https://www.youtube.com/watch?v={opts['video_id']}",
                    model_name=opts["model"],
                    language=opts["lang"],
                )
                self._last_whisper = wh_result
                self._last_segments = None
                self._last_video_id = opts["video_id"]
                text = whisper_to_text(wh_result, opts["timestamps"])
                source_note = f"# Source: Whisper local transcription (model={opts['model']})"

            output = f"{source_note}\n\n{text}\n"
            self._log("output", output)
            self._log("status", "Done.")
        except Exception as e:  # surface any error to the UI thread
            self._log("error", f"{type(e).__name__}: {e}")
        finally:
            self._log("__done__", "")

    # -------------------------------------------------- UI thread helpers
    def _log(self, kind: str, payload: str) -> None:
        self._log_queue.put((kind, payload))

    def _drain_log_queue(self) -> None:
        try:
            while True:
                kind, payload = self._log_queue.get_nowait()
                if kind == "status":
                    self._set_status(payload)
                elif kind == "output":
                    self.output.insert("end", payload)
                    self.output.see("end")
                elif kind == "error":
                    self._set_status(f"Error: {payload}")
                    messagebox.showerror("Transcription failed", payload)
                elif kind == "__done__":
                    self._set_busy(False)
        except queue.Empty:
            pass
        finally:
            self.after(100, self._drain_log_queue)

    def _set_busy(self, busy: bool) -> None:
        if busy:
            self.transcribe_btn.state(["disabled"])
            self.progress.start(12)
        else:
            self.transcribe_btn.state(["!disabled"])
            self.progress.stop()

    def _set_status(self, msg: str) -> None:
        self.status_var.set(msg)


if __name__ == "__main__":
    TranscriberApp().mainloop()
