# YouTube Transcriber

Get the full transcript of any YouTube video from the command line.

It tries two strategies, in order:

1. **YouTube captions** (via [`youtube-transcript-api`](https://pypi.org/project/youtube-transcript-api/)) — fast, free, no AI.
   Prefers human-made subtitles, falls back to YouTube's auto-generated ones.
2. **Whisper** (via [`yt-dlp`](https://github.com/yt-dlp/yt-dlp) + [`openai-whisper`](https://github.com/openai/whisper)) — downloads the audio and transcribes it locally. Used only when captions are missing or `--force-whisper` is passed.

## Install

From this folder, with your venv active:

```powershell
pip install -r requirements.txt
```

The Whisper fallback also needs **ffmpeg** on `PATH`. On Windows:

```powershell
winget install Gyan.FFmpeg
# or:  choco install ffmpeg
# or:  scoop install ffmpeg
```

(If you only want the captions path, you can comment out `yt-dlp` and `openai-whisper` in `requirements.txt` and skip ffmpeg.)

## Use

### GUI (easiest)

Double-click `Avvia_GUI.bat`, or run:

```powershell
python gui.py
```

Paste the URL, pick options, click **Transcribe**. Use **Save to file...** or **Copy to clipboard** when done.

### Command line

```powershell
# Simplest case — print captions to stdout
python transcriber.py "https://www.youtube.com/watch?v=dQw4w9WgXcQ"

# Italian video, save to a file, with timestamps
python transcriber.py "https://youtu.be/XXXXXXXXXXX" --lang it --timestamps --out transcript.txt

# Force Whisper (ignore YouTube captions) with the 'small' model
python transcriber.py "https://youtu.be/XXXXXXXXXXX" --force-whisper --model small
```

### Options

| Flag | Description |
| --- | --- |
| `--lang it` | Preferred caption language. Default: try `it`, then `en`. |
| `--out file.txt` | Write transcript to file instead of stdout. |
| `--timestamps` | Prepend `[HH:MM:SS]` to each line. |
| `--force-whisper` | Skip the captions API; transcribe audio with Whisper. |
| `--model {tiny,base,small,medium,large,turbo}` | Whisper model size. `small` is a good balance; `medium` is better for Italian; `large`/`turbo` are slowest/most accurate. Default: `small`. |

## Notes

- The captions path returns the exact text the channel (or YouTube) published — no hallucinations.
- The Whisper path is AI-generated. It works on **any** video (even those with captions disabled), but accuracy and speed depend on the model size and whether you have a GPU. First run downloads the model weights (~150MB for `small`, ~1.5GB for `large`).
- Use only on videos you have the right to transcribe.
