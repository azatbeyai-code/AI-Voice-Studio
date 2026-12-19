# AI Voice Studio

A modular voice library and video transcription starter.

## Current modules
- Create named voice profiles (requires confirmation that the speaker consented).
- Store multiple reference audio samples with their exact transcripts.
- Keep voice files and SQLite data under `DATA_DIR` (default: `./data`).
- Upload a video, extract its audio with FFmpeg, transcribe it with faster-whisper, and download an SRT subtitle file.
- User-facing errors are short; detailed processing errors are written to server logs.

## Run
Python 3.11+ and FFmpeg are required.

```bash
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000`.

## Environment
- `DATA_DIR`: persistent storage directory.
- `WHISPER_MODEL`: faster-whisper model (default `small`; first run downloads it).
- `WHISPER_DEVICE`: `cpu` by default; use `cuda` on a compatible GPU host.
- `WHISPER_COMPUTE_TYPE`: default `int8`.

## Important next stage
This starter does **not yet generate cloned speech or mux dubbed audio into the video**. The saved reference clips and transcripts are the voice-library foundation. The next module must add a compatible Uzbek voice-cloning inference backend, speaker diarization/voice assignment, segment-level TTS, timing alignment, and final FFmpeg muxing. A GPU host is recommended for practical speed and quality. Keep the data directory on persistent storage; do not store private voice samples in Git.
