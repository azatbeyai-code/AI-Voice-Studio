from __future__ import annotations

import json
import os
import shutil
import sqlite3
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, BackgroundTasks
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

BASE = Path(__file__).resolve().parent
DATA = Path(os.getenv("DATA_DIR", BASE / "data"))
VOICE_DIR = DATA / "voices"
VIDEO_DIR = DATA / "videos"
SUBTITLE_DIR = DATA / "subtitles"
DB = DATA / "studio.sqlite3"
for folder in (DATA, VOICE_DIR, VIDEO_DIR, SUBTITLE_DIR):
    folder.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="AI Voice Studio", version="0.1.0")


def db():
    conn = sqlite3.connect(DB)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with db() as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS voices (
            id TEXT PRIMARY KEY, name TEXT NOT NULL, description TEXT DEFAULT '',
            created_at TEXT NOT NULL, consent_confirmed INTEGER NOT NULL DEFAULT 0
        )""")
        conn.execute("""CREATE TABLE IF NOT EXISTS samples (
            id TEXT PRIMARY KEY, voice_id TEXT NOT NULL, filename TEXT NOT NULL,
            transcript TEXT NOT NULL, created_at TEXT NOT NULL,
            FOREIGN KEY(voice_id) REFERENCES voices(id)
        )""")
        conn.execute("""CREATE TABLE IF NOT EXISTS jobs (
            id TEXT PRIMARY KEY, filename TEXT NOT NULL, status TEXT NOT NULL,
            language TEXT NOT NULL, error TEXT DEFAULT '', created_at TEXT NOT NULL
        )""")


init_db()


def now():
    return datetime.now(timezone.utc).isoformat()


def safe_name(name: str) -> str:
    return Path(name or "upload.bin").name.replace("/", "_").replace("\\", "_")


def transcribe_job(job_id: str, video_path: Path, language: str):
    try:
        audio_path = video_path.with_suffix(".wav")
        subprocess.run([
            "ffmpeg", "-y", "-i", str(video_path), "-vn", "-ac", "1",
            "-ar", "16000", str(audio_path)
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        from faster_whisper import WhisperModel
        model_name = os.getenv("WHISPER_MODEL", "small")
        model = WhisperModel(model_name, device=os.getenv("WHISPER_DEVICE", "cpu"),
                             compute_type=os.getenv("WHISPER_COMPUTE_TYPE", "int8"))
        lang = None if language == "auto" else language
        segments, info = model.transcribe(str(audio_path), language=lang, vad_filter=True)
        rows = list(segments)
        srt_path = SUBTITLE_DIR / f"{job_id}.srt"
        with srt_path.open("w", encoding="utf-8") as out:
            for i, seg in enumerate(rows, 1):
                def stamp(value):
                    ms = int(value * 1000)
                    h, ms = divmod(ms, 3600000)
                    m, ms = divmod(ms, 60000)
                    s, ms = divmod(ms, 1000)
                    return f"{h:02}:{m:02}:{s:02},{ms:03}"
                out.write(f"{i}\\n{stamp(seg.start)} --> {stamp(seg.end)}\\n{seg.text.strip()}\\n\\n")
        with db() as conn:
            conn.execute("UPDATE jobs SET status='completed' WHERE id=?", (job_id,))
    except Exception as exc:
        # Full diagnostics stay in server logs; never expose tracebacks to end users.
        print(f"[job:{job_id}] transcription failed: {type(exc).__name__}: {exc}")
        with db() as conn:
            conn.execute("UPDATE jobs SET status='failed', error=? WHERE id=?",
                         ("Transcription failed. Check server logs.", job_id))
    finally:
        try:
            audio_path.unlink(missing_ok=True)
        except UnboundLocalError:
            pass


@app.get("/api/health")
def health():
    return {"ok": True, "service": "AI Voice Studio"}


@app.get("/api/voices")
def list_voices():
    with db() as conn:
        voices = conn.execute("SELECT * FROM voices ORDER BY created_at DESC").fetchall()
        result = []
        for voice in voices:
            samples = conn.execute(
                "SELECT id, transcript, created_at FROM samples WHERE voice_id=? ORDER BY created_at",
                (voice["id"],)
            ).fetchall()
            result.append({**dict(voice), "consent_confirmed": bool(voice["consent_confirmed"]),
                           "samples": [dict(s) for s in samples]})
        return result


@app.post("/api/voices")
def create_voice(name: str = Form(...), description: str = Form(""),
                 consent_confirmed: bool = Form(False)):
    name = name.strip()
    if not name:
        raise HTTPException(400, "Voice name is required")
    if not consent_confirmed:
        raise HTTPException(400, "Confirm that the speaker agreed to voice recording and cloning")
    voice_id = uuid.uuid4().hex
    with db() as conn:
        conn.execute("INSERT INTO voices(id,name,description,created_at,consent_confirmed) VALUES(?,?,?,?,1)",
                     (voice_id, name, description.strip(), now()))
    (VOICE_DIR / voice_id).mkdir(parents=True, exist_ok=True)
    return {"id": voice_id, "name": name, "description": description.strip(), "samples": []}


@app.post("/api/voices/{voice_id}/samples")
async def add_sample(voice_id: str, transcript: str = Form(...), audio: UploadFile = File(...)):
    with db() as conn:
        exists = conn.execute("SELECT id FROM voices WHERE id=?", (voice_id,)).fetchone()
    if not exists:
        raise HTTPException(404, "Voice profile not found")
    if not transcript.strip():
        raise HTTPException(400, "Sample transcript is required")
    ext = Path(safe_name(audio.filename)).suffix.lower()
    if ext not in {".wav", ".mp3", ".m4a", ".ogg", ".flac"}:
        raise HTTPException(400, "Use WAV, MP3, M4A, OGG or FLAC audio")
    sample_id = uuid.uuid4().hex
    target = VOICE_DIR / voice_id / f"{sample_id}{ext}"
    with target.open("wb") as out:
        shutil.copyfileobj(audio.file, out)
    with db() as conn:
        conn.execute("INSERT INTO samples(id,voice_id,filename,transcript,created_at) VALUES(?,?,?,?,?)",
                     (sample_id, voice_id, str(target.relative_to(DATA)), transcript.strip(), now()))
    return {"id": sample_id, "message": "Voice sample saved"}


@app.delete("/api/voices/{voice_id}")
def delete_voice(voice_id: str):
    with db() as conn:
        exists = conn.execute("SELECT id FROM voices WHERE id=?", (voice_id,)).fetchone()
        if not exists:
            raise HTTPException(404, "Voice profile not found")
        conn.execute("DELETE FROM samples WHERE voice_id=?", (voice_id,))
        conn.execute("DELETE FROM voices WHERE id=?", (voice_id,))
    shutil.rmtree(VOICE_DIR / voice_id, ignore_errors=True)
    return {"ok": True}


@app.post("/api/jobs")
async def create_job(background: BackgroundTasks, video: UploadFile = File(...),
                     language: str = Form("auto")):
    ext = Path(safe_name(video.filename)).suffix.lower()
    if ext not in {".mp4", ".mov", ".mkv", ".webm", ".avi"}:
        raise HTTPException(400, "Use MP4, MOV, MKV, WEBM or AVI video")
    job_id = uuid.uuid4().hex
    target = VIDEO_DIR / f"{job_id}{ext}"
    with target.open("wb") as out:
        shutil.copyfileobj(video.file, out)
    with db() as conn:
        conn.execute("INSERT INTO jobs(id,filename,status,language,created_at) VALUES(?,?,?,?,?)",
                     (job_id, safe_name(video.filename), "processing", language, now()))
    background.add_task(transcribe_job, job_id, target, language)
    return {"id": job_id, "status": "processing"}


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str):
    with db() as conn:
        row = conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
    if not row:
        raise HTTPException(404, "Job not found")
    return dict(row)


@app.get("/api/jobs/{job_id}/subtitles")
def download_subtitles(job_id: str):
    path = SUBTITLE_DIR / f"{job_id}.srt"
    if not path.exists():
        raise HTTPException(404, "Subtitles are not ready")
    return FileResponse(path, filename=f"{job_id}.srt", media_type="application/x-subrip")


app.mount("/", StaticFiles(directory=BASE / "static", html=True), name="static")
