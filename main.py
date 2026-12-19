from __future__ import annotations

import os
import shutil
import sqlite3
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path

import requests
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, BackgroundTasks
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

BASE = Path(__file__).resolve().parent
DATA = Path(os.getenv("DATA_DIR", BASE / "data"))
VOICE_DIR, VIDEO_DIR, SUBTITLE_DIR, OUTPUT_DIR = (DATA / n for n in ("voices", "videos", "subtitles", "speech"))
DB = DATA / "studio.sqlite3"
for folder in (DATA, VOICE_DIR, VIDEO_DIR, SUBTITLE_DIR, OUTPUT_DIR):
    folder.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="AI Voice Studio", version="0.2.0")
ALLOWED_AUDIO = {".wav", ".mp3", ".m4a", ".ogg", ".flac"}
ALLOWED_VIDEO = {".mp4", ".mov", ".mkv", ".webm", ".avi"}


def db():
    conn = sqlite3.connect(DB)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with db() as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS voices (
            id TEXT PRIMARY KEY, name TEXT NOT NULL, description TEXT DEFAULT '',
            created_at TEXT NOT NULL, consent_confirmed INTEGER NOT NULL DEFAULT 0,
            provider_voice_id TEXT DEFAULT ''
        )""")
        # Upgrade databases created by the first version.
        columns = {r["name"] for r in conn.execute("PRAGMA table_info(voices)")}
        if "provider_voice_id" not in columns:
            conn.execute("ALTER TABLE voices ADD COLUMN provider_voice_id TEXT DEFAULT ''")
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


def elevenlabs_key():
    key = os.getenv("ELEVENLABS_API_KEY", "").strip()
    if not key:
        raise HTTPException(503, "Ovoz yaratish xizmati ulanmagan. ELEVENLABS_API_KEY sozlang.")
    return key


def transcribe_job(job_id: str, video_path: Path, language: str):
    audio_path = video_path.with_suffix(".wav")
    try:
        subprocess.run(["ffmpeg", "-y", "-i", str(video_path), "-vn", "-ac", "1",
                        "-ar", "16000", str(audio_path)], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        from faster_whisper import WhisperModel
        model = WhisperModel(os.getenv("WHISPER_MODEL", "small"),
                             device=os.getenv("WHISPER_DEVICE", "cpu"),
                             compute_type=os.getenv("WHISPER_COMPUTE_TYPE", "int8"))
        lang = None if language == "auto" else language
        segments, _ = model.transcribe(str(audio_path), language=lang, vad_filter=True)
        srt_path = SUBTITLE_DIR / f"{job_id}.srt"
        with srt_path.open("w", encoding="utf-8") as out:
            for i, seg in enumerate(segments, 1):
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
        print(f"[job:{job_id}] transcription failed: {type(exc).__name__}: {exc}")
        with db() as conn:
            conn.execute("UPDATE jobs SET status='failed', error=? WHERE id=?",
                         ("Tahlil bajarilmadi. Server jurnalini tekshiring.", job_id))
    finally:
        audio_path.unlink(missing_ok=True)


@app.get("/api/health")
def health():
    return {"ok": True, "service": "AI Voice Studio", "version": "0.2.0",
            "speech_provider_ready": bool(os.getenv("ELEVENLABS_API_KEY"))}


@app.get("/api/voices")
def list_voices():
    with db() as conn:
        voices = conn.execute("SELECT * FROM voices ORDER BY created_at DESC").fetchall()
        result = []
        for voice in voices:
            samples = conn.execute("SELECT id, transcript, created_at FROM samples WHERE voice_id=? ORDER BY created_at",
                                   (voice["id"],)).fetchall()
            result.append({"id": voice["id"], "name": voice["name"],
                           "description": voice["description"],
                           "consent_confirmed": bool(voice["consent_confirmed"]),
                           "is_cloned": bool(voice["provider_voice_id"]),
                           "samples": [dict(s) for s in samples]})
        return result


@app.post("/api/voices")
def create_voice(name: str = Form(...), description: str = Form(""),
                 consent_confirmed: bool = Form(False)):
    name = name.strip()
    if not name:
        raise HTTPException(400, "Ovoz nomini kiriting")
    if not consent_confirmed:
        raise HTTPException(400, "Ovoz egasining roziligini tasdiqlang")
    voice_id = uuid.uuid4().hex
    with db() as conn:
        conn.execute("INSERT INTO voices(id,name,description,created_at,consent_confirmed) VALUES(?,?,?,?,1)",
                     (voice_id, name, description.strip(), now()))
    (VOICE_DIR / voice_id).mkdir(parents=True, exist_ok=True)
    return {"id": voice_id, "name": name}


@app.post("/api/voices/{voice_id}/samples")
async def add_sample(voice_id: str, transcript: str = Form(...), audio: UploadFile = File(...)):
    with db() as conn:
        exists = conn.execute("SELECT id FROM voices WHERE id=?", (voice_id,)).fetchone()
    if not exists:
        raise HTTPException(404, "Ovoz profili topilmadi")
    if not transcript.strip():
        raise HTTPException(400, "Audio matnini kiriting")
    ext = Path(safe_name(audio.filename)).suffix.lower()
    if ext not in ALLOWED_AUDIO:
        raise HTTPException(400, "WAV, MP3, M4A, OGG yoki FLAC yuklang")
    sample_id = uuid.uuid4().hex
    target = VOICE_DIR / voice_id / f"{sample_id}{ext}"
    with target.open("wb") as out:
        shutil.copyfileobj(audio.file, out)
    with db() as conn:
        conn.execute("INSERT INTO samples(id,voice_id,filename,transcript,created_at) VALUES(?,?,?,?,?)",
                     (sample_id, voice_id, str(target.relative_to(DATA)), transcript.strip(), now()))
    return {"id": sample_id, "message": "Audio namuna saqlandi"}


@app.post("/api/voices/{voice_id}/clone")
def clone_voice(voice_id: str):
    key = elevenlabs_key()
    with db() as conn:
        voice = conn.execute("SELECT * FROM voices WHERE id=?", (voice_id,)).fetchone()
        samples = conn.execute("SELECT filename FROM samples WHERE voice_id=?", (voice_id,)).fetchall()
    if not voice:
        raise HTTPException(404, "Ovoz profili topilmadi")
    if not voice["consent_confirmed"]:
        raise HTTPException(403, "Ovoz egasining roziligi tasdiqlanmagan")
    if not samples:
        raise HTTPException(400, "Avval ushbu profilga audio namuna yuklang")
    if voice["provider_voice_id"]:
        return {"ok": True, "message": "Bu ovoz avval yaratilgan", "is_cloned": True}
    handles = []
    try:
        files = []
        for row in samples:
            path = DATA / row["filename"]
            if not path.is_file():
                raise HTTPException(500, "Saqlangan audio fayl topilmadi")
            handle = path.open("rb")
            handles.append(handle)
            files.append(("files", (path.name, handle, "application/octet-stream")))
        response = requests.post(
            "https://api.elevenlabs.io/v1/voices/add",
            headers={"xi-api-key": key},
            data={"name": voice["name"], "description": voice["description"] or "AI Voice Studio voice profile"},
            files=files, timeout=180)
        if not response.ok:
            print("ElevenLabs clone error:", response.status_code, response.text[:1000])
            raise HTTPException(502, "Ovoz modeli yaratilmadi. API kaliti, tarif va audio namunalarni tekshiring.")
        provider_id = response.json().get("voice_id")
        if not provider_id:
            raise HTTPException(502, "Ovoz xizmati voice_id qaytarmadi")
        with db() as conn:
            conn.execute("UPDATE voices SET provider_voice_id=? WHERE id=?", (provider_id, voice_id))
        return {"ok": True, "is_cloned": True, "message": "Ovoz modeli yaratildi"}
    except requests.RequestException as exc:
        print("ElevenLabs request failed:", repr(exc))
        raise HTTPException(502, "Ovoz xizmati bilan bog‘lanib bo‘lmadi")
    finally:
        for handle in handles:
            handle.close()


@app.post("/api/voices/{voice_id}/speak")
def speak(voice_id: str, text: str = Form(...)):
    key = elevenlabs_key()
    if not text.strip():
        raise HTTPException(400, "Gapirtirish uchun matn kiriting")
    if len(text) > 5000:
        raise HTTPException(400, "Matn 5000 belgidan oshmasin")
    with db() as conn:
        voice = conn.execute("SELECT provider_voice_id FROM voices WHERE id=?", (voice_id,)).fetchone()
    if not voice:
        raise HTTPException(404, "Ovoz profili topilmadi")
    if not voice["provider_voice_id"]:
        raise HTTPException(409, "Avval audio namunani yuklab, ovoz modelini yarating")
    try:
        response = requests.post(
            f"https://api.elevenlabs.io/v1/text-to-speech/{voice['provider_voice_id']}",
            headers={"xi-api-key": key, "Accept": "audio/mpeg", "Content-Type": "application/json"},
            json={"text": text.strip(), "model_id": "eleven_multilingual_v2",
                  "voice_settings": {"stability": 0.5, "similarity_boost": 0.75}},
            timeout=180)
        if not response.ok:
            print("ElevenLabs TTS error:", response.status_code, response.text[:1000])
            raise HTTPException(502, "Ovoz yaratilmadi. Matn, API limiti yoki ovoz modelini tekshiring.")
        output = OUTPUT_DIR / f"{uuid.uuid4().hex}.mp3"
        output.write_bytes(response.content)
        return FileResponse(output, filename="AI-Voice-Studio.mp3", media_type="audio/mpeg")
    except requests.RequestException as exc:
        print("ElevenLabs TTS request failed:", repr(exc))
        raise HTTPException(502, "Ovoz xizmati bilan bog‘lanib bo‘lmadi")


@app.delete("/api/voices/{voice_id}")
def delete_voice(voice_id: str):
    with db() as conn:
        voice = conn.execute("SELECT id,provider_voice_id FROM voices WHERE id=?", (voice_id,)).fetchone()
        if not voice:
            raise HTTPException(404, "Ovoz profili topilmadi")
        conn.execute("DELETE FROM samples WHERE voice_id=?", (voice_id,))
        conn.execute("DELETE FROM voices WHERE id=?", (voice_id,))
    shutil.rmtree(VOICE_DIR / voice_id, ignore_errors=True)
    # The remote voice is intentionally not deleted automatically.
    return {"ok": True}


@app.post("/api/jobs")
async def create_job(background: BackgroundTasks, video: UploadFile = File(...),
                     language: str = Form("auto")):
    ext = Path(safe_name(video.filename)).suffix.lower()
    if ext not in ALLOWED_VIDEO:
        raise HTTPException(400, "MP4, MOV, MKV, WEBM yoki AVI video yuklang")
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
        raise HTTPException(404, "Vazifa topilmadi")
    return dict(row)


@app.get("/api/jobs/{job_id}/subtitles")
def download_subtitles(job_id: str):
    path = SUBTITLE_DIR / f"{job_id}.srt"
    if not path.exists():
        raise HTTPException(404, "Subtitr hali tayyor emas")
    return FileResponse(path, filename=f"{job_id}.srt", media_type="application/x-subrip")


app.mount("/", StaticFiles(directory=BASE / "static", html=True), name="static")
