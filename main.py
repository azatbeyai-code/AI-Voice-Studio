from __future__ import annotations

import os
import shutil
import sqlite3
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, BackgroundTasks
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from dubbing import process_video

BASE = Path(__file__).resolve().parent
DATA = Path(os.getenv("DATA_DIR", BASE / "data"))
VOICE_DIR, VIDEO_DIR, SUBTITLE_DIR, OUTPUT_DIR = (DATA / n for n in ("voices", "videos", "subtitles", "speech"))
DB = DATA / "studio.sqlite3"
for folder in (DATA, VOICE_DIR, VIDEO_DIR, SUBTITLE_DIR, OUTPUT_DIR):
    folder.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="AI Voice Studio", version="0.3.0")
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
        conn.execute("""CREATE TABLE IF NOT EXISTS dubbing_jobs (
            id TEXT PRIMARY KEY, filename TEXT NOT NULL, status TEXT NOT NULL,
            output_file TEXT DEFAULT '', error TEXT DEFAULT '', created_at TEXT NOT NULL
        )""")


init_db()


def now():
    return datetime.now(timezone.utc).isoformat()


def safe_name(name: str) -> str:
    return Path(name or "upload.bin").name.replace("/", "_").replace("\\", "_")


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
                out.write(f"{i}\n{stamp(seg.start)} --> {stamp(seg.end)}\n{seg.text.strip()}\n\n")
        with db() as conn:
            conn.execute("UPDATE jobs SET status='completed' WHERE id=?", (job_id,))
    except Exception as exc:
        print(f"[job:{job_id}] transcription failed: {type(exc).__name__}: {exc}")
        with db() as conn:
            conn.execute("UPDATE jobs SET status='failed', error=? WHERE id=?",
                         ("Tahlil bajarilmadi. Server jurnalini tekshiring.", job_id))
    finally:
        audio_path.unlink(missing_ok=True)


def _configured_path(env_name: str, default: str) -> Path:
    value = Path(os.getenv(env_name, default))
    return value if value.is_absolute() else BASE / value


def dubbing_runtime_status():
    try:
        import torch
        cuda_available = bool(torch.cuda.is_available())
    except Exception:
        cuda_available = False

    inference = _configured_path("NAVOIY_INFERENCE", "navoiy-tts/inference.py")
    checkpoint = _configured_path("NAVOIY_CHECKPOINT", "navoiy-tts/emotion_600h_joint.pt")
    base_model = _configured_path(
        "COSYVOICE_BASE_MODEL", "CosyVoice/pretrained_models/CosyVoice2-0.5B"
    )
    missing = []
    if not inference.is_file():
        missing.append("Navoiy inference.py")
    if not checkpoint.is_file():
        missing.append("Navoiy checkpoint")
    if not base_model.is_dir():
        missing.append("CosyVoice2 base model")

    ready = cuda_available and not missing
    if not cuda_available:
        message = "Dublyaj serverida CUDA GPU aniqlanmadi."
    elif missing:
        message = "Model fayllari yetishmaydi: " + ", ".join(missing)
    else:
        message = "Dublyaj muhiti tayyor."
    return {
        "ready": ready,
        "cuda_available": cuda_available,
        "missing_models": missing,
        "message": message,
    }


@app.get("/api/health")
def health():
    runtime = dubbing_runtime_status()
    return {
        "ok": True,
        "service": "AI Voice Studio",
        "version": "0.3.0",
        "local_dubbing": True,
        "dubbing_ready": runtime["ready"],
        "dubbing_runtime": runtime,
    }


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


@app.delete("/api/voices/{voice_id}")
def delete_voice(voice_id: str):
    with db() as conn:
        voice = conn.execute("SELECT id,provider_voice_id FROM voices WHERE id=?", (voice_id,)).fetchone()
        if not voice:
            raise HTTPException(404, "Ovoz profili topilmadi")
        conn.execute("DELETE FROM samples WHERE voice_id=?", (voice_id,))
        conn.execute("DELETE FROM voices WHERE id=?", (voice_id,))
    shutil.rmtree(VOICE_DIR / voice_id, ignore_errors=True)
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



def run_dubbing_job(job_id: str, video_path: Path, male_reference: Path, female_reference: Path):
    work = DATA / "dubbing" / job_id
    output = OUTPUT_DIR / f"{job_id}_uz.mp4"
    try:
        process_video(video_path, male_reference, female_reference, output, work)
        with db() as conn:
            conn.execute("UPDATE dubbing_jobs SET status='completed', output_file=? WHERE id=?",
                         (str(output.relative_to(DATA)), job_id))
    except Exception as exc:
        print(f"[dubbing:{job_id}] {type(exc).__name__}: {exc}")
        with db() as conn:
            conn.execute("UPDATE dubbing_jobs SET status='failed', error=? WHERE id=?",
                         ("Dublyaj bajarilmadi. Server sozlamalari va GPU modelini tekshiring.", job_id))


@app.post("/api/dubbing")
async def create_dubbing(background: BackgroundTasks, video: UploadFile = File(...),
                         male_voice_id: str = Form(...), female_voice_id: str = Form(...)):
    runtime = dubbing_runtime_status()
    if not runtime["ready"]:
        raise HTTPException(
            status_code=503,
            detail=runtime["message"] + " Sayt serveri ishlashi mumkin, lekin dublyaj uchun GPU va model fayllari kerak.",
        )
    ext = Path(safe_name(video.filename)).suffix.lower()
    if ext not in ALLOWED_VIDEO:
        raise HTTPException(400, "MP4, MOV, MKV, WEBM yoki AVI video yuklang")
    with db() as conn:
        male_voice = conn.execute("SELECT id FROM voices WHERE id=?", (male_voice_id,)).fetchone()
        female_voice = conn.execute("SELECT id FROM voices WHERE id=?", (female_voice_id,)).fetchone()
        male_sample = conn.execute("SELECT filename FROM samples WHERE voice_id=? ORDER BY created_at LIMIT 1",
                                   (male_voice_id,)).fetchone()
        female_sample = conn.execute("SELECT filename FROM samples WHERE voice_id=? ORDER BY created_at LIMIT 1",
                                     (female_voice_id,)).fetchone()
    if not male_voice or not female_voice:
        raise HTTPException(404, "Yigit yoki qiz ovoz profili topilmadi")
    if not male_sample or not female_sample:
        raise HTTPException(400, "Yigit va qiz profillarining ikkalasiga ham audio namuna yuklang")
    male_reference = DATA / male_sample["filename"]
    female_reference = DATA / female_sample["filename"]
    if not male_reference.is_file() or not female_reference.is_file():
        raise HTTPException(500, "Ovoz namunalaridan biri serverda topilmadi")
    job_id = uuid.uuid4().hex
    video_path = VIDEO_DIR / f"dub_{job_id}{ext}"
    with video_path.open("wb") as out:
        shutil.copyfileobj(video.file, out)
    with db() as conn:
        conn.execute("INSERT INTO dubbing_jobs(id,filename,status,created_at) VALUES(?,?,?,?)",
                     (job_id, safe_name(video.filename), "processing", now()))
    background.add_task(run_dubbing_job, job_id, video_path, male_reference, female_reference)
    return {"id": job_id, "status": "processing"}


@app.get("/api/dubbing/{job_id}")
def dubbing_status(job_id: str):
    with db() as conn:
        row = conn.execute("SELECT id,filename,status,error,created_at FROM dubbing_jobs WHERE id=?",
                           (job_id,)).fetchone()
    if not row:
        raise HTTPException(404, "Dublyaj vazifasi topilmadi")
    return dict(row)


@app.get("/api/dubbing/{job_id}/download")
def download_dubbed_video(job_id: str):
    with db() as conn:
        row = conn.execute("SELECT output_file,status FROM dubbing_jobs WHERE id=?", (job_id,)).fetchone()
    if not row or row["status"] != "completed" or not row["output_file"]:
        raise HTTPException(404, "Tayyor video hali mavjud emas")
    path = DATA / row["output_file"]
    if not path.is_file():
        raise HTTPException(404, "Tayyor video fayli topilmadi")
    return FileResponse(path, filename="AI-Voice-Studio-UZ.mp4", media_type="video/mp4")


app.mount("/", StaticFiles(directory=BASE / "static", html=True), name="static")
