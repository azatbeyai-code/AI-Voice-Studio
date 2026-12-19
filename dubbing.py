from __future__ import annotations

import os
import subprocess
import uuid

import librosa
from pathlib import Path

import torch
from faster_whisper import WhisperModel
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

DATA = Path(os.getenv("DATA_DIR", "data"))
TEMP = DATA / "dubbing"
TEMP.mkdir(parents=True, exist_ok=True)

_TRANSLATOR = None


def _run(args):
    subprocess.run([str(x) for x in args], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def _translate(text: str) -> str:
    global _TRANSLATOR
    model_name = os.getenv("TRANSLATION_MODEL", "facebook/nllb-200-distilled-600M")
    if _TRANSLATOR is None:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        _TRANSLATOR = (tokenizer, model)
    tokenizer, model = _TRANSLATOR
    tokenizer.src_lang = "rus_Cyrl"
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
    forced = tokenizer.convert_tokens_to_ids("uzn_Latn")
    with torch.inference_mode():
        output = model.generate(**inputs, forced_bos_token_id=forced, max_new_tokens=256)
    return tokenizer.batch_decode(output, skip_special_tokens=True)[0].strip()


def _voice_gender(source_wav: Path, start: float, end: float, work: Path) -> str:
    clip = work / f"speaker_{uuid.uuid4().hex}.wav"
    duration = max(0.35, end - start)
    _run(["ffmpeg", "-y", "-ss", start, "-i", source_wav, "-t", duration,
          "-ac", "1", "-ar", "16000", clip])
    try:
        samples, sr = librosa.load(str(clip), sr=16000)
        if len(samples) < 4000:
            return "male"
        pitches = librosa.yin(samples, fmin=70, fmax=350, sr=sr)
        valid = pitches[(pitches >= 70) & (pitches <= 350)]
        if len(valid) == 0:
            return "male"
        threshold = float(os.getenv("SPEAKER_PITCH_THRESHOLD_HZ", "165"))
        return "female" if float(valid.mean()) >= threshold else "male"
    finally:
        clip.unlink(missing_ok=True)


def process_video(video: Path, male_reference: Path, female_reference: Path, output: Path, work: Path):
    """Offline pipeline: Russian ASR -> local RU/UZ translation -> Navoiy TTS -> mux."""
    work.mkdir(parents=True, exist_ok=True)
    source_wav = work / "source.wav"
    _run(["ffmpeg", "-y", "-i", video, "-vn", "-ac", "1", "-ar", "16000", source_wav])

    whisper = WhisperModel(
        os.getenv("WHISPER_MODEL", "small"),
        device=os.getenv("WHISPER_DEVICE", "cpu"),
        compute_type=os.getenv("WHISPER_COMPUTE_TYPE", "int8"),
    )
    segments, _ = whisper.transcribe(str(source_wav), language="ru", vad_filter=True)
    segments = list(segments)
    if not segments:
        raise RuntimeError("Videoda ruscha nutq aniqlanmadi.")

    cosyvoice = os.getenv("COSYVOICE_DIR", "CosyVoice")
    base = os.getenv("COSYVOICE_BASE_MODEL", "CosyVoice/pretrained_models/CosyVoice2-0.5B")
    checkpoint = os.getenv("NAVOIY_CHECKPOINT", "navoiy-tts/emotion_600h_joint.pt")
    inference = os.getenv("NAVOIY_INFERENCE", "navoiy-tts/inference.py")
    python = os.getenv("NAVOIY_PYTHON", "python")
    male_wav = work / "male_reference.wav"
    female_wav = work / "female_reference.wav"
    _run(["ffmpeg", "-y", "-i", male_reference, "-ac", "1", "-ar", "24000", male_wav])
    _run(["ffmpeg", "-y", "-i", female_reference, "-ac", "1", "-ar", "24000", female_wav])

    rendered = []
    for index, segment in enumerate(segments):
        source_text = segment.text.strip()
        if not source_text:
            continue
        translated = _translate(source_text)
        if not translated:
            continue
        gender = _voice_gender(source_wav, float(segment.start), float(segment.end), work)
        reference_wav = female_wav if gender == "female" else male_wav
        clip = work / f"line_{index:04d}.wav"
        _run([
            python, inference,
            "--cosyvoice-dir", cosyvoice,
            "--base-model-dir", base,
            "--checkpoint", checkpoint,
            "--reference", reference_wav,
            "--text", translated,
            "--emotion", "calm",
            "--output", clip,
        ])
        rendered.append((float(segment.start), clip))

    if not rendered:
        raise RuntimeError("Tarjima qilingan nutq uchun audio yaratilmadi.")

    # Place each generated line at its original speech start time.
    inputs = ["-i", str(video)]
    filters = []
    labels = []
    for i, (start, clip) in enumerate(rendered):
        inputs += ["-i", str(clip)]
        delay = max(0, round(start * 1000))
        filters.append(f"[{i+1}:a]adelay={delay}|{delay},aresample=48000[a{i}]")
        labels.append(f"[a{i}]")
    duration = float(subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", str(video)
    ], text=True).strip())
    filters.append(f"anullsrc=channel_layout=stereo:sample_rate=48000,atrim=duration={duration}[silence]")
    graph = ";".join(filters) + ";" + "".join(labels) + f"[silence]amix=inputs={len(labels)+1}:duration=longest:normalize=0[dub]"
    _run([
        "ffmpeg", "-y", *inputs, "-filter_complex", graph,
        "-map", "0:v:0", "-map", "[dub]", "-c:v", "copy",
        "-c:a", "aac", "-b:a", "192k", "-t", str(duration), output,
    ])
    return output
