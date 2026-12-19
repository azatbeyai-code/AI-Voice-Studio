from __future__ import annotations

import os
import subprocess
import uuid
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


def process_video(video: Path, reference: Path, output: Path, work: Path):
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
    reference_wav = work / "reference.wav"
    _run(["ffmpeg", "-y", "-i", reference, "-ac", "1", "-ar", "24000", reference_wav])

    rendered = []
    for index, segment in enumerate(segments):
        source_text = segment.text.strip()
        if not source_text:
            continue
        translated = _translate(source_text)
        if not translated:
            continue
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
    graph = ";".join(filters) + ";" + "".join(labels) + f"amix=inputs={len(labels)}:duration=longest:normalize=0[dub]"
    _run([
        "ffmpeg", "-y", *inputs, "-filter_complex", graph,
        "-map", "0:v:0", "-map", "[dub]", "-c:v", "copy",
        "-c:a", "aac", "-b:a", "192k", "-shortest", output,
    ])
    return output
