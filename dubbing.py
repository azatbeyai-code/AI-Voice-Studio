from __future__ import annotations

import os
import subprocess
import uuid

import librosa
import numpy as np
from pathlib import Path
from resemblyzer import VoiceEncoder, preprocess_wav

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


def _median_pitch(utterance):
    if len(utterance) < 4000:
        return None
    pitches = librosa.yin(utterance, fmin=70, fmax=350, sr=16000)
    valid = pitches[(pitches >= 70) & (pitches <= 350)]
    return float(np.median(valid)) if len(valid) else None

def _speaker_assignments(source_wav: Path, segments, work: Path):
    """Cluster utterance embeddings locally and infer one gender per cluster."""
    audio = preprocess_wav(str(source_wav))
    encoder = VoiceEncoder()
    clusters = []
    assignments = []
    threshold = float(os.getenv("SPEAKER_SIMILARITY_THRESHOLD", "0.72"))
    for segment in segments:
        start = max(0, int(float(segment.start) * 16000))
        end = min(len(audio), int(float(segment.end) * 16000))
        utterance = audio[start:end]
        if len(utterance) < 9600:
            assignments.append(None)
            continue
        embedding = encoder.embed_utterance(utterance)
        embedding = embedding / (np.linalg.norm(embedding) + 1e-9)
        scores = [float(np.dot(embedding, item["centroid"])) for item in clusters]
        best = int(np.argmax(scores)) if scores else -1
        if best >= 0 and scores[best] >= threshold:
            cluster = clusters[best]
            cluster["embeddings"].append(embedding)
            centroid = np.mean(cluster["embeddings"], axis=0)
            cluster["centroid"] = centroid / (np.linalg.norm(centroid) + 1e-9)
            cluster["pitch"].append(_median_pitch(utterance))
            assignments.append(best)
        else:
            clusters.append({"centroid": embedding, "embeddings": [embedding], "pitch": [_median_pitch(utterance)]})
            assignments.append(len(clusters) - 1)
    threshold_hz = float(os.getenv("SPEAKER_PITCH_THRESHOLD_HZ", "165"))
    for cluster in clusters:
        pitches = [p for p in cluster["pitch"] if p is not None]
        cluster["gender"] = "female" if pitches and float(np.median(pitches)) >= threshold_hz else "male"
    return [clusters[index]["gender"] if index is not None else "male" for index in assignments], len(clusters)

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

    speaker_genders, speaker_count = _speaker_assignments(source_wav, segments, work)
    print(f"[dubbing] clustered {speaker_count} speaker(s)")
    rendered = []
    for index, segment in enumerate(segments):
        source_text = segment.text.strip()
        if not source_text:
            continue
        translated = _translate(source_text)
        if not translated:
            continue
        gender = speaker_genders[index]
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
    bg_volume = float(os.getenv("DUB_BACKGROUND_VOLUME", "0.14"))
    filters.append(f"[0:a]volume={bg_volume},aresample=48000[background]")
    graph = ";".join(filters) + ";" + "".join(labels) + f"[background]amix=inputs={len(labels)+1}:duration=longest:normalize=0[dub]"
    _run([
        "ffmpeg", "-y", *inputs, "-filter_complex", graph,
        "-map", "0:v:0", "-map", "[dub]", "-c:v", "copy",
        "-c:a", "aac", "-b:a", "192k", "-t", str(duration), output,
    ])
    return output
