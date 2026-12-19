# AI Voice Studio

AI Voice Studio — ovoz profillari kutubxonasi, matnni tanlangan ovozda gapirtirish va videodan subtitr olish uchun boshlang‘ich modul.

## Hozirgi modullar
- Alohida ovoz profillari: masalan, **Yigit ovozi** va **Qiz ovozi**.
- Har bir profilga MP3/WAV/M4A/OGG/FLAC audio namunalarini va namunada aytilgan matnni saqlash.
- ElevenLabs orqali rozilik tasdiqlangan ovoz uchun voice-clone model yaratish.
- Tanlangan ovoz bilan matnni MP3 formatida gapirtirish.
- Video yuklash, FFmpeg orqali audio ajratish, faster-whisper bilan SRT subtitr yaratish.
- SQLite va audio fayllar DATA_DIR ichida saqlanadi.

## Ishga tushirish
Python 3.11+ va FFmpeg kerak.

```bash
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000
```

## Muhit sozlamalari
- `DATA_DIR`: doimiy ma'lumotlar papkasi.
- `ELEVENLABS_API_KEY`: ElevenLabs API kaliti; ovoz modelini yaratish va TTS uchun kerak.
- `WHISPER_MODEL`: faster-whisper modeli (standart: small).
- `WHISPER_DEVICE`: cpu yoki mos GPU hostda cuda.
- `WHISPER_COMPUTE_TYPE`: standart int8.

Hostingda `DATA_DIR` uchun persistent disk ulang. Audio namunalarni GitHub'ga joylamang.

## Sinash tartibi
1. Saytda **Yigit ovozi** profilini yarating va uning audio namunasini yuklang.
2. **Qiz ovozi** profilini yarating va qiz ovozi audio namunasini yuklang.
3. Har bir profil ichida **AI ovoz modelini yaratish** tugmasini bosing.
4. Matnni tanlangan ovozda gapirtirib, MP3 ni eshiting.

## Hozircha mavjud bo'lmagan funksiyalar
Hozirgi versiya matnni tanlangan klon ovozida gapirtiradi va videodan subtitr oladi. Videodagi turli personajlarni avtomatik aniqlash, ularga ovoz taqsimlash, nutqni original vaqtga moslash va tayyor dublyaj videosini eksport qilish keyingi bosqichda qo'shiladi.

Ovoz klonlashdan oldin ovoz egasining aniq roziligini oling. ElevenLabs API tariflari va ovoz klonlash imkoniyati hisob turiga bog'liq.
