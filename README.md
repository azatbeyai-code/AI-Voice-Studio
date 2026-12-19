# AI Voice Studio

AI Voice Studio — ruscha videodagi nutqni aniqlash, o‘zbekchaga tarjima qilish va foydalanuvchi yuklagan rozilikli ovoz namunasi bilan dublyaj qilish uchun loyiha.

## Dublyaj oqimi
1. Video audiosi ajratiladi va ruscha nutq segmentlari faster-whisper bilan aniqlanadi.
2. Har bir segment mahalliy NLLB-200 modeli orqali rus tilidan o‘zbekchaga tarjima qilinadi.
3. Navoiy TTS / CosyVoice2 yuklangan ovoz namunasidan foydalanib o‘zbekcha nutq yaratadi.
4. Segmentning ovoz balandligi (pitch) taxminan tekshiriladi: erkak deb topilsa Yigit profili, ayol deb topilsa Qiz profili ishlatiladi.
5. Yangi nutq segmentlari asl nutq boshlangan vaqtga joylanadi va videoga MP4 sifatida qo‘shiladi.

Bu oqim tashqi pullik TTS yoki tarjima API xizmatiga so‘rov yubormaydi. Modellar serverga yuklanib, serverning o‘zida ishlaydi.

## Ovoz namunalarini qo‘shish
Saytda Yigit ovozi va Qiz ovozi profillarini yarating, har biriga tegishli audio yozuvni va aynan aytilgan matnni yuklang. Audio yozuvlar DATA_DIR ichida saqlanadi; ularni GitHub repozitoriyasiga joylamang.

Oldingi chatga yuborilgan audio fayllar hosting serveriga avtomatik ko‘chmaydi. Ularni saytga bir marta yuklash kerak; qayta yozib olish shart emas.

## Ishga tushirish
Python 3.11+, FFmpeg va CUDA GPU kerak.

```bash
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000
```

Navoiy TTS alohida mahalliy model runtime sifatida o‘rnatiladi. CosyVoice kodi va Navoiy checkpoint fayllarini serverga joylang:
- CosyVoice: https://github.com/FunAudioLLM/CosyVoice
- Navoiy TTS: https://huggingface.co/aisha-org/navoiy-tts

Rasmiy inference skripti quyidagi argumentlardan foydalanadi:
```bash
python navoiy-tts/inference.py --cosyvoice-dir CosyVoice --base-model-dir CosyVoice/pretrained_models/CosyVoice2-0.5B --checkpoint navoiy-tts/emotion_600h_joint.pt --reference reference.wav --text "Assalomu alaykum." --emotion calm --output output.wav
```

## Muhit sozlamalari
- DATA_DIR: doimiy ma'lumotlar va audio fayllar papkasi.
- WHISPER_MODEL: ASR modeli, standart small.
- WHISPER_DEVICE: ASR uchun cpu yoki cuda.
- WHISPER_COMPUTE_TYPE: standart int8.
- TRANSLATION_MODEL: standart facebook/nllb-200-distilled-600M.
- COSYVOICE_DIR: CosyVoice source papkasi.
- COSYVOICE_BASE_MODEL: CosyVoice2-0.5B model papkasi.
- NAVOIY_CHECKPOINT: Navoiy .pt checkpoint yo‘li.
- NAVOIY_INFERENCE: Navoiy inference.py yo‘li.
- NAVOIY_PYTHON: Navoiy/CosyVoice CUDA muhitidagi Python executable.

Hostingda DATA_DIR uchun persistent disk ulang. Model fayllari va foydalanuvchi audio namunalari repozitoriyaga commit qilinmasin.

## Hozirgi MVP cheklovlari
Joriy dublyaj pitch asosida erkak/ayol segmentlarini taxminan ajratadi va ularga tanlangan Yigit/Qiz profillarini qo‘llaydi. Bu to‘liq speaker diarizatsiyasi emas: bir xil jinsdagi bir nechta odamni alohida shaxs sifatida ajratmaydi, pitch diapazonlari ustma-ust tushishi mumkin.

Ruscha subtitr matni emas, hozircha videoning ruscha audio nutqi ASR orqali olinadi; subtitr fayli bilan sinxronlashtirish ham keyingi bosqich.

Navoiy TTS rasmiy inference skripti CUDA GPU talab qiladi. GPU bo‘lmagan FadeHost muhitida dublyaj ishlamaydi; modelni CUDA GPU serverida ishga tushirish kerak. Kodni GitHub'ga yuborish modelning yuklanganini yoki runtime tayyorligini anglatmaydi.