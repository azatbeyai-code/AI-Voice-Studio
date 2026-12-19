# AI Voice Studio

AI Voice Studio — ruscha videodagi nutqni aniqlash, o‘zbekchaga tarjima qilish va foydalanuvchi yuklagan rozilikli ovoz namunasi bilan dublyaj qilish uchun loyiha.

## Dublyaj oqimi
1. Video audiosi ajratiladi va ruscha nutq segmentlari faster-whisper bilan aniqlanadi.
2. Har bir segment mahalliy NLLB-200 modeli orqali rus tilidan o‘zbekchaga tarjima qilinadi.
3. Navoiy TTS / CosyVoice2 yuklangan ovoz namunasidan foydalanib o‘zbekcha nutq yaratadi.
4. Resemblyzer ovoz embeddinglari orqali gap segmentlari bir xil personajlarga guruhlanadi; pitch medianasi bilan personaj erkak/ayol deb taxmin qilinadi.
5. Erkak segmentlariga Yigit profili, ayol segmentlariga Qiz profili qo‘llanadi. Asl audio past balandlikda fon sifatida saqlanadi.
6. Yangi nutq segmentlari asl gap boshlangan vaqtga joylanadi va MP4 eksport qilinadi.

Bu oqim tashqi pullik TTS yoki tarjima API xizmatiga so‘rov yubormaydi. Modellar serverga yuklanib, serverning o‘zida ishlaydi.

## Ovoz namunalarini qo‘shish
Saytda Yigit ovozi va Qiz ovozi profillarini yarating, har biriga tegishli audio yozuvni va aynan aytilgan matnni yuklang. Audio yozuvlar DATA_DIR ichida saqlanadi; ularni GitHub repozitoriyasiga joylamang.

Oldingi chatga yuborilgan audio fayllar hosting serveriga avtomatik ko‘chmaydi. Ularni saytga bir marta yuklash kerak; qayta yozib olish shart emas.

## Ishga tushirish
Python 3.11+, FFmpeg va CUDA GPU kerak.

```bash
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port ${PORT:-8080}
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
- SPEAKER_SIMILARITY_THRESHOLD: speaker embedding klasterlash chegarasi, standart 0.72.
- SPEAKER_PITCH_THRESHOLD_HZ: erkak/ayol taxminiy chegarasi, standart 165 Hz.
- DUB_BACKGROUND_VOLUME: asl fon audio balandligi, standart 0.14.
- TRANSLATION_MODEL: standart facebook/nllb-200-distilled-600M.
- COSYVOICE_DIR: CosyVoice source papkasi.
- COSYVOICE_BASE_MODEL: CosyVoice2-0.5B model papkasi.
- NAVOIY_CHECKPOINT: Navoiy .pt checkpoint yo‘li.
- NAVOIY_INFERENCE: Navoiy inference.py yo‘li.
- NAVOIY_PYTHON: Navoiy/CosyVoice CUDA muhitidagi Python executable.

Hostingda DATA_DIR uchun persistent disk ulang. Model fayllari va foydalanuvchi audio namunalari repozitoriyaga commit qilinmasin.

## Hozirgi MVP cheklovlari
Joriy dublyaj mahalliy Resemblyzer embeddinglari bilan segmentlarni speaker klasterlariga ajratadi va pitch medianasi asosida klasterga Yigit/Qiz profilini biriktiradi. Bu to‘liq professional diarizatsiya emas; qisqa gaplar, ustma-ust nutq va shovqin klasterlash aniqligini pasaytirishi mumkin. Asl soundtrack 14% balandlikda saqlanadi, shu sababli ruscha asl nutq ham biroz eshitilishi mumkin.

Ruscha subtitr matni emas, hozircha videoning ruscha audio nutqi ASR orqali olinadi; subtitr fayli bilan sinxronlashtirish ham keyingi bosqich.

Navoiy TTS rasmiy inference skripti CUDA GPU talab qiladi. GPU bo‘lmagan FadeHost muhitida dublyaj ishlamaydi; modelni CUDA GPU serverida ishga tushirish kerak. Kodni GitHub'ga yuborish modelning yuklanganini yoki runtime tayyorligini anglatmaydi.