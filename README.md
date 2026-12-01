# 👓 Smart Vision: AI Smart Glasses for Blind People

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![YOLO](https://img.shields.io/badge/YOLO-Ultralytics-111F68)
![Ollama](https://img.shields.io/badge/Ollama-Llama%203.2%20Vision-000000)
![Gemini](https://img.shields.io/badge/Gemini-Vision%20%26%20TTS-4285F4?logo=google&logoColor=white)
![ASR](https://img.shields.io/badge/ASR-wav2vec2%20Egyptian%20Arabic-FFD21E)
![Status](https://img.shields.io/badge/status-4%20modes%20working-brightgreen)
![Grade](https://img.shields.io/badge/graduation%20project-Excellent%20with%20Honors-blueviolet)

**Graduation project (Excellent with Honors):** a voice-first assistant for smart glasses that helps blind and visually impaired people in Egypt. It handles **money, menus, buses and the surrounding scene** entirely by voice, in **Egyptian Arabic**.

🌐 **Project landing page:** [ahmedashrafabdeltawab.github.io/smart-vision-assistive-glasses](https://ahmedashrafabdeltawab.github.io/smart-vision-assistive-glasses/)

---

## Problem

Everyday tasks in Egypt are visual-only: telling banknotes apart, reading a café menu, catching the right bus (route numbers are small digits on the front), or knowing what is in front of you. Most assistive tools are English-only, expensive, or need a sighted hand to aim a phone. Smart Vision works hands-free and screen-free, in the dialect users actually speak.

## Four modes, one wake phrase

Say **«يا نظارة»**, then name a mode:

| Mode | Say | What happens |
|---|---|---|
| 💵 **Money** | «فلوس» | Custom **YOLO** model detects Egyptian banknotes (5–200 EGP, front and back). Multi-frame smoothing and class voting remove jitter, and the total is spoken when you say «اقرا». |
| 📋 **Menu** | «منيو» | 30-second preview, then one capture. **Llama 3.2 Vision OCR** (Ollama) extracts the items into a per-menu index. You can then ask many Arabic questions («ايه ارخص حاجة؟») without re-running OCR, with an Arabic↔English food-alias map. |
| 🚍 **Bus guidance** | «عايزة أروح العباسية» | Extracts the origin and destination from speech, then searches a Cairo bus dataset (166 routes with their full stop lists, scraped and cleaned) and speaks the matching bus numbers. It watches the street: **YOLO** detects a bus, a crop is enhanced, **Gemini Vision** reads the route number (local OCR fallback), and Arabic-Indic digits are normalized. When the expected bus arrives it announces «الأتوبيس اللي رايح العباسية جاي أهو». Supports «في أتوبيس ولا لسه؟» status queries. |
| 🔍 **Objects** | «ايه قدامي» | On-demand YOLO scene scan with multi-frame voting and IoU clustering. It describes the nearest objects in Arabic (شخص، كرسي، باب …). |

### 🔒 Voiceprint lock
When the wake phrase is heard, a **Resemblyzer** speaker embedding is computed from that utterance. Every later listening window is checked against it, so bystanders, TV or café chatter can't hijack the session. The lock is released when the mode exits, and it disables itself if the wake clip is too short to embed.

## Architecture

```
mic ─► noise-reduce ─► speaker gate (voiceprint) ─► energy VAD ─► wav2vec2 Egyptian-Arabic ASR
                                                                        │
                                                         wake phrase + intent router
                         ┌──────────────┬──────────────────┬────────────┴──────┐
                       money           menu               bus               objects
                   YOLO (custom)   Llama 3.2 Vision    route search +     YOLO scene scan
                   + smoothing     OCR + Q&A index     YOLO + Gemini OCR  + multi-frame vote
                         └──────────────┴──────────────────┴───────────────────┘
                                                   │
                              Gemini TTS (Egyptian dialect) ─► Edge TTS ─► pyttsx3 (fallbacks)
```

## Repository structure

```
smart-vision-assistive-glasses/
├── new_pipeline.py             # entry point: wake phrase, voiceprint lock, intent router
├── spe_recognition.py          # listen_once(): mic → noise reduction → VAD → wav2vec2 ASR; command grammars
├── speaker_id.py               # Resemblyzer voiceprint enrollment + verification
├── audio_handler.py            # audio capture + Gemini audio helper
├── money_det.py                # money mode (custom YOLO banknote detector)
├── llamavisionn.py             # menu mode: capture, OCR, item index, Arabic Q&A
├── bus_guidance.py             # bus mode: destination extraction, route search, bus detection + number OCR
├── object_det.py               # object mode: YOLO scene scan + Arabic description
├── gemini_tts.py               # speak_arabic(): Gemini TTS with fallbacks
├── edge_fallback_tts.py        # Edge TTS fallback voice
├── cta_routes_cleaned.csv      # Cairo bus routes (number, from, to, stops, price)
├── super_cleaned_bus_stops.csv # full stop lists per route
├── models/best_15e.pt          # trained YOLO banknote detector
├── docs/index.html             # project landing page (GitHub Pages)
├── requirements.txt
└── .env.example
```

## Installation

```bash
git clone https://github.com/ahmedashrafabdeltawab/smart-vision-assistive-glasses.git
cd smart-vision-assistive-glasses
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt

# menu OCR
ollama serve
ollama pull llama3.2-vision
```

Copy `.env.example` to `.env` and add your Gemini key (used for speech output and bus-number OCR). Without a key, speech falls back to Edge TTS or offline `pyttsx3`.

## Run

```bash
python new_pipeline.py
```

```
User:    يا نظارة
Glasses: ازاي اقدر اساعدك؟ قول فلوس، منيو، مكان، أو ايه قدامي.
User:    عايزة أروح العباسية
Glasses: انتي واقفة فين دلوقتي؟
User:    في رمسيس
Glasses: من رمسيس لـ العباسية، لقيت ٣ اختيارات …
Glasses: الأتوبيس المناسب جاي أهو، رقمه …
```

## Known limitations

- Reading route numbers on **moving** buses is the hardest part: motion blur, distance and glare reduce OCR reliability. The module throttles OCR calls and warns the user when a number is unclear instead of guessing.
- Menu OCR quality depends on lighting and print size.
- Bus data covers the scraped Cairo routes only.

## Author

**Ahmed Ashraf AbdelTawab**, AI Engineer
[LinkedIn](https://www.linkedin.com/in/ahmed-ashraf-aa00b5304) · [Kaggle](https://www.kaggle.com/ahmedashraf299) · [GitHub](https://github.com/ahmedashrafabdeltawab)

Licensed under the [MIT License](LICENSE).
