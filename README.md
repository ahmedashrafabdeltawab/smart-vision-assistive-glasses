# 👓 Smart Vision: AI Smart Glasses for Blind People

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![YOLO](https://img.shields.io/badge/YOLO-Ultralytics-111F68)
![Ollama](https://img.shields.io/badge/Ollama-Llama%203.2%20Vision-000000)
![Gemini](https://img.shields.io/badge/Gemini-TTS-4285F4?logo=google&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)
![Status](https://img.shields.io/badge/status-graduation%20project%20%E2%80%93%20in%20progress-orange)

**Graduation project:** a voice-driven assistive pipeline for smart glasses. It helps blind and visually-impaired people in Egypt read menus and count money, and it speaks **Egyptian Arabic (Cairo dialect)**.

🌐 **Project landing page:** [ahmedashrafabdeltawab.github.io/smart-vision-assistive-glasses](https://ahmedashrafabdeltawab.github.io/smart-vision-assistive-glasses/)

---

## Problem statement

Visually-impaired people in Egypt face everyday barriers: reading a printed restaurant menu, or knowing which banknotes they are holding. Most assistive apps don't speak the local dialect. Smart Vision combines computer vision and LLMs behind a hands-free voice interface in Egyptian Arabic.

## How it works

```
 "يا نظارة" (wake word)
        │
        ▼
  Speech recognition (ar-EG) ──► choose mode by voice
        │                              │
        ├── "منيو"  ► Camera ► auto-crop ► Llama 3.2 Vision OCR (Ollama) ► EN→AR translation ─┐
        │                                                                                    ├─► Gemini TTS (Egyptian Arabic)
        └── "فلوس"  ► Camera ► best-frame selection ► YOLO banknote detection ► total + order ─┘
```

| Stage | Technology |
|---|---|
| Wake word & voice commands | `SpeechRecognition` (Google Web Speech, `ar-EG`) |
| Menu OCR | **Llama 3.2 Vision** running locally via **Ollama** |
| Translation | `deep-translator` (Google Translate) |
| Banknote detection | Custom-trained **YOLO** model (`models/best_15e.pt`, 15 epochs) for Egyptian notes 5/10/20/50/100/200 EGP |
| Speech output | **Gemini 2.5 Flash TTS** with an Egyptian-dialect voice prompt, falling back to offline `pyttsx3` |

## Features

**Implemented**
1. **Wake word + conversational flow.** Say "يا نظارة" and the glasses ask which mode you want.
2. **Menu reading.** Capture → auto-crop → OCR with Llama 3.2 Vision → translate to Arabic → read aloud.
3. **Money detection.** Detects Egyptian banknotes, computes the **total**, and reads notes in right-to-left order.

**Planned / not finished**
4. **Bus guidance.** Detect bus numbers in real time and match them against a routes CSV ("اركب ده").
5. **Offline wake word** (e.g. Vosk) for lower latency.
6. **Free chat mode** with Gemini alongside the commands.

## Repository structure

```
smart-vision-assistive-glasses/
├── new_pipeline.py      # entry point: wake word + voice menu
├── spe_recognition.py   # listen_once(): microphone → Egyptian-Arabic text
├── llamavisionn.py      # menu mode: capture, crop, OCR (Llama Vision), translate, speak
├── money_det.py         # money mode: YOLO detection, total, ordering, speak
├── gemini_tts.py        # speak_arabic(): Gemini TTS with pyttsx3 fallback
├── models/best_15e.pt   # trained YOLO banknote detector
├── docs/index.html      # project landing page (GitHub Pages)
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
```

**Ollama (menu OCR)**

```bash
ollama serve
ollama pull llama3.2-vision
```

**Gemini API key (speech output).** Copy `.env.example` to `.env` or set the variable directly:

```powershell
setx GEMINI_API_KEY "your_key"
```

Without a key, speech falls back to offline `pyttsx3`.

## Run

```bash
python new_pipeline.py
```

1. Glasses: "جاهزة… قول يا نظارة"
2. User: "يا نظارة"
3. Glasses: "ازاي اقدر اساعدك؟ اختار: منيو ولا فلوس."
4. "منيو" runs `llamavisionn.run_menu_mode()`, and "فلوس" runs `money_det.run_money_mode()`.

## Troubleshooting

| Problem | Fix |
|---|---|
| Camera not opening | Close other apps using the camera; try `cam_index=1` |
| Ollama errors | Make sure `ollama serve` is running and `ollama list` shows `llama3.2-vision` |
| No speech recognized | Check the microphone and internet connection (`recognize_google` is online) |
| `PyAudio` install fails on Windows | `pip install pipwin && pipwin install pyaudio` |

## Roadmap

- [ ] Real-time bus-number detection + route matching
- [ ] Unified assistant mode (chat + commands)
- [ ] Offline wake word
- [ ] Publish banknote-detection evaluation metrics (mAP) for `best_15e.pt`

## Author

**Ahmed Ashraf AbdelTawab**, AI Engineer
[LinkedIn](https://www.linkedin.com/in/ahmed-ashraf-aa00b5304) · [Kaggle](https://www.kaggle.com/ahmedashraf299) · [GitHub](https://github.com/ahmedashrafabdeltawab)

Licensed under the [MIT License](LICENSE).
