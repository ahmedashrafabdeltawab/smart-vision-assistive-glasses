import os
import logging

# اقفل لوجات جوجل المزعجة
logging.getLogger("google").setLevel(logging.ERROR)
logging.getLogger("grpc").setLevel(logging.ERROR)

def _fallback_tts(text: str):
    # fallback محلي (عشان pipeline ما تقعش لو Gemini اتأخر/اتقفل)
    try:
        import pyttsx3
        eng = pyttsx3.init()
        eng.setProperty("rate", 185)
        eng.say(text)
        eng.runAndWait()
    except Exception:
        # آخر حل: اطبع النص بس
        print("[TTS]", text)

MODEL_TTS = "gemini-2.5-flash-preview-tts"

def speak_arabic(text: str, quiet: bool = True):
    text = (text or "").strip()
    if not text:
        return

    api_key = os.getenv("GEMINI_API_KEY", "")
    if not api_key:
        _fallback_tts(text)
        return

    try:
        import simpleaudio as sa
        from google import genai

        client = genai.Client(api_key=api_key)

        full_prompt = (
            "انطق النص ده بلهجة مصرية قاهرية طبيعية وواضحة، "
            "صوت راجل شاب هادي وودود:\n"
            f"{text}"
        )

        resp = client.models.generate_content(
            model=MODEL_TTS,
            contents=full_prompt,
            config={"response_modalities": ["AUDIO"]},
        )

        audio_bytes = resp.candidates[0].content.parts[0].inline_data.data

        wave_obj = sa.WaveObject(
            audio_bytes,
            num_channels=1,
            bytes_per_sample=2,
            sample_rate=24000
        )
        play_obj = wave_obj.play()
        play_obj.wait_done()

    except Exception as e:
        # هنا كان بيطبع RetryInfo (retry_delay) بشكل مزعج
        # هنخليه يبدّل للـ fallback بهدوء
        if not quiet:
            print("Gemini TTS failed:", str(e))
        _fallback_tts(text)