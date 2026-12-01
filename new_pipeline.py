import re
from gemini_tts import speak_arabic as speak
from spe_recognition import listen_once

import money_det
import llamavisionn

WAKE_WORDS = ["يا نظارة", "يا نضارة", "يا نداره", "يا نضاره", "يا نذارة"]

def _norm(text: str) -> str:
    t = (text or "").strip().lower()
    t = re.sub(r"\s+", " ", t)
    return t

def heard_wake(text: str) -> bool:
    t = _norm(text)
    return any(w in t for w in WAKE_WORDS)

def classify_choice(text: str) -> str | None:
    t = _norm(text)
    if any(w in t for w in ["فلوس", "نقود", "مجموع", "اجمالي", "الفلوس", "قد ايه", "قديه"]):
        return "money"
    if any(w in t for w in ["منيو", "قائمة", "اقرأ", "نص", "مينو", "menu"]):
        return "menu"
    return None

def ask_choice() -> str | None:
    speak("ازاي اقدر اساعدك؟ اختار: منيو ولا فلوس.")
    for _ in range(4):
        txt = listen_once(duration=4)
        if txt:
            c = classify_choice(txt)
            if c:
                return c
            speak("مفهمتش. قول منيو او فلوس.")
    return None

def main():
    speak("جاهزة. قول يا نظارة عشان تشغلني .")
    while True:
        txt = listen_once(duration=3.5)
        if not txt:
            continue

        if not heard_wake(txt):
            continue

        speak("اهلا. ازاي اقدر اساعدك؟")
        choice = ask_choice()
        if not choice:
            speak("تمام. قولي يا نظارة تاني لما تحتاجيني.")
            continue

        if choice == "money":
            money_det.run_money_mode(show_window=True)
        elif choice == "menu":
            llamavisionn.run_menu_mode(show_window=True)
        else:
            speak("مش فاهمة الاختيار.")

        speak("تحبي حاجة تانية؟ قول يا نظارة.")

if __name__ == "__main__":
    main()