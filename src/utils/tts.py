import pyttsx3

# Initialize once (important for performance)
_engine = pyttsx3.init()

# Automotive-friendly voice tuning
_engine.setProperty("rate", 165)    # speech speed
_engine.setProperty("volume", 1.0)  # max volume


def speak(text: str):
    """
    Convert diagnostic text to speech.
    Designed for automotive real-time output.
    """
    if not text or not isinstance(text, str):
        return

    _engine.say(text)
    _engine.runAndWait()
