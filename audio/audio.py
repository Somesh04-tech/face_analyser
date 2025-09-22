import pyttsx3

def announce_name(name: str):
    """Announce the detected person's name using text-to-speech."""
    engine = pyttsx3.init()
    engine.say(f"Hello {name}")
    engine.runAndWait()
