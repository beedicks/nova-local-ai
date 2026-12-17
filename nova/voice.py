"""Voice input and output, all running on your own machine.

* ``Speaker`` reads answers aloud with pyttsx3, which uses the voices already
  installed in Windows (SAPI5), macOS or Linux (eSpeak).
* ``Listener`` records from the microphone until you stop talking, then turns
  the audio into text with faster-whisper (a local Whisper model).
* ``split_wake_word`` checks a transcript for the wake word and returns any
  request said in the same breath, so "NOVA, what time is it in Tokyo?" works
  as one sentence.

v0.5 bugs fixed here:
  - It used Google's online speech recognizer; speech now stays on the PC.
  - After hearing the wake word it called ``listen()`` again and waited for a
    second sentence, which made it look like it "heard me but never searched".
    The request is now taken from the same sentence, and NOVA only listens
    again if you said the wake word on its own.

The heavy audio packages are imported only when voice is used, so text mode
and the tests run without them.
"""

from __future__ import annotations

import io
import logging
import re
from typing import Any

from .config import VoiceSettings

log = logging.getLogger(__name__)

# Words speech-to-text often hears instead of "nova". Extend if yours differs.
SOUNDS_LIKE = {
    "nova": {"nova", "nover", "novah", "know va", "no va"},
}


def split_wake_word(transcript: str, wake_word: str) -> tuple[bool, str]:
    """Return (heard_wake_word, rest_of_request).

    >>> split_wake_word("Nova, what's the weather?", "nova")
    (True, "what's the weather?")
    >>> split_wake_word("what's the weather", "nova")
    (False, '')
    """
    text = transcript.strip()
    variants = SOUNDS_LIKE.get(wake_word.lower(), set()) | {wake_word.lower()}
    # Longest variants first so "know va" wins over "no va" style overlaps.
    for variant in sorted(variants, key=len, reverse=True):
        pattern = rf"\b(?:hey\s+|ok(?:ay)?\s+)?{re.escape(variant)}\b[\s,.!?:;-]*"
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            return True, text[match.end():].strip()
    return False, ""


def pick_voice(voices: list[Any], preference: str) -> Any | None:
    """Pick the first installed TTS voice whose name, id or language matches."""
    want = preference.lower().replace("_", "-")
    for voice in voices:
        langs = [str(lang).lower() for lang in getattr(voice, "languages", [])]
        haystack = " ".join([str(voice.name).lower(), str(voice.id).lower(), *langs])
        if want and want in haystack.replace("_", "-"):
            return voice
    return None


class Speaker:
    """Text-to-speech through the system's installed voices."""

    def __init__(self, settings: VoiceSettings):
        import pyttsx3

        self.engine = pyttsx3.init()
        self.engine.setProperty("rate", settings.tts_rate)
        voice = pick_voice(self.engine.getProperty("voices"), settings.tts_voice)
        if voice is not None:
            self.engine.setProperty("voice", voice.id)
        else:
            log.warning("No installed voice matches %r; using the default voice. "
                        "Windows: Settings > Time & language > Speech > Add voices.",
                        settings.tts_voice)

    def say(self, text: str) -> None:
        self.engine.say(text)
        self.engine.runAndWait()


class Listener:
    """Microphone capture plus local speech-to-text."""

    def __init__(self, settings: VoiceSettings):
        import speech_recognition as sr
        from faster_whisper import WhisperModel

        self.settings = settings
        self.sr = sr
        self.recognizer = sr.Recognizer()
        self.recognizer.pause_threshold = settings.pause_seconds
        # int8 on CPU keeps memory and CPU use low; a GPU isn't needed.
        self.model = WhisperModel(settings.whisper_model, device="cpu", compute_type="int8")
        self.microphone = sr.Microphone()
        with self.microphone as source:
            # Measure background noise once so quiet rooms and loud rooms both work.
            self.recognizer.adjust_for_ambient_noise(source, duration=1.0)

    def hear(self, timeout: float | None = None) -> str:
        """Record one phrase and return it as text ('' if nothing was heard)."""
        with self.microphone as source:
            try:
                audio = self.recognizer.listen(
                    source, timeout=timeout,
                    phrase_time_limit=self.settings.max_phrase_seconds,
                )
            except self.sr.WaitTimeoutError:
                return ""
        wav = io.BytesIO(audio.get_wav_data(convert_rate=16000))
        segments, _ = self.model.transcribe(wav, language="en", vad_filter=True)
        return " ".join(s.text.strip() for s in segments).strip()

    def wait_for_request(self) -> str:
        """Block until the wake word is heard, then return the spoken request."""
        while True:
            heard = self.hear()
            found, request = split_wake_word(heard, self.settings.wake_word)
            if not found:
                continue
            if request:
                return request
            # Wake word on its own ("NOVA."): give the user a moment to ask.
            return self.hear(timeout=6)
