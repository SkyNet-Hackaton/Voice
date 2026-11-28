"""Local speech prosody for the SkyNet telephone line."""

import logging
import re
from html import escape

from skynet_voice_audio import SpeakerError
from skynet_voice_transport import SAMPLE_RATE, wave_input


LOG = logging.getLogger(__name__)
TRANSFER_NOTICE = "Сейчас соединю вас с оператором. Пожалуйста, оставайтесь на линии."
SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?…])\s+(?=[А-ЯЁA-Z])")
BRAND = re.compile(r"\bSkyNet\b", re.IGNORECASE)
WIFI = re.compile(r"\bWi[-‐‑– ]?Fi\b", re.IGNORECASE)


def spoken_text(text):
    return WIFI.sub("вай-фай", BRAND.sub("Скайнет", text))


def phone_ssml(text):
    phrases = SENTENCE_BOUNDARY.split(" ".join(text.replace("*", "").split()))
    segments = []
    for phrase in phrases:
        if segments:
            pause = 110 if phrase.endswith("?") else 80
            segments.append(f'<break time="{pause}ms"/> ')
        segments.append(escape(phrase))
    return "<speak>" + "".join(segments) + "</speak>"


class SkyNetSpeech:
    def __init__(self, speech, voice):
        self.speech = speech
        self.voice = "" if voice == "windows" else voice
        self.fixed_audio = {}
        self.silero = speech.silero if voice.startswith("silero:") else None
        if self.silero is not None:
            # Reuse the existing local model loader and its integrity check.
            self.silero.speak("Здравствуйте.", voice.removeprefix("silero:"))

    def transcribe(self, *args, **kwargs):
        return self.speech.transcribe(*args, **kwargs)

    def warmup(self, prompts):
        # The caller supplies only built-in lines, before accepting any calls.
        self.fixed_audio = {spoken_text(prompt): self.speak(prompt, self.voice) for prompt in prompts}

    def speak(self, text, voice):
        text = spoken_text(text)
        if voice == self.voice and text in self.fixed_audio:
            return self.fixed_audio[text]
        if self.silero is None or not voice.startswith("silero:"):
            return self.speech.speak(text, voice)
        import torch

        try:
            with self.silero.lock, torch.inference_mode():
                audio = self.silero.model.apply_tts(ssml_text=phone_ssml(text),
                                                    speaker=voice.removeprefix("silero:"),
                                                    sample_rate=SAMPLE_RATE)
                if audio.numel() == 0 or not bool(audio.abs().max() > 0.0001):
                    raise SpeakerError("Silero не вернул звук для телефонной линии.")
                pcm = audio.clamp(-1, 1).mul(32767).to(torch.int16).numpy().astype("<i2", copy=False)
        except (AssertionError, OSError, RuntimeError, ValueError, SpeakerError) as error:
            LOG.warning("Телефонная разметка Silero не сработала (%s). Повтор без разметки.", type(error).__name__)
            return self.speech.speak(text, voice)
        return wave_input(pcm.tobytes())
