"""Local speech prosody for the SkyNet telephone line."""

import logging
import re
from html import escape

from skynet_voice_audio import SpeakerError
from skynet_voice_transport import SAMPLE_RATE, wave_input


LOG = logging.getLogger(__name__)
TRANSFER_NOTICE = "Сейчас соединю вас с оператором. Пожалуйста, оставайтесь на линии."
SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?…])\s+(?=[А-ЯЁA-Z])")
QUESTION_FOCUS = {
    "Передать это в техподдержку?": "Передать",
    "Передать это обращение специалисту?": "Передать",
    "Соединить вас с оператором?": "Соединить",
    "Вы уже видите платёж в личном кабинете?": "видите",
    "На каких устройствах это происходит?": "каких",
    "Получилось открыть сайт?": "Получилось",
}


def phone_ssml(text):
    phrases = SENTENCE_BOUNDARY.split(" ".join(text.replace("*", "").split()))
    segments = []
    for phrase in phrases:
        escaped = escape(phrase)
        if phrase.endswith("?"):
            if focus := QUESTION_FOCUS.get(phrase):
                escaped = escaped.replace(focus, f"*{focus}*", 1)
            escaped = f'<prosody rate="95%">{escaped}</prosody>'
        if segments:
            pause = 220 if phrase.endswith("?") else 160
            segments.append(f'<break time="{pause}ms"/> ')
        segments.append(escaped)
    return "<speak>" + "".join(segments) + "</speak>"


class SkyNetSpeech:
    def __init__(self, speech, voice):
        self.speech = speech
        self.silero = speech.silero if voice.startswith("silero:") else None
        if self.silero is not None:
            # Reuse the existing local model loader and its integrity check.
            self.silero.speak("Здравствуйте.", voice.removeprefix("silero:"))

    def transcribe(self, *args, **kwargs):
        return self.speech.transcribe(*args, **kwargs)

    def speak(self, text, voice):
        text = re.sub(r"\bSkyNet\b", "Скайнет", text, flags=re.IGNORECASE)
        if self.silero is None:
            return self.speech.speak(text, voice)
        import torch

        try:
            with self.silero.lock, torch.inference_mode():
                audio = self.silero.model.apply_tts(ssml_text=phone_ssml(text),
                                                    speaker=voice.removeprefix("silero:"),
                                                    sample_rate=SAMPLE_RATE, intensity=2)
                if audio.numel() == 0 or not bool(audio.abs().max() > 0.0001):
                    raise SpeakerError("Silero не вернул звук для телефонной линии.")
                pcm = audio.clamp(-1, 1).mul(32767).to(torch.int16).numpy().astype("<i2", copy=False)
        except (AssertionError, OSError, RuntimeError, ValueError, SpeakerError) as error:
            LOG.warning("Телефонная разметка Silero не сработала (%s). Повтор без разметки.", type(error).__name__)
            return self.speech.speak(text, voice)
        return wave_input(pcm.tobytes())
