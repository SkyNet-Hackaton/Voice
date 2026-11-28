"""Offline Russian speech engines used by the standalone Voice module."""

import base64
import hashlib
import importlib.util
import io
import json
import os
import subprocess
import threading
import wave
from itertools import chain
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SILERO_NAME = "v5_6_ru.pt"
SILERO_SHA256 = "04cc9b1d08ce38bcaa9d02c488d80d3e6806d17f7eaa7c95982f36a3cbf50b2e"
SILERO_SPEAKERS = ("kseniya", "xenia", "baya", "aidar", "eugene")


class SpeakerError(ValueError):
    pass


def decode_wav(data, sample_rate):
    import av
    import numpy as np

    resampler = av.AudioResampler(format="flt", layout="mono", rate=sample_rate)
    try:
        with av.open(io.BytesIO(data), format="wav") as container:
            frames = [frame.to_ndarray().reshape(-1)
                      for source in chain(container.decode(audio=0), (None,))
                      for frame in resampler.resample(source)]
    except (av.error.FFmpegError, ValueError) as error:
        raise SpeakerError("Не удалось прочитать звук звонка.") from error
    if not frames:
        raise SpeakerError("Звук звонка пуст.")
    return np.concatenate(frames)


class Silero:
    def __init__(self, path):
        self.path = path
        self.model = None
        self.lock = threading.Lock()

    def speak(self, text, speaker):
        import torch

        with self.lock, torch.inference_mode():
            if self.model is None:
                with self.path.open("rb") as source:
                    if hashlib.file_digest(source, "sha256").hexdigest() != SILERO_SHA256:
                        raise SpeakerError("Контрольная сумма Silero не совпала.")
                    source.seek(0)
                    torch.set_num_threads(min(4, torch.get_num_threads()))
                    self.model = torch.package.PackageImporter(source).load_pickle("tts_models", "model")
            rate = 24000
            audio = self.model.apply_tts(text=text.replace("*", ""), speaker=speaker, sample_rate=rate)
            pcm = audio.clamp(-1, 1).mul(32767).to(torch.int16).numpy().astype("<i2", copy=False)
        data = io.BytesIO()
        with wave.open(data, "wb") as wav:
            wav.setparams((1, 2, rate, 0, "NONE", "not compressed"))
            wav.writeframes(pcm.tobytes())
        return data.getvalue()


class LocalSpeech:
    def __init__(self):
        self.model = None
        self.lock = threading.Lock()
        path = Path(os.environ.get("SKYNET_SILERO_MODEL", ROOT / "runtime" / "voices" / SILERO_NAME))
        self.silero = Silero(path)

    def available_voices(self):
        voices = {f"silero:{name}" for name in SILERO_SPEAKERS
                  if self.silero.path.is_file() and importlib.util.find_spec("torch") is not None}
        if os.name == "nt":
            voices.add("windows")
        return voices

    def load_transcriber(self):
        from faster_whisper import WhisperModel

        model = os.environ.get("SKYNET_WHISPER_MODEL", "small")

        class PhoneWhisper(WhisperModel):
            def encode(self, features):
                if features.ndim == 2 and features.shape[-1] == 3000 and not features[:, 1000:].any():
                    try:
                        return super().encode(features[:, :2000].copy())
                    except (ValueError, RuntimeError):
                        pass
                return super().encode(features)

        engine = PhoneWhisper if model == "small" else WhisperModel
        self.model = engine(model, device="cpu", compute_type="int8", cpu_threads=4, local_files_only=True)

    def transcribe(self, data, *, allow_empty=False):
        try:
            samples = decode_wav(data, sample_rate=16000)
            with self.lock:
                if self.model is None:
                    self.load_transcriber()
                segments, _ = self.model.transcribe(samples, language="ru", vad_filter=True, beam_size=5,
                                                    without_timestamps=True, condition_on_previous_text=False,
                                                    temperature=0.0)
                text = " ".join(segment.text.strip() for segment in segments).strip()
        except (OSError, ValueError, RuntimeError) as error:
            raise SpeakerError("Не удалось разобрать запись звонка.") from error
        if not text and not allow_empty:
            raise SpeakerError("Речь не распознана.")
        return text

    def speak(self, text, voice):
        if voice.startswith("silero:"):
            try:
                return self.silero.speak(text, voice.removeprefix("silero:"))
            except (AssertionError, OSError, RuntimeError, ValueError) as error:
                raise SpeakerError("Локальный Silero не озвучил реплику.") from error
        if os.name != "nt" or voice not in {"", "windows"}:
            raise SpeakerError("Поддерживается установленный Silero или системная озвучка Windows.")
        script = (ROOT / "skynet_voice_windows.ps1").read_text(encoding="utf-8")
        encoded = base64.b64encode(script.encode("utf-16le")).decode("ascii")
        try:
            result = subprocess.run(["powershell.exe", "-NoLogo", "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded],
                                    input=json.dumps({"mode": "speak", "voice": "", "text": text}).encode("ascii"),
                                    capture_output=True, check=True, timeout=20,
                                    creationflags=subprocess.CREATE_NO_WINDOW)
            return base64.b64decode(result.stdout.strip(), validate=True)
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            raise SpeakerError("Системный голос Windows не озвучил реплику.") from error
