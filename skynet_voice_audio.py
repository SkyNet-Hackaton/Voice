"""Offline Russian speech engines used by the standalone Voice module."""

import base64
import hashlib
import importlib.util
import io
import json
import logging
import os
import re
import subprocess
import threading
import wave
from itertools import chain
from pathlib import Path


LOGGER = logging.getLogger("voice.stt")
ROOT = Path(__file__).resolve().parent
SILERO_NAME = "v5_6_ru.pt"
SILERO_SHA256 = "04cc9b1d08ce38bcaa9d02c488d80d3e6806d17f7eaa7c95982f36a3cbf50b2e"
SILERO_SPEAKERS = ("kseniya", "xenia", "baya", "aidar", "eugene")
DEFAULT_SILERO_VOICE = "silero:xenia"
# Whisper occasionally invents these phrases from line noise. They are not
# plausible SkyNet support answers, so drop such segments instead of acting on
# them. This is a safe guard, not a replacement for VAD or confidence checks.
HALLUCINATIONS = re.compile(
    r"подписывайтесь|ставьте лайк|субтитр|продолжение следует|"
    r"спасибо за просмотр|редактор субтитров|спокойная музыка",
    re.IGNORECASE)
# Bias the decoder toward support vocabulary. Hotwords condition the text
# prompt only, so audio still never leaves this machine and there is no extra
# cloud call. Synthetic A/B: 22 -> 14 word errors on 20 noisy clips
# (clean/15/10/7 dB). No street or person names, so the bias cannot invent an
# address; empty value disables it.
STT_HOTWORDS = os.getenv(
    "SKYNET_STT_HOTWORDS",
    "интернет, ноутбук, телефон, оплата, платёж, зачислилась, подключение, "
    "техподдержка, тариф, роутер, адрес, заявка, специалист, оператор").strip()
# Whisper turns "платёж" into the non-word "платёшь" on this line even at a
# clean signal. Correct only non-words, so a real Russian word is never
# replaced. Evidence: qa synthetic STT bench 2026-11-28.
STT_CORRECTIONS = tuple((re.compile(rf"\b{pattern}\b", re.IGNORECASE), replacement)
                        for pattern, replacement in (
    ("платёшь", "платёж"),
    ("аплата", "оплата"),
    ("ноутбукс", "ноутбук"),
    ("ноутбукте", "ноутбуке"),
))
# "auto" uses the GPU when the container can see one and silently keeps the
# CPU path otherwise, so the same image works on a laptop and on a CPU host.
# Set SKYNET_STT_DEVICE=cpu to force the old behaviour; "cuda" makes a missing
# GPU a warning instead of a silent fallback.
STT_DEVICE = os.getenv("SKYNET_STT_DEVICE", "auto").strip().lower()
STT_CUDA_COMPUTE = os.getenv("SKYNET_STT_COMPUTE", "int8_float16").strip()
STT_CPU_THREADS = int(os.getenv("SKYNET_STT_THREADS", "4"))


def correct_domain_words(text):
    """Fix known non-word ASR slips without touching valid words."""
    for pattern, replacement in STT_CORRECTIONS:
        text = pattern.sub(
            lambda match: replacement.capitalize() if match.group(0)[:1].isupper() else replacement,
            text)
    return text


def normalise_peak(samples):
    """Lift quiet speech without letting a single click pin the level.

    AudioSocket captures on this setup contain a recurring transient at ~0.98
    full scale that does not scale with microphone gain. Using the absolute
    maximum as the level meant normalisation never ran, so lowering the mic
    made recognition worse. The 99.9th percentile ignores such isolated
    samples; the clip keeps an over-boosted transient from wrapping.
    """
    import numpy as np

    if not samples.size:
        return samples
    level = np.abs(samples)
    robust = float(np.percentile(level, 99.9))
    if 0.01 <= robust < 0.9:
        samples = np.clip(samples * min(0.95 / robust, 4.0), -0.98, 0.98)
    return samples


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

    def speak(self, text, speaker, *, ssml=False):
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
            content = {"ssml_text": text} if ssml else {"text": text.replace("*", "")}
            audio = self.model.apply_tts(**content, speaker=speaker, sample_rate=rate)
            if audio.numel() == 0 or not bool(audio.abs().max() > 0.0001):
                raise SpeakerError("Silero не вернул звук для телефонной линии.")
            pcm = audio.clamp(-1, 1).mul(32767).to(torch.int16).numpy().astype("<i2", copy=False)
        data = io.BytesIO()
        with wave.open(data, "wb") as wav:
            wav.setparams((1, 2, rate, 0, "NONE", "not compressed"))
            wav.writeframes(pcm.tobytes())
        return data.getvalue()


class LocalSpeech:
    def __init__(self):
        self.model = None
        self.device = None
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
        if STT_DEVICE in ("auto", "cuda"):
            try:
                self.model = engine(model, device="cuda", compute_type=STT_CUDA_COMPUTE,
                                    local_files_only=True)
                self.device = "cuda"
                LOGGER.warning("STT device=cuda compute=%s model=%s", STT_CUDA_COMPUTE, model)
                return
            except Exception as error:  # missing driver, VRAM or CUDA libs
                LOGGER.warning("STT CUDA unavailable (%s); using CPU", error)
        self.model = engine(model, device="cpu", compute_type="int8",
                            cpu_threads=STT_CPU_THREADS, local_files_only=True)
        self.device = "cpu"
        LOGGER.warning("STT device=cpu threads=%s model=%s", STT_CPU_THREADS, model)

    def warmup(self):
        """Pay CUDA/cuDNN setup at startup instead of on the first live turn."""
        import numpy as np

        with self.lock:
            if self.model is None:
                self.load_transcriber()
            self.model.transcribe(np.zeros(8000, dtype=np.float32), language="ru",
                                  beam_size=1, vad_filter=False,
                                  without_timestamps=True,
                                  condition_on_previous_text=False)

    def transcribe(self, data, *, allow_empty=False):
        try:
            samples = decode_wav(data, sample_rate=16000)
            # A quiet handset makes Whisper lose word endings. Normalise only
            # recordings that contain real speech, and cap the boost at 12 dB
            # so line noise is not amplified into a hallucination.
            samples = normalise_peak(samples)
            with self.lock:
                if self.model is None:
                    self.load_transcriber()
                segments, _ = self.model.transcribe(samples, language="ru", vad_filter=True, beam_size=5,
                                                    without_timestamps=True, condition_on_previous_text=False,
                                                    temperature=0.0, hotwords=STT_HOTWORDS or None)
                pieces = []
                for segment in segments:
                    if segment.no_speech_prob > 0.8 or (
                            segment.no_speech_prob > 0.6 and segment.avg_logprob < -0.9):
                        continue
                    piece = segment.text.strip()
                    if piece and not HALLUCINATIONS.search(piece):
                        pieces.append(piece)
                text = correct_domain_words(" ".join(pieces).strip())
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
