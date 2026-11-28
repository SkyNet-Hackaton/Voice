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

from skynet_voice_intonation import QUESTION_ACCENTS, has_speech, shape_voice, split_question


LOGGER = logging.getLogger("voice.stt")
ROOT = Path(__file__).resolve().parent
SILERO_NAME = "v5_6_ru.pt"
SILERO_SHA256 = "04cc9b1d08ce38bcaa9d02c488d80d3e6806d17f7eaa7c95982f36a3cbf50b2e"
SILERO_SPEAKERS = ("kseniya", "xenia", "baya", "aidar", "eugene")
DEFAULT_SILERO_VOICE = "silero:xenia"
DEFAULT_SUPERTONIC_VOICE = "supertonic:F2"
DEFAULT_TERA_VOICE = "tera:ru_f1"
SUPERTONIC_STYLES = tuple(f"{gender}{index}" for gender in "FM" for index in range(1, 6))
TTS_LOG = logging.getLogger("voice.tts")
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


def choose_voice(installed):
    return next((voice for voice in (DEFAULT_TERA_VOICE, DEFAULT_SUPERTONIC_VOICE, DEFAULT_SILERO_VOICE)
                 if voice in installed), "windows")


def pcm_wave(pcm, rate):
    data = io.BytesIO()
    with wave.open(data, "wb") as wav:
        wav.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        wav.writeframes(pcm)
    return data.getvalue()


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
        return pcm_wave(pcm.tobytes(), rate)


class Supertonic:
    REQUIRED = ("duration_predictor.onnx", "text_encoder.onnx", "vector_estimator.onnx",
                "vocoder.onnx", "tts.json", "unicode_indexer.json")

    def __init__(self, path):
        self.path = path
        self.lock = threading.Lock()
        self.engine = None
        self.styles = {}

    def available_voices(self):
        if not self.path.is_dir() or importlib.util.find_spec("supertonic") is None:
            return set()
        if not all((self.path / "onnx" / file).is_file() for file in self.REQUIRED):
            return set()
        return {f"supertonic:{name}" for name in SUPERTONIC_STYLES
                if (self.path / "voice_styles" / f"{name}.json").is_file()}

    def speak(self, text, style):
        import numpy as np

        try:
            from supertonic import TTS

            with self.lock:
                if self.engine is None:
                    self.engine = TTS(model="supertonic-3", model_dir=self.path, auto_download=False,
                                      intra_op_num_threads=4, inter_op_num_threads=1)
                if style not in self.styles:
                    self.styles[style] = self.engine.get_voice_style(style)
                audio, _ = self.engine.synthesize(
                    text.replace("*", ""), self.styles[style], lang="ru",
                    total_steps=8, speed=1.02, silence_duration=0.18,
                )
                rate = self.engine.sample_rate
                samples = audio[0]
                if not samples.size or not np.isfinite(samples).all() or np.max(np.abs(samples)) < 0.0001:
                    raise ValueError("Синтезатор вернул пустой звук.")
                pcm = np.rint(np.clip(samples * 1.35, -0.9, 0.9) * 32767).astype("<i2")
        except Exception as error:
            # ONNX Runtime exposes several independent exception types.
            raise SpeakerError(f"Supertonic не озвучил реплику ({type(error).__name__}).") from error
        return pcm_wave(pcm.tobytes(), rate)


class TeraSpeech:
    STYLES = ("ru_f1", "ru_f2", "ru_m1", "ru_m5")
    DOMAIN_STRESS = {
        "скайнет": "ск+айнет", "ноутбук": "ноутб+ук", "ноутбуке": "ноутб+уке",
        "личный": "л+ичный", "личном": "л+ичном", "личного": "л+ичного",
        "техподдержка": "техподд+ержка", "техподдержку": "техподд+ержку",
        "техподдержкой": "техподд+ержкой",
    }
    UNSTRESSED = ("в", "во", "на", "не", "со", "к", "ко", "из", "по", "у", "о", "об", "от", "до", "за")
    RUNTIME_DIGESTS = {
        "teratts": "a75273a935a0d938a2aef07365ef955a1ba5f08fdc1ba4d9fe3ee1ff68e768f8",
        "teratts_ruaccent": "0e991d3a896187420635f81d4fc4ab0805c330d04a60508f5fb98d40e659ab67",
    }

    def __init__(self, path):
        self.path = path
        self.lock = threading.Lock()
        self.engine = None
        self.questions = {}

    def _generate(self, text, style):
        return self.backend.generate_speech(self.engine, f"<ru>{text}</ru>", style)

    def _neutralize(self, samples, nucleus=None):
        if not has_speech(samples):
            return samples
        try:
            adjusted = shape_voice(samples, self.backend.SAMPLE_RATE, nucleus)
            return adjusted if has_speech(adjusted) else samples
        except (ImportError, RuntimeError, ValueError) as error:
            TTS_LOG.warning("Коррекция интонации недоступна (%s).", type(error).__name__)
            return samples

    def _render(self, text, style):
        import numpy as np

        if style != "ru_f1" or importlib.util.find_spec("parselmouth") is None:
            return self._generate(text, style)
        prefix, question = split_question(text)
        if not question:
            return self._neutralize(self._generate(text, style))
        if question not in self.questions:
            original = self._generate(question, style)
            if not has_speech(original):
                return self._neutralize(self._generate(text, style))
            self.questions[question] = self._neutralize(original, QUESTION_ACCENTS[question])
        question_audio = self.questions[question]
        if not prefix:
            return question_audio
        pause = np.zeros(round(self.backend.SAMPLE_RATE * 0.085), dtype=question_audio.dtype)
        return np.concatenate((self._neutralize(self._generate(prefix, style)), pause, question_audio))

    def available_voices(self):
        if not (self.path / "models" / "sampler_distilled_cfg3_8step.onnx").is_file():
            return set()
        return {f"tera:{name}" for name in self.STYLES
                if (self.path / "styles" / name / "style_ttl.npy").is_file()}

    def speak(self, text, style):
        import numpy as np

        try:
            with self.lock:
                if self.engine is None:
                    for name, expected in self.RUNTIME_DIGESTS.items():
                        spec = importlib.util.find_spec(name)
                        script = self.path / (name + ".py")
                        if spec is None or not spec.origin or Path(spec.origin).resolve() != script.resolve():
                            raise ValueError("Добавь каталог локальной модели TeraTTS в PYTHONPATH.")
                        with script.open("rb") as source:
                            if hashlib.file_digest(source, "sha256").hexdigest() != expected:
                                raise ValueError("Контрольная сумма исходников TeraTTS не совпала.")
                    import teratts

                    self.backend = teratts
                    self.engine = teratts.load_model(self.path, threads=4, ruaccent_mode="dictionary")
                    accents = self.engine.accentizer.accents
                    accents.update(self.DOMAIN_STRESS)
                    for word in self.UNSTRESSED:
                        accents.pop(word, None)
                # Model markup is reserved for the adapter; Core replies remain plain text.
                plain = re.sub(r"\+(?=\d)", "плюс ", text)
                plain = plain.translate(str.maketrans({"<": " ", ">": " ", "+": "", "*": ""}))
                samples = self._render(plain, style)
                if not has_speech(samples):
                    raise ValueError("Синтезатор вернул пустой звук.")
                pcm = np.rint(np.clip(samples, -0.95, 0.95) * 32767).astype("<i2")
        except Exception as error:
            raise SpeakerError(f"TeraTTS не озвучил реплику ({type(error).__name__}).") from error
        return pcm_wave(pcm.tobytes(), self.backend.SAMPLE_RATE)


class LocalSpeech:
    def __init__(self):
        self.model = None
        self.device = None
        self.lock = threading.Lock()
        path = Path(os.environ.get("SKYNET_SILERO_MODEL", ROOT / "runtime" / "voices" / SILERO_NAME))
        self.silero = Silero(path)
        model_dir = Path(os.environ.get("SKYNET_SUPERTONIC_MODEL", ROOT / "runtime" / "supertonic-3"))
        self.supertonic = Supertonic(model_dir)
        tera_dir = Path(os.environ.get("SKYNET_TERA_MODEL", ROOT / "runtime" / "tera-assets"))
        self.tera = TeraSpeech(tera_dir)
        self.optional_synths = {"tera": self.tera, "supertonic": self.supertonic}

    def available_voices(self):
        voices = {f"silero:{name}" for name in SILERO_SPEAKERS
                  if self.silero.path.is_file() and importlib.util.find_spec("torch") is not None}
        if os.name == "nt":
            voices.add("windows")
        voices.update(self.supertonic.available_voices())
        voices.update(self.tera.available_voices())
        return voices

    def select_voice(self, requested):
        installed = self.available_voices()
        while installed:
            voice = choose_voice(installed) if requested == "auto" else requested
            if voice not in installed:
                break
            engine, _, style = voice.partition(":")
            if engine not in self.optional_synths:
                return voice
            try:
                self.optional_synths[engine].speak("Здравствуйте.", style)
                return voice
            except SpeakerError as error:
                if requested != "auto":
                    raise
                installed.remove(voice)
                TTS_LOG.warning("%s Пробую резервный голос.", error)
        raise SpeakerError("Выбранный голос не установлен локально.")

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
        engine, _, style = voice.partition(":")
        if engine in self.optional_synths:
            try:
                return self.optional_synths[engine].speak(text, style)
            except SpeakerError as error:
                fallback = (DEFAULT_SILERO_VOICE if self.silero.path.is_file()
                            and importlib.util.find_spec("torch") is not None else "windows")
                if fallback == "windows" and os.name != "nt":
                    raise
                TTS_LOG.warning("%s Используется резервная озвучка.", error)
                return self.speak(text, fallback)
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
