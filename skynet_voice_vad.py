"""Streaming Silero VAD on top of the ONNX model bundled with faster-whisper.

Energy thresholds cannot separate this room's line noise (~3500-4400 RMS)
from quiet speech, but Silero classifies the same audio reliably: ~0.01 on
noise and >0.8 on speech even at a negative SNR.
"""

import logging

import numpy as np

log = logging.getLogger(__name__)

CHUNK = 512  # 32 ms at 16 kHz
CONTEXT = 64
# The SIP/PulseAudio path adds isolated railed samples (~32124) to every
# frame; zero them so the click cannot bias the classifier.
HOT_SAMPLE = 30000 / 32768
_UNUSABLE = False


class SileroVAD:
    """Stateful 8 kHz VAD: feed 20 ms PCM frames, get speech probabilities."""

    def __init__(self):
        from faster_whisper.vad import get_vad_model

        self.model = get_vad_model()
        self.h = np.zeros((1, 1, 128), dtype=np.float32)
        self.c = np.zeros((1, 1, 128), dtype=np.float32)
        self.context = np.zeros((1, CONTEXT), dtype=np.float32)
        self.pending = np.empty(0, dtype=np.float32)

    def feed(self, frame):
        samples = np.frombuffer(frame, dtype="<i2").astype(np.float32) / 32768.0
        samples[np.abs(samples) >= HOT_SAMPLE] = 0.0
        # 8 kHz -> 16 kHz; the model works on 512-sample windows.
        self.pending = np.concatenate((self.pending, np.repeat(samples, 2)))
        probabilities = []
        while len(self.pending) >= CHUNK:
            chunk = self.pending[:CHUNK]
            self.pending = self.pending[CHUNK:]
            audio = np.concatenate((self.context, chunk.reshape(1, -1)), axis=1)
            probability, self.h, self.c = self.model.session.run(
                None, {"input": audio, "h": self.h, "c": self.c})
            self.context = chunk[-CONTEXT:].reshape(1, -1)
            probabilities.append(float(np.asarray(probability).ravel()[0]))
        return probabilities


def load_vad():
    """Return a VAD stream, or None when the optional model is unavailable."""
    global _UNUSABLE
    if _UNUSABLE:
        return None
    try:
        return SileroVAD()
    except Exception as error:  # noqa: BLE001 - fall back to the RMS gate
        _UNUSABLE = True
        log.warning("Silero VAD unavailable (%s); using RMS endpoint", type(error).__name__)
        return None
