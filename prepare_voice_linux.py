"""Download upstream model files once and generate synthetic PBX announcements."""
import hashlib
import os
import shutil
from pathlib import Path
from urllib.request import urlopen

from faster_whisper import WhisperModel
from skynet_voice_audio import DEFAULT_SILERO_VOICE, LocalSpeech, SILERO_SHA256
from skynet_voice_prosody import TRANSFER_NOTICE, SkyNetSpeech
from skynet_voice_transport import speak_pcm, wave_input


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    model = Path(os.environ['SKYNET_SILERO_MODEL'])
    model.parent.mkdir(parents=True, exist_ok=True)
    if not model.exists() or digest(model) != SILERO_SHA256:
        part = model.with_suffix('.part')
        try:
            with urlopen('https://models.silero.ai/models/tts/ru/v5_6_ru.pt?download=1', timeout=120) as src, part.open('wb') as dst:
                shutil.copyfileobj(src, dst)
            if digest(part) != SILERO_SHA256:
                raise RuntimeError('Silero checksum mismatch; model rejected')
            part.replace(model)
        finally:
            part.unlink(missing_ok=True)
    print('Silero checksum OK', flush=True)
    WhisperModel('small', device='cpu', compute_type='int8')
    print('Whisper model cached', flush=True)
    speech = LocalSpeech()
    speech.load_transcriber()
    speech = SkyNetSpeech(speech, DEFAULT_SILERO_VOICE)
    run = Path('/runtime/voice-linux')
    for name, phrase in [('handoff.wav', 'Это тестовая линия оператора. Звонок дошёл.'), ('transfer.wav', TRANSFER_NOTICE)]:
        path = run / name
        tmp = path.with_suffix('.tmp')
        tmp.write_bytes(wave_input(speak_pcm(speech, phrase, DEFAULT_SILERO_VOICE)))
        tmp.replace(path)
    sample = wave_input(speak_pcm(speech, 'Не прошёл платёж', DEFAULT_SILERO_VOICE))
    text = speech.transcribe(sample)
    print('TTS -> STT synthetic probe:', text, flush=True)
    if not text.strip():
        raise RuntimeError('Empty STT response')
    print('Models ready; inspect the recognized text before proceeding.', flush=True)


if __name__ == '__main__':
    main()
