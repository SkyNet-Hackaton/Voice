"""Optional ElevenLabs synthesis for the local SkyNet demo."""
import io
import json
import logging
import os
import re
import wave
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener


def openrouter_tts_payload(text, model, voice):
    payload = {'input':text, 'model':model, 'response_format':'mp3'}
    if voice:
        payload['voice'] = voice
    if model.startswith('elevenlabs/'):
        payload['provider'] = {'options':{'elevenlabs':{
            'language_code':'ru', 'seed':1729, 'output_format':'mp3_22050_32',
            'voice_settings':{
                'stability':0.74, 'similarity_boost':0.75, 'style':0,
                'use_speaker_boost':False, 'speed':1.05,
            },
        }}}
    return payload


class ElevenLabsSpeech:
    def __init__(self, local, key, voice_id):
        self.local = local
        self.key = key
        self.url = f'https://api.elevenlabs.io/v1/text-to-speech/{voice_id}?output_format=pcm_16000'
        self.opener = build_opener(ProxyHandler({}))
        self.openrouter_voice = None

    @classmethod
    def from_runtime(cls, local):
        if os.getenv('SKYNET_TTS_PROVIDER') == 'openrouter':
            key = os.getenv('OPENROUTER_API_KEY', '')
            if not key:
                return local
            speech = cls(local, key, '')
            speech.url = 'https://openrouter.ai/api/v1/audio/speech'
            speech.openrouter_voice = os.getenv('OPENROUTER_TTS_VOICE') or 'sarah'
            return speech
        key = os.getenv('ELEVENLABS_API_KEY', '')
        voice_id = os.getenv('ELEVENLABS_VOICE_ID', '')
        if key and re.fullmatch(r'[A-Za-z0-9_-]{1,80}', voice_id):
            return cls(local, key, voice_id)
        return local

    def transcribe(self, *args, **kwargs):
        return self.local.transcribe(*args, **kwargs)

    def speak(self, text, voice):
        payload = {
            'text': text,
            'model_id': 'eleven_flash_v2_5',
            'language_code': 'ru',
        }
        if self.openrouter_voice:
            payload = openrouter_tts_payload(text, 'elevenlabs/eleven-flash-v2.5', self.openrouter_voice)
        request = Request(self.url, data=json.dumps(payload).encode(),
                          headers={'Content-Type':'application/json'})
        if self.openrouter_voice:
            request.add_unredirected_header('Authorization', f'Bearer {self.key}')
        else:
            request.add_unredirected_header('xi-api-key', self.key)
        try:
            limit = 2_000_000
            with self.opener.open(request, timeout=3) as response:
                pcm = response.read(limit + 1)
            if not pcm or len(pcm) > limit:
                raise ValueError('Invalid PCM audio size')
            if self.openrouter_voice:
                pcm = self._decode_mp3(pcm)
            if not pcm or len(pcm) % 2:
                raise ValueError('Invalid PCM audio size')
            data = io.BytesIO()
            with wave.open(data, 'wb') as audio:
                audio.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
                audio.writeframes(pcm)
            return data.getvalue()
        except (URLError, OSError, ValueError):
            logging.getLogger(__name__).warning('ElevenLabs unavailable; using local Silero')
            return self.local.speak(text, voice)

    @staticmethod
    def _decode_mp3(data):
        import av
        from itertools import chain

        resampler = av.AudioResampler(format='s16', layout='mono', rate=16000)
        with av.open(io.BytesIO(data), format='mp3') as container:
            return b''.join(frame.to_ndarray().astype('<i2', copy=False).tobytes()
                            for source in chain(container.decode(audio=0), (None,))
                            for frame in resampler.resample(source))
