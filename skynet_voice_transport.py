"""Transport an Asterisk AudioSocket call."""

import asyncio
import io
import logging
import math
import struct
import time
import wave
from collections import deque
from uuid import UUID as CallUUID

from skynet_voice_audio import decode_wav


SAMPLE_RATE = 8000
FRAME_SECONDS = 0.020
FRAME_BYTES = 320
END_OF_TURN_FRAMES = 60
SILENCE = bytes(FRAME_BYTES)
PCM = 0x10
END = 0x00
UUID = 0x01
DTMF = 0x03
HEADER = struct.Struct("!BH")
log = logging.getLogger(__name__)


async def read_frame(reader):
    kind, length = HEADER.unpack(await reader.readexactly(HEADER.size))
    if length > 4096:
        raise ValueError("AudioSocket frame too large")
    return kind, await reader.readexactly(length)


def wave_input(pcm):
    stream = io.BytesIO()
    with wave.open(stream, "wb") as recording:
        recording.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
        recording.writeframes(pcm)
    return stream.getvalue()


def speak_pcm(speech, text, voice="windows"):
    import numpy as np

    wav = speech.speak(text, "" if voice == "windows" else voice)
    samples = decode_wav(wav, sample_rate=SAMPLE_RATE)
    return np.rint(samples.clip(-1, 1) * 32767).astype("<i2").tobytes()


class Utterance:
    """End each turn at a pause, with bounded leading silence and duration."""

    def __init__(self, done, on_speech=None, *, wait_for_playback=False, idle_seconds=8,
                 turn_end_frames=END_OF_TURN_FRAMES):
        self.done = done
        self.on_speech = on_speech
        self.wait_for_playback = wait_for_playback
        self.wait_limit = idle_seconds / FRAME_SECONDS
        self.turn_end_frames = turn_end_frames
        self.voiced_frames = 0
        self.lead = deque(maxlen=10)
        self.recording = bytearray()
        self.trailing = 0
        self.waiting = 0
        self.pending = bytearray()
        self.last_media_at = None

    def feed(self, payload):
        self.last_media_at = time.monotonic()
        self.pending.extend(payload)
        while len(self.pending) >= FRAME_BYTES and not self.done.done():
            frame = self.pending[:FRAME_BYTES]
            del self.pending[:FRAME_BYTES]
            self.feed_frame(frame)

    def trailing_silence_elapsed(self, now):
        if not self.recording or self.last_media_at is None:
            return False
        return now - self.last_media_at >= (self.turn_end_frames - self.trailing) * FRAME_SECONDS

    def feed_frame(self, frame):
        samples = struct.unpack("<160h", frame)
        voiced = math.sqrt(sum(sample * sample for sample in samples) / len(samples)) >= 300
        if not self.recording:
            self.voiced_frames = self.voiced_frames + 1 if voiced else 0
            if self.voiced_frames < 3:
                self.lead.append(frame)
                self.waiting += 1
                if not self.wait_for_playback and self.waiting >= self.wait_limit:
                    self.finish()
                return
            if self.on_speech is not None:
                callback, self.on_speech = self.on_speech, None
                callback()
            self.recording.extend(b"".join(self.lead))
            self.lead.clear()
        self.recording.extend(frame)
        self.trailing = 0 if voiced else self.trailing + 1
        if self.trailing >= self.turn_end_frames or len(self.recording) >= 16 * SAMPLE_RATE * 2:
            self.finish()

    def finish(self):
        if not self.done.done():
            self.done.set_result(bytes(self.recording))


class PhoneCall:
    def __init__(self, reader, writer, reception, speech, voice, handoff):
        self.reader = reader
        self.writer = writer
        self.reception = reception
        self.speech = speech
        self.voice = voice
        self.handoff = handoff
        self.session = None
        self.utterance = None
        self.output = memoryview(b"")
        self.played = asyncio.Event()

    async def receive(self):
        while True:
            kind, payload = await read_frame(self.reader)
            if kind == END and not payload:
                return
            if kind == DTMF and len(payload) == 1:
                continue
            if kind != PCM or not payload or len(payload) % 2:
                raise ValueError("Unexpected AudioSocket frame")
            if self.utterance is not None:
                self.utterance.feed(payload)

    async def transmit(self):
        loop = asyncio.get_running_loop()
        deadline = loop.time()
        while True:
            # Asterisk also needs incoming media while Whisper or Windows is working.
            if self.output:
                frame = bytes(self.output[:FRAME_BYTES]).ljust(FRAME_BYTES, b"\0")
                self.output = self.output[FRAME_BYTES:]
            else:
                frame = SILENCE
                self.played.set()
            self.writer.write(HEADER.pack(PCM, len(frame)) + frame)
            await asyncio.wait_for(self.writer.drain(), timeout=2)
            deadline = max(deadline + FRAME_SECONDS, loop.time())
            await asyncio.sleep(max(0, deadline - loop.time()))

    async def say(self, text):
        tts_started = time.perf_counter()
        audio = await asyncio.to_thread(speak_pcm, self.speech, text, self.voice)
        log.warning("TTS: %.2fs; audio: %.2fs",
                    time.perf_counter() - tts_started,
                    len(audio) / (SAMPLE_RATE * 2))
        self.played.clear()
        self.output = memoryview(audio)
        await self.played.wait()

    async def listen(self):
        done = asyncio.get_running_loop().create_future()
        self.utterance = Utterance(done)
        try:
            return await asyncio.wait_for(asyncio.shield(done), timeout=24)
        except TimeoutError:
            self.utterance.finish()
            return done.result()
        finally:
            self.utterance = None

    async def dialog(self):
        raise NotImplementedError

    async def run(self, active_calls):
        tasks = []
        call_id = None
        try:
            kind, body = await asyncio.wait_for(read_frame(self.reader), timeout=3)
            if kind != UUID or len(body) != 16 or body in active_calls or len(active_calls) >= 8:
                return
            call_id = body
            active_calls.add(call_id)
            tasks = [asyncio.create_task(worker()) for worker in (self.receive, self.transmit)]
            self.session = await asyncio.to_thread(self.reception.open_session, str(CallUUID(bytes=body)))
            if self.session is None:
                return
            tasks.append(asyncio.create_task(self.dialog()))
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
        except (ConnectionError, asyncio.IncompleteReadError, TimeoutError, ValueError):
            pass
        except Exception as error:
            log.error("Сбой обработки звонка (%s)", type(error).__name__)
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            try:
                self.writer.write(HEADER.pack(END, 0))
                await asyncio.wait_for(self.writer.drain(), timeout=1)
            except (ConnectionError, TimeoutError):
                pass
            finally:
                try:
                    if self.session is not None:
                        await asyncio.to_thread(self.reception.close_session, self.session)
                finally:
                    if call_id is not None:
                        active_calls.discard(call_id)
                    self.writer.close()


async def serve_phone(host, port, reception, speech, *, voice="windows", handoff=False,
                      call_type=PhoneCall):
    active_calls = set()

    async def handle(reader, writer):
        await call_type(reader, writer, reception, speech, voice, handoff).run(active_calls)

    return await asyncio.start_server(handle, host, port)
