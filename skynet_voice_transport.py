"""Transport an Asterisk AudioSocket call."""

import asyncio
import io
import logging
import math
import os
import struct
import time
import wave
from collections import deque
from uuid import UUID as CallUUID

from skynet_voice_audio import decode_wav
from skynet_voice_vad import load_vad


SAMPLE_RATE = 8000
FRAME_SECONDS = 0.020
FRAME_BYTES = 320


def frames_for_ms(name, default_ms):
    """Read a pause length from the environment without changing test defaults."""
    try:
        milliseconds = int(os.getenv(name, str(default_ms)))
    except ValueError:
        milliseconds = default_ms
    return max(1, round(milliseconds / 1000 / FRAME_SECONDS))


END_OF_TURN_FRAMES = frames_for_ms("SKYNET_END_OF_TURN_MS", 1200)
# Frame RMS (int16) above which a frame counts as voice. The old fixed 300 was
# below this room's idle noise (~2200 RMS at 60% mic gain), so the agent never
# saw a pause and every turn ran into the 16 s safety cap.
SPEECH_RMS = float(os.getenv("SKYNET_SPEECH_RMS", "3500"))
# A pause is confirmed from the median level of the last ~0.4 s, not from
# consecutive quiet frames: line noise hovers around the gate, so a single
# noisy frame used to reset the old counter and every turn hit the cap.
ENDPOINT_FRAMES = frames_for_ms("SKYNET_ENDPOINT_MS", 400)
ENDPOINT_CONFIRM = frames_for_ms("SKYNET_ENDPOINT_CONFIRM_MS", 100)
# Silero VAD classifies this room's line noise (~0.01) far below quiet speech
# (>0.5 even at a negative SNR), so it drives start/end whenever it loads.
# The RMS gate above stays as the fallback.
VAD_ENABLED = os.getenv("SKYNET_VAD", "1").lower() not in {"0", "off", "false", "no"}
VAD_START = float(os.getenv("SKYNET_VAD_START", "0.5"))
VAD_END = float(os.getenv("SKYNET_VAD_END", "0.35"))
# Interrupting our own prompt: an echo of the speakers or a click must not cut
# it, so barge-in needs sustained, confident speech.
BARGEIN_VAD = float(os.getenv("SKYNET_BARGEIN_VAD", "0.7"))
BARGEIN_FRAMES = frames_for_ms("SKYNET_BARGEIN_MIN_MS", 350)
# Safety cap; the demo asks for one short thought per turn, so 8 s is plenty
# and a missed pause costs 8 s instead of 16 s.
MAX_UTTERANCE_FRAMES = frames_for_ms("SKYNET_MAX_UTTERANCE_MS", 8000)
MAX_UTTERANCE_SECONDS = MAX_UTTERANCE_FRAMES * FRAME_SECONDS
# The SIP/PulseAudio path injects isolated full-scale samples (peak 32124 in
# every capture, ~2 per 20 ms frame). Plain RMS counts them as loud speech, so
# a pause never registers. Ignore those samples when measuring the level.
HOT_SAMPLE = 30000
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
                 turn_end_frames=END_OF_TURN_FRAMES, endpoint_frames=ENDPOINT_FRAMES,
                 vad=None, armed=True):
        self.done = done
        self.on_speech = on_speech
        self.wait_for_playback = wait_for_playback
        self.armed = armed
        self.preroll = deque(maxlen=25)
        self.wait_limit = idle_seconds / FRAME_SECONDS
        self.turn_end_frames = turn_end_frames
        self.endpoint_frames = endpoint_frames
        self.voiced_frames = 0
        self.lead = deque(maxlen=max(10, BARGEIN_FRAMES + 5))
        self.recording = bytearray()
        self.trailing = 0
        self.waiting = 0
        self.pending = bytearray()
        self.last_media_at = None
        self.noise = 0.0
        self.gate = SPEECH_RMS
        self.levels = deque(maxlen=MAX_UTTERANCE_FRAMES + 400)
        self.recent = deque(maxlen=ENDPOINT_FRAMES)
        self.speech_ref = 0.0
        self.quiet_frames = 0
        self.vad = vad if vad is not None or not VAD_ENABLED else load_vad()
        self.probability = 0.0
        self.probabilities = deque(maxlen=MAX_UTTERANCE_FRAMES)

    def feed(self, payload):
        self.last_media_at = time.monotonic()
        self.pending.extend(payload)
        while len(self.pending) >= FRAME_BYTES and not self.done.done():
            frame = self.pending[:FRAME_BYTES]
            del self.pending[:FRAME_BYTES]
            self.feed_frame(frame)

    def arm(self):
        """Start listening; keep the buffered tail as leading audio."""
        self.armed = True
        if self.preroll:
            self.lead.extend(self.preroll)
            self.preroll.clear()

    def trailing_silence_elapsed(self, now):
        if not self.recording or self.last_media_at is None:
            return False
        return now - self.last_media_at >= (self.turn_end_frames - self.trailing) * FRAME_SECONDS

    def feed_frame(self, frame):
        if not self.armed:
            # Keep the post-TTS tail window instead of dropping it: a caller who
            # answers immediately would otherwise lose the start of the word.
            self.preroll.append(frame)
            return
        samples = struct.unpack("<160h", frame)
        clean = [sample for sample in samples if -HOT_SAMPLE < sample < HOT_SAMPLE]
        railed = len(samples) - len(clean) >= len(samples) // 2
        if railed:
            level = 0.0
        else:
            level = math.sqrt(sum(sample * sample for sample in clean) / len(clean))
        self.levels.append(int(level))
        if not self.recording and not railed and level < self.gate:
            self.noise = self.noise * 0.95 + level * 0.05
            self.gate = max(SPEECH_RMS, self.noise * 1.5)
        if self.vad is not None:
            try:
                fresh = self.vad.feed(frame)
            except Exception as error:  # noqa: BLE001 - keep the call alive
                log.warning("VAD disabled (%s); using RMS endpoint", type(error).__name__)
                self.vad = None
            else:
                if fresh:
                    self.probability = max(fresh)
                    self.probabilities.append(self.probability)
        if self.vad is not None:
            voiced = self.probability >= VAD_START
        else:
            voiced = not railed and level >= self.gate
        if not self.recording:
            if self.wait_for_playback:
                # Our prompt is still playing; require sustained speech so the
                # speakers' echo does not interrupt it.
                strong = voiced if self.vad is None else voiced and self.probability >= BARGEIN_VAD
                self.voiced_frames = self.voiced_frames + 1 if strong else 0
                start_frames = BARGEIN_FRAMES
            else:
                self.voiced_frames = self.voiced_frames + 1 if voiced else 0
                start_frames = 3
            if self.voiced_frames < start_frames:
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
        if voiced:
            self.speech_ref = min(max(self.speech_ref, level), 2 * SPEECH_RMS)
        self.recent.append(level)
        self.trailing = 0 if voiced else self.trailing + 1
        if self.vad is not None:
            self.quiet_frames = self.quiet_frames + 1 if self.probability < VAD_END else 0
            paused = self.quiet_frames >= self.endpoint_frames
        else:
            median = sorted(self.recent)[len(self.recent) // 2]
            quiet = (len(self.recent) == ENDPOINT_FRAMES
                     and median < max(SPEECH_RMS, 0.6 * self.speech_ref))
            self.quiet_frames = 0 if voiced or not quiet else self.quiet_frames + 1
            extra_pause = max(0, self.endpoint_frames - ENDPOINT_FRAMES)
            paused = self.quiet_frames >= ENDPOINT_CONFIRM + extra_pause
        if (paused
                or self.trailing >= self.turn_end_frames
                or len(self.recording) >= MAX_UTTERANCE_FRAMES * FRAME_BYTES):
            self.finish()

    def finish(self):
        if not self.done.done():
            levels = sorted(self.levels)
            def percentile(share):
                return levels[min(len(levels) - 1, int(share * len(levels)))] if levels else 0
            probabilities = sorted(self.probabilities)
            probability = (f" prob10=%.2f prob50=%.2f" % (
                probabilities[int(0.10 * len(probabilities))],
                probabilities[int(0.50 * len(probabilities))])) if probabilities else ""
            log.warning("VAD: mode=%s noise=%d gate=%d audio=%.2fs p10=%d p50=%d p90=%d%s",
                        "silero" if self.vad is not None else "rms",
                        int(self.noise), int(self.gate), len(self.recording) / (SAMPLE_RATE * 2),
                        percentile(0.10), percentile(0.50), percentile(0.90), probability)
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
