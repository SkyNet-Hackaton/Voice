"""Voice transport for the team Core's /v1/voice/events API."""

import argparse
import asyncio
import hmac
import ipaddress
import json
import logging
import math
import os
import re
import threading
import time
from array import array
from dataclasses import dataclass
from difflib import SequenceMatcher
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener
from uuid import UUID, uuid4

from skynet_voice_audio import DEFAULT_SILERO_VOICE, LocalSpeech, SpeakerError
from skynet_voice_dialogue import (FREQUENT_PHONE_LINES, ROUTER_ADVICE, confirmation_verdict, help_result_text,
                                   is_wait_request, speech_words, spoken_reply, troubleshoot_result_text,
                                   troubleshooting_reply)
from skynet_voice_prosody import SkyNetSpeech
from skynet_voice_transport import (END_OF_TURN_FRAMES, ENDPOINT_FRAMES, MAX_UTTERANCE_SECONDS, VAD_ENABLED,
                                    PhoneCall, Utterance, frames_for_ms, serve_phone, wave_input)
from skynet_voice_vad import load_vad


LOG = logging.getLogger(__name__)
DEPARTMENTS = frozenset({"support", "billing", "sales", "business", "general"})
ACTIONS = frozenset({"listen", "stop_tts", "handoff_ready", "end"})
OPEN_QUESTION_STATES = frozenset({"identify_intent", "collect", "choose_priority", "troubleshoot"})
OPEN_QUESTION_END_FRAMES = frames_for_ms("SKYNET_OPEN_QUESTION_END_MS", 1200)
# Leave room between clauses while collecting facts. Confirmation stays quick.
OPEN_QUESTION_ENDPOINT_FRAMES = max(ENDPOINT_FRAMES, frames_for_ms("SKYNET_OPEN_QUESTION_ENDPOINT_MS", 1000))


def _same_spoken_word(left, right):
    if left == right:
        return True
    if min(len(left), len(right)) < 5:
        return False
    stem = 0
    for a, b in zip(left, right):
        if a != b:
            break
        stem += 1
    if stem >= 5:
        return True
    return SequenceMatcher(None, left, right).ratio() >= 0.7


def repeated_prompt(text, prompt):
    """Detect an utterance that is just a fragment of our own prompt.

    Barge-in without echo cancellation means the microphone hears the
    assistant. The fragment is often short and mangled by STT ("отключайтесь"
    for "отключитесь"), so compare word stems, not exact strings.
    """
    words = re.findall(r"[\w]+", speech_words(text))
    spoken = re.findall(r"[\w]+", speech_words(prompt))
    if not words or len(words) > len(spoken):
        return False
    # A genuine "да"/"нет" can coincide with a word in the prompt; only long
    # single words are distinctive enough to call echo.
    if len(words) == 1 and len(words[0]) < 6:
        return False
    return any(all(_same_spoken_word(word, spoken[start + offset]) for offset, word in enumerate(words))
               for start in range(len(spoken) - len(words) + 1))
PRIVATE_NETWORKS = tuple(map(ipaddress.ip_network, (
    "127.0.0.0/8", "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "::1/128", "fc00::/7",
)))


class CoreUnavailable(Exception):
    pass


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


@dataclass(frozen=True)
class Reply:
    action: str
    text: str
    department: str = ""
    request_id: str = ""
    confirmation_id: str | None = None
    state: str = ""

    @classmethod
    def from_payload(cls, payload, call_id):
        if (not isinstance(payload, dict) or payload.get("call_id") != call_id
                or not isinstance(payload.get("action"), str)
                or payload["action"] not in ACTIONS or not isinstance(payload.get("text"), str)):
            raise CoreUnavailable("Invalid Core response")
        action, text = payload["action"], payload["text"]
        state = payload.get("state")
        state = state if isinstance(state, str) else ""
        if action != "handoff_ready":
            confirmation_id = payload.get("confirmation_id")
            if action == "listen" and isinstance(confirmation_id, str) and confirmation_id:
                return cls(action, text, confirmation_id=confirmation_id, state=state)
            return cls(action, text, state=state)
        department, request_id = payload.get("department"), payload.get("request_id")
        if (not isinstance(department, str) or department not in DEPARTMENTS
                or not isinstance(request_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", request_id)):
            raise CoreUnavailable("Invalid Core handoff")
        return cls(action, text, department, request_id, state=state)


class CoreClient:
    def __init__(self, base_url, token="", timeout=7):
        url = urlsplit(base_url)
        host = ipaddress.ip_address("127.0.0.1" if url.hostname == "localhost" else url.hostname)
        if (url.scheme not in {"http", "https"} or url.username or url.password
                or url.path not in {"", "/"} or url.query or url.fragment
                or not any(host in network for network in PRIVATE_NETWORKS)):
            raise ValueError("Core URL must point to a loopback or private address")
        self.url = base_url.rstrip("/") + "/v1/voice/events"
        self.timeout = timeout
        self.headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if token:
            self.headers["Authorization"] = f"Bearer {token}"

    def send(self, call_id, event_type, **fields):
        event = {"event_id": str(uuid4()), "call_id": call_id, "type": event_type, **fields}
        body = json.dumps(event, ensure_ascii=False).encode("utf-8")
        opener = build_opener(ProxyHandler({}), NoRedirect())
        for attempt in range(2):
            try:
                request = Request(self.url, body, self.headers, method="POST")
                with opener.open(request, timeout=self.timeout) as response:
                    return Reply.from_payload(json.loads(response.read(65536)), call_id)
            except HTTPError as error:
                status = error.code
                error.close()
                if status not in {429, 500, 502, 503, 504} or attempt:
                    raise CoreUnavailable(f"Core HTTP {status}") from None
            except (URLError, ConnectionError, TimeoutError) as error:
                if attempt:
                    raise CoreUnavailable(type(error).__name__) from None
            except (UnicodeError, ValueError):
                raise CoreUnavailable("Invalid Core response") from None
            time.sleep(0.15)


class VoiceSession:
    def __init__(self, core, call_id):
        self.core = core
        self.call_id = call_id
        self.lock = threading.Lock()
        self.state = "new"
        self.handoff = None
        self.announced = False
        self.retry_reply = None
        self.started = False
        self.finished_at = None

    def begin(self):
        with self.lock:
            if self.state == "retry":
                reply, self.retry_reply = self.retry_reply, None
                self.state = "dialog"
                return reply
            if self.state != "new":
                raise CoreUnavailable("Invalid AudioSocket reuse")
            self.started = True
            reply = self.core.send(self.call_id, "call.started")
            self.state = "dialog"
            return reply

    def turn(self, event, **fields):
        with self.lock:
            if self.state != "dialog":
                raise CoreUnavailable("Call is no longer in dialog")
            return self.core.send(self.call_id, event, **fields)

    def media_result(self, reply):
        with self.lock:
            if self.state != "dialog":
                return
            if reply.action == "handoff_ready":
                self.handoff = reply
                self.announced = False
                self.state = "handoff"
            elif reply.action == "end":
                self.state = "end"

    def mark_announced(self):
        with self.lock:
            self.announced = True

    def route(self):
        state = self.state
        if state == "handoff":
            return f"{self.handoff.department}|{self.handoff.request_id}|{int(self.announced)}"
        if state == "retry":
            return "retry|"
        return "end|" if state in {"end", "connected"} else "fallback|"

    def handoff_result(self, connected, request_id):
        with self.lock:
            if self.handoff is None or request_id != self.handoff.request_id:
                return False
            if self.state == ("connected" if connected else "retry"):
                return True
            if self.state != "handoff":
                return False
            event = "handoff.connected" if connected else "handoff.failed"
            reply = self.core.send(self.call_id, event, request_id=request_id)
            self.state = "connected" if connected else "retry"
            self.retry_reply = None if connected else reply
            return True

    def finish(self, *, media_only=False):
        with self.lock:
            if self.finished_at is not None or (media_only and self.state in {"handoff", "retry", "connected"}):
                return
            if self.state not in {"end", "connected"}:
                self.state = "fallback"
            if self.started:
                try:
                    self.core.send(self.call_id, "call.ended")
                except CoreUnavailable as error:
                    LOG.warning("Core не принял завершение звонка (%s)", error)
            self.finished_at = time.monotonic()


class VoiceGateway:
    def __init__(self, core):
        self.core = core
        self.sessions = {}
        self.lock = threading.Lock()

    def open_session(self, call_id):
        now = time.monotonic()
        with self.lock:
            for key, session in list(self.sessions.items()):
                if session.finished_at is not None and now - session.finished_at > 120:
                    del self.sessions[key]
            if call_id not in self.sessions:
                self.sessions[call_id] = VoiceSession(self.core, call_id)
            return self.sessions[call_id]

    def lookup(self, call_id):
        with self.lock:
            return self.sessions.get(call_id)

    def close_session(self, session):
        session.finish(media_only=True)


class CorePhoneCall(PhoneCall):
    async def prompt_and_capture(self, text, *, idle_seconds=8, turn_end_frames=END_OF_TURN_FRAMES,
                                 endpoint_frames=ENDPOINT_FRAMES):
        loop = asyncio.get_running_loop()
        captured = loop.create_future()
        interrupted = asyncio.Event()

        def stop_playback():
            if playback is not None and not playback.done():
                self.output = memoryview(b"")
                playback.cancel()
                interrupted.set()

        playback = asyncio.create_task(self.say(text)) if text else None

        # Optional half-duplex mode for local SIP rehearsals.
        guarded = os.getenv("SKYNET_VOICE_HALF_DUPLEX", "0") == "1"
        if guarded and playback is not None:
            await playback
            playback = None

        self.utterance = Utterance(captured, on_speech=stop_playback, wait_for_playback=playback is not None,
                                   idle_seconds=idle_seconds, turn_end_frames=turn_end_frames,
                                   endpoint_frames=endpoint_frames, armed=not guarded)
        if guarded:
            # Baresip keeps playing for a moment after the last frame is
            # written. Buffer that window instead of discarding it, so a caller
            # who answers immediately does not lose the start of the word.
            try:
                guard_ms = int(os.getenv("SKYNET_LISTEN_GUARD_MS", "200"))
            except ValueError:
                guard_ms = 200
            if guard_ms > 0:
                await asyncio.sleep(guard_ms / 1000)
            self.utterance.arm()
            LOG.warning("TTS finished; listening for client")
        try:
            if playback is not None:
                await asyncio.gather(playback, return_exceptions=True)
                self.utterance.wait_for_playback = False
                self.utterance.waiting = 0
                if interrupted.is_set():
                    LOG.warning("BARGE-IN: prompt cut by speech (echo check below)")
                    await asyncio.to_thread(self.session.turn, "speech.interrupted")
                else:
                    playback.result()
            started_at = time.monotonic()
            while not captured.done():
                done, _ = await asyncio.wait((captured,), timeout=0.1)
                if done:
                    break
                now = time.monotonic()
                limit = idle_seconds + (MAX_UTTERANCE_SECONDS if self.utterance.recording else 0)
                if now - started_at >= limit or self.utterance.trailing_silence_elapsed(now):
                    self.utterance.finish()
            return captured.result(), interrupted.is_set()
        finally:
            self.utterance = None

    async def dialog(self):
        try:
            reply = await asyncio.to_thread(self.session.begin)
            missed = 0
            hold_requested = False
            hold_used = False
            quiet_retry = None
            last_prompt = ""
            reask_prompt = None
            reask_for = None
            reask_used = 0
            troubleshooting_failed = False
            troubleshooting_worked = False
            for _ in range(24):
                if reply.action in {"end", "handoff_ready"}:
                    await asyncio.to_thread(self.session.media_result, reply)
                    if reply.text or reply.action == "handoff_ready":
                        closing = "Отлично, связь вернулась. Спасибо, что позвонили." if troubleshooting_worked and reply.action == "end" else spoken_reply(reply)
                        await self.say(closing)
                        if reply.action == "handoff_ready":
                            self.session.mark_announced()
                    return
                prompt = spoken_reply(reply, troubleshooting_failed=troubleshooting_failed) if reply.action == "listen" else ""
                confirm_prompt = spoken_reply(reply) if reply.confirmation_id else ""
                if reply.confirmation_id != reask_for:
                    reask_for = reply.confirmation_id
                    reask_used = 0
                if reask_prompt:
                    prompt = reask_prompt
                    reask_prompt = None
                if reply.state == "troubleshoot":
                    idle = 120 if "роутер" in reply.text.casefold() else 60
                else:
                    idle = 120 if troubleshooting_reply(reply) and reply.text.startswith(ROUTER_ADVICE) else 8
                if missed:
                    prompt, idle = "Не расслышала. Повторите, пожалуйста.", 8
                if hold_requested:
                    prompt, idle = "Конечно, я подожду.", max(idle, 60)
                    hold_requested = False
                if quiet_retry is not None:
                    prompt, idle = "", quiet_retry
                elif prompt:
                    last_prompt = prompt
                open_question = reply.state in OPEN_QUESTION_STATES
                pcm, interrupted = await self.prompt_and_capture(
                    prompt, idle_seconds=idle,
                    turn_end_frames=OPEN_QUESTION_END_FRAMES if open_question else END_OF_TURN_FRAMES,
                    endpoint_frames=OPEN_QUESTION_ENDPOINT_FRAMES if open_question else ENDPOINT_FRAMES,
                )
                text = ""
                if pcm:
                    samples = array("h")
                    samples.frombytes(pcm)
                    peak = max((abs(value) for value in samples), default=0)
                    rms = int(math.sqrt(sum(value * value for value in samples) / len(samples))) if samples else 0
                    hot = sum(1 for value in samples if abs(value) >= 30000)
                    LOG.warning("AUDIO: %.2fs rms=%d peak=%d hot=%d", len(pcm) / (8000 * 2), rms, peak, hot)
                    try:
                        stt_started = time.perf_counter()
                        text = (await asyncio.to_thread(self.speech.transcribe, wave_input(pcm),
                                                        allow_empty=True)).strip()
                        LOG.warning("STT: %.2fs words=%d", time.perf_counter() - stt_started, len(text.split()))
                    except SpeakerError:
                        pass
                if text and interrupted and repeated_prompt(text, last_prompt):
                    text = ""
                if not text and pcm and quiet_retry is None:
                    if reply.confirmation_id and reask_used < 3:
                        # The caller did answer, but STT returned nothing:
                        # usually the prompt's own tail covered the short word.
                        # Re-state the summary instead of a silent window.
                        reask_used += 1
                        hint = "" if reask_used == 1 else "Не расслышала. "
                        reask_prompt = hint + (confirm_prompt or "Передать это обращение специалисту?")
                        LOG.warning("CONFIRM: empty transcript; re-asking locally (%d)", reask_used)
                        continue
                    # Echo or a click can look like speech at the end of playback.
                    # Grant a fresh listen window before issuing a spoken reminder.
                    quiet_retry = idle
                    if interrupted and reply.confirmation_id:
                        reply = Reply("listen", "", state="collect")
                    continue
                quiet_retry = None
                if text:
                    missed = 0
                    troubleshooting_failed = troubleshooting_worked = False
                    if reply.confirmation_id and not interrupted:
                        verdict = confirmation_verdict(text)
                        if verdict == "reask" and reask_used < 3:
                            # "done." / "yes" / echo fragments instead of a
                            # clean «Да», or an explicit "повторите": re-state
                            # the summary here. Core cannot re-tell it and would
                            # fall back to "что изменить".
                            reask_used += 1
                            hint = "" if reask_used == 1 else "Не расслышала. "
                            reask_prompt = hint + (confirm_prompt or "Передать это обращение специалисту?")
                            LOG.warning("CONFIRM: %r -> reask (%d)", text, reask_used)
                            continue
                        if verdict == "consent":
                            text = "Да"
                    elif reply.state == "answer_followup":
                        if not hold_used and is_wait_request(text):
                            hold_requested = hold_used = True
                            continue
                        text = help_result_text(text)
                        if troubleshooting_reply(reply):
                            troubleshooting_failed = speech_words(text) == "нет"
                            troubleshooting_worked = speech_words(text) == "да"
                    elif reply.state == "troubleshoot":
                        if not hold_used and is_wait_request(text):
                            hold_requested = hold_used = True
                            continue
                        text = troubleshoot_result_text(text)
                        troubleshooting_worked = speech_words(text) == "да"
                    core_started = time.perf_counter()
                    reply = await asyncio.to_thread(self.session.turn, "speech.final", text=text[:4000])
                    LOG.warning("CORE: %.2fs state=%s action=%s", time.perf_counter() - core_started, reply.state, reply.action)
                    hold_used = False
                else:
                    missed += 1
                    if missed >= 2:
                        await asyncio.to_thread(self.session.media_result, Reply("end", ""))
                        await self.say("Я вас не слышу. Если вопрос остался, позвоните ещё раз.")
                        return
                    if interrupted:
                        reply = Reply("listen", "")
        except CoreUnavailable as error:
            LOG.warning("Сбой обмена с Core (%s)", error)
        except SpeakerError:
            LOG.warning("Voice не смог озвучить реплику. Дальнейший маршрут определит АТС.")


class PBXHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        self.handle_pbx()

    def do_POST(self):
        self.handle_pbx()

    def handle_pbx(self):
        token = self.headers.get("X-SkyNet-PBX-Token", "").encode("utf-8")
        if not hmac.compare_digest(token, self.server.token):
            self.send_error(403)
            return
        match = re.fullmatch(r"/pbx/([a-f0-9-]{36})(?:/(end|connected|failed)(?:/([A-Za-z0-9_-]{1,128}))?)?", self.path)
        if match is None:
            self.send_error(404)
            return
        call_id, action, request_id = match.groups()
        if ((self.command == "GET") != (action is None)
                or (action in {"connected", "failed"}) != (request_id is not None)):
            self.send_error(400)
            return
        try:
            session = self.server.gateway.lookup(str(UUID(call_id)))
        except ValueError:
            self.send_error(404)
            return
        if session is None:
            self.send_error(404)
            return
        try:
            if action is None:
                result = session.route()
            elif action == "end":
                session.finish()
                result = "ok"
            elif session.handoff_result(action == "connected", request_id):
                result = "ok"
            else:
                self.send_error(409)
                return
        except CoreUnavailable:
            self.send_error(503)
            return
        body = result.encode("ascii")
        self.send_response(200)
        self.send_header("Content-Type", "text/plain")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class PBXServer(ThreadingHTTPServer):
    def __init__(self, address, gateway, token):
        self.gateway = gateway
        self.token = token.encode("ascii")
        super().__init__(address, PBXHandler)


async def run(args, gateway, speech, voice, pbx_token):
    with PBXServer((args.pbx_host, args.pbx_port), gateway, pbx_token) as pbx:
        async with await serve_phone(args.audio_host, args.audio_port, gateway, speech, voice=voice,
                                     call_type=CorePhoneCall) as audio:
            worker = threading.Thread(target=pbx.serve_forever, daemon=True)
            worker.start()
            print(f"Voice готов. AudioSocket {audio.sockets[0].getsockname()[1]}, PBX HTTP {pbx.server_port}, {voice}", flush=True)
            try:
                await audio.serve_forever()
            finally:
                pbx.shutdown()


def main():
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", DO_NOT_TRACK="1")
    parser = argparse.ArgumentParser()
    parser.add_argument("--core-url", default="http://127.0.0.1:8000")
    parser.add_argument("--audio-host", default="127.0.0.1")
    parser.add_argument("--audio-port", type=int, default=8771)
    parser.add_argument("--pbx-host", default="127.0.0.1")
    parser.add_argument("--pbx-port", type=int, default=8772)
    parser.add_argument("--voice", default="auto")
    args = parser.parse_args()
    token = os.environ.get("SKYNET_VOICE_PBX_TOKEN", "")
    if not re.fullmatch(r"[A-Za-z0-9_-]{32,128}", token):
        parser.error("Задайте SKYNET_VOICE_PBX_TOKEN длиной от 32 до 128 символов A-Z, a-z, 0-9, _ или -.")
    try:
        core = CoreClient(args.core_url, os.environ.get("CORE_TOKEN_VOICE", ""))
    except ValueError:
        parser.error("Укажи loopback или внутренний IP Core в --core-url.")
    speech = LocalSpeech()
    voice = args.voice
    installed = speech.available_voices()
    if voice == "auto":
        voice = DEFAULT_SILERO_VOICE if DEFAULT_SILERO_VOICE in installed else "windows"
    if voice not in installed:
        parser.error("Выбранный голос не установлен локально.")
    try:
        speech.load_transcriber()
        speech.warmup()
        speech = SkyNetSpeech(speech, voice)
        speech.warmup(FREQUENT_PHONE_LINES)
        if VAD_ENABLED:
            # Pay the ONNX import/session cost at startup, not on the first turn.
            load_vad()
    except (ImportError, ValueError, RuntimeError, OSError, SpeakerError):
        parser.error("Не удалось загрузить локальное распознавание или озвучку. Проверь модели и зависимости.")
    try:
        asyncio.run(run(args, VoiceGateway(core), speech, voice, token))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
