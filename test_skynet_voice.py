import asyncio
import io
import json
import os
import struct
import unittest
from contextlib import nullcontext
from urllib.error import HTTPError
from uuid import uuid4
from unittest.mock import AsyncMock, Mock, call, patch

# Legacy RMS-gate cases below are only meaningful with the Silero gate off.
os.environ["SKYNET_VAD"] = "off"

from skynet_voice import (OPEN_QUESTION_END_FRAMES, OPEN_QUESTION_ENDPOINT_FRAMES, CoreClient, CorePhoneCall,
                          Reply, VoiceSession, repeated_prompt)
from skynet_voice_audio import LocalSpeech, SpeakerError, choose_voice, correct_domain_words, normalise_peak
from skynet_voice_intonation import split_question
from skynet_voice_dialogue import (HELP_QUESTION, WIFI_ADVICE, confirmation_text, confirmation_verdict,
                                   help_result_text, is_unintelligible_answer, is_wait_request, requests_repeat,
                                   spoken_reply, troubleshoot_result_text)
from skynet_voice_prosody import SkyNetSpeech, phone_ssml
from skynet_voice_transport import BARGEIN_FRAMES, FRAME_BYTES, Utterance


class AudioNormalisationTests(unittest.TestCase):
    def test_isolated_full_scale_click_does_not_block_quiet_speech(self):
        import numpy as np

        rng = np.random.default_rng(0)
        speech = rng.normal(0, 0.12, 32000).astype(np.float32)
        speech[0] = 0.98
        out = normalise_peak(speech)
        before = float(np.sqrt(np.mean(speech ** 2)))
        after = float(np.sqrt(np.mean(out ** 2)))
        self.assertGreater(after, before * 1.5)
        self.assertLessEqual(float(np.max(np.abs(out))), 0.98 + 1e-6)

    def test_silence_below_speech_threshold_is_untouched(self):
        import numpy as np

        quiet = np.full(1000, 0.005, dtype=np.float32)
        self.assertTrue(np.array_equal(normalise_peak(quiet), quiet))

    def test_loud_recording_is_untouched(self):
        import numpy as np

        loud = np.full(1000, 0.95, dtype=np.float32)
        self.assertTrue(np.array_equal(normalise_peak(loud), loud))

    def test_empty_recording_stays_empty(self):
        import numpy as np

        self.assertEqual(normalise_peak(np.array([], dtype=np.float32)).size, 0)


class DomainTranscriptTests(unittest.TestCase):
    def test_known_non_words_are_corrected(self):
        self.assertEqual(correct_domain_words("Оплата не зачислилась, платёшь."),
                         "Оплата не зачислилась, платёж.")
        self.assertEqual(correct_domain_words("Платёшь прошёл"), "Платёж прошёл")
        self.assertEqual(correct_domain_words("На ноутбукте и ноутбукс"),
                         "На ноутбуке и ноутбук")
        self.assertEqual(correct_domain_words("Аплата"), "Оплата")

    def test_real_words_are_untouched(self):
        for text in ("Ты платишь вовремя.", "Оплата прошла.", "Ноутбук работает.", ""):
            self.assertEqual(correct_domain_words(text), text)


class CoreBridgeTests(unittest.TestCase):
    def test_retry_reuses_identical_event_and_bearer(self):
        call_id = str(uuid4())
        response = io.BytesIO(json.dumps({"call_id": call_id, "action": "listen", "text": "Да"}).encode())
        with patch("skynet_voice.build_opener") as factory, patch("skynet_voice.time.sleep"):
            open_url = factory.return_value.open
            open_url.side_effect = [HTTPError("", 503, "", {}, None), nullcontext(response)]
            reply = CoreClient("http://127.0.0.1:8000", "Synthetic-test-token").send(
                call_id, "speech.final", text="Да")
        first, second = (entry.args[0] for entry in open_url.call_args_list)
        self.assertEqual(first.data, second.data)
        self.assertEqual(first.get_header("Authorization"), "Bearer Synthetic-test-token")
        self.assertEqual(reply, Reply("listen", "Да"))

    def test_external_urls_are_rejected(self):
        for url in ("http://8.8.8.8:8000", "http://public.example", "file:///tmp", "http://127.0.0.1/path"):
            with self.subTest(url=url), self.assertRaises(ValueError):
                CoreClient(url)

    def test_failed_transfer_resumes_same_call_then_closes_once(self):
        core = Mock()
        retry_prompt = Reply("listen", "Ещё раз?")
        core.send.return_value = retry_prompt
        session = VoiceSession(core, "synthetic")
        session.begin()
        transfer = Reply("handoff_ready", "Передаю", "support", "synthetic-card")
        session.media_result(transfer)
        session.finish(media_only=True)
        self.assertEqual(session.route(), "support|synthetic-card|0")
        session.mark_announced()
        self.assertEqual(session.route(), "support|synthetic-card|1")
        self.assertFalse(session.handoff_result(True, "other-card"))
        self.assertTrue(session.handoff_result(False, "synthetic-card"))
        self.assertEqual(session.begin(), retry_prompt)
        session.media_result(transfer)
        self.assertEqual(session.route(), "support|synthetic-card|0")
        self.assertTrue(session.handoff_result(True, "synthetic-card"))
        session.finish()
        session.finish()
        events = [call.args[1] for call in core.send.call_args_list]
        self.assertEqual(events, ["call.started", "handoff.failed", "handoff.connected", "call.ended"])


class BargeInTests(unittest.IsolatedAsyncioTestCase):
    async def test_silence_when_phone_stops_sending_packets_ends_turn(self):
        call = CorePhoneCall(None, None, None, None, "windows", False)
        task = asyncio.create_task(call.prompt_and_capture("", idle_seconds=3, turn_end_frames=5))
        await asyncio.sleep(0)
        frame = struct.pack("<160h", *([6000] * 160))
        call.utterance.feed(frame * 6)
        pcm, interrupted = await asyncio.wait_for(task, timeout=1)
        self.assertEqual(pcm, frame * 6)
        self.assertFalse(interrupted)

    async def test_open_question_retains_two_parts_separated_by_a_pause(self):
        captured = asyncio.get_running_loop().create_future()
        utterance = Utterance(captured, turn_end_frames=OPEN_QUESTION_END_FRAMES)
        frame = struct.pack("<160h", *([6000] * 160))
        gap = bytes(FRAME_BYTES * 15)
        utterance.feed(frame * 10 + gap)
        self.assertFalse(captured.done())
        utterance.feed(frame * 10 + bytes(FRAME_BYTES * OPEN_QUESTION_END_FRAMES))
        self.assertTrue((await captured).startswith(frame * 10 + gap + frame * 10))

    async def test_barge_in_needs_sustained_speech(self):
        call = CorePhoneCall(None, None, None, None, "windows", False)
        call.session = Mock()
        playing = asyncio.Event()

        async def play(_):
            call.output = memoryview(bytes(FRAME_BYTES * 50))
            playing.set()
            await asyncio.Event().wait()

        call.say = play
        captured = asyncio.create_task(call.prompt_and_capture("Тестовое резюме"))
        await asyncio.wait_for(playing.wait(), 1)
        frame = struct.pack("<160h", *([6000] * 160))
        # An echo of the prompt (a couple of loud frames) must not cut it.
        call.utterance.feed(frame * 2)
        self.assertTrue(call.output)
        call.utterance.feed(frame * (BARGEIN_FRAMES - 3))
        self.assertTrue(call.output)
        call.utterance.feed(frame)
        self.assertFalse(call.output)
        call.utterance.feed(bytes(FRAME_BYTES * 60))
        pcm, interrupted = await asyncio.wait_for(captured, 1)
        self.assertTrue(pcm.startswith(frame * BARGEIN_FRAMES))
        self.assertTrue(interrupted)
        call.session.turn.assert_called_once_with("speech.interrupted")


class EchoFragmentTests(unittest.TestCase):
    STEP = ("Отключитесь от вашей сети и подключитесь к ней заново. Получилось?")

    def test_stt_mangled_prompt_tail_is_treated_as_echo(self):
        cases = (
            ("подключение.", self.STEP),
            ("отключайтесь.", self.STEP),
            ("или нет.", "Повторите, пожалуйста: получилось или нет?"),
            ("загрузитель.", "Перезагрузите устройство. Получилось?"),
        )
        for fragment, prompt in cases:
            self.assertTrue(repeated_prompt(fragment, prompt), fragment)

    def test_real_short_answers_are_not_echo(self):
        for answer in ("Не помогло.", "Нет.", "Помогло.", "Уже работает.", "Да."):
            self.assertFalse(repeated_prompt(answer, self.STEP), answer)
        # "нет" exists in the re-ask prompt, but a one-word "Нет" is a real
        # answer; only long mangled fragments are treated as echo.
        self.assertFalse(repeated_prompt("Нет.", "Повторите, пожалуйста: получилось или нет?"))

    def test_word_from_another_prompt_is_not_echo(self):
        self.assertFalse(repeated_prompt("Перезагрузил.", self.STEP))


class FakeVAD:
    """Replay one speech probability per 20 ms frame."""

    def __init__(self, probabilities):
        self.probabilities = list(probabilities)
        self.last = 0.0

    def feed(self, frame):
        if self.probabilities:
            self.last = self.probabilities.pop(0)
        return [self.last]


class VoiceGateTests(unittest.IsolatedAsyncioTestCase):
    @staticmethod
    def frame(amplitude):
        return struct.pack("<160h", *([amplitude, -amplitude] * 80))

    @staticmethod
    def spiky(amplitude):
        # The SIP path adds ~2 full-scale samples to every 20 ms frame.
        body = [amplitude, -amplitude] * 79
        return struct.pack("<160h", *(body + [32124, -32124]))

    async def test_idle_line_noise_never_starts_or_extends_capture(self):
        captured = asyncio.get_running_loop().create_future()
        utterance = Utterance(captured, idle_seconds=3)
        # ~2200 RMS is this room's idle line level; it is above the old 300
        # threshold but must stay below the speech gate.
        utterance.feed(self.frame(2200) * 160)
        self.assertTrue(captured.done())
        self.assertEqual(captured.result(), b"")
        self.assertEqual(utterance.trailing, 0)
        self.assertLess(max(utterance.noise, 1), utterance.gate)

    async def test_railed_samples_do_not_turn_noise_into_speech(self):
        captured = asyncio.get_running_loop().create_future()
        utterance = Utterance(captured, idle_seconds=2)
        utterance.feed(self.spiky(2200) * 100)
        self.assertTrue(captured.done())
        self.assertEqual(captured.result(), b"")

    async def test_spiky_line_noise_still_ends_turn_at_a_pause(self):
        captured = asyncio.get_running_loop().create_future()
        utterance = Utterance(captured, turn_end_frames=5)
        speech = self.spiky(6000)
        utterance.feed(self.spiky(2200) * 10 + speech * 5 + self.spiky(2200) * 5)
        self.assertTrue(captured.done())
        self.assertIn(speech * 5, captured.result())

    async def test_noise_fluctuating_around_gate_still_ends_turn(self):
        captured = asyncio.get_running_loop().create_future()
        utterance = Utterance(captured)
        # Every tenth idle frame pokes above the gate, so the old
        # consecutive-quiet-frame counter never reached 60.
        noisy = self.spiky(2200) * 9 + self.spiky(4400)
        utterance.feed(noisy * 20 + self.spiky(6000) * 50 + noisy * 100)
        self.assertTrue(captured.done())
        self.assertLess(len(captured.result()), 6 * 8000 * 2)

    async def test_speech_above_gate_is_captured_after_idle_noise(self):
        captured = asyncio.get_running_loop().create_future()
        utterance = Utterance(captured, turn_end_frames=5)
        speech = self.frame(6000)
        utterance.feed(self.frame(2200) * 100 + speech * 5 + bytes(FRAME_BYTES * 5))
        self.assertTrue(captured.done())
        self.assertIn(speech * 5, captured.result())

    async def test_silero_vad_rejects_loud_noise_that_passes_the_rms_gate(self):
        captured = asyncio.get_running_loop().create_future()
        utterance = Utterance(captured, idle_seconds=3, vad=FakeVAD([0.02] * 200))
        # 8000 RMS is far above the 3500 gate, but Silero hears no speech.
        utterance.feed(self.spiky(8000) * 160)
        self.assertTrue(captured.done())
        self.assertEqual(captured.result(), b"")

    async def test_silero_vad_captures_quiet_speech_below_the_rms_gate(self):
        captured = asyncio.get_running_loop().create_future()
        vad = FakeVAD([0.9] * 30 + [0.02] * 60)
        utterance = Utterance(captured, turn_end_frames=60, vad=vad)
        speech = self.frame(500)  # well below the 3500 RMS gate
        utterance.feed(speech * 30 + bytes(FRAME_BYTES * 40))
        self.assertTrue(captured.done())
        self.assertGreaterEqual(captured.result().count(speech), 30)
        # 30 speech frames + the 400 ms pause that ends the turn.
        self.assertLessEqual(len(captured.result()), (30 + 25) * FRAME_BYTES)

    async def test_silero_vad_keeps_pause_between_details_in_open_answer(self):
        captured = asyncio.get_running_loop().create_future()
        gap_frames, closing_frames = 70, 90
        vad = FakeVAD([0.9] * 12 + [0.02] * gap_frames + [0.9] * 12 + [0.02] * closing_frames)
        utterance = Utterance(captured, vad=vad, turn_end_frames=OPEN_QUESTION_END_FRAMES,
                              endpoint_frames=OPEN_QUESTION_ENDPOINT_FRAMES)
        speech = self.frame(500) * 12
        pause = bytes(FRAME_BYTES * gap_frames)
        utterance.feed(speech + pause)
        self.assertFalse(captured.done())
        utterance.feed(speech + bytes(FRAME_BYTES * closing_frames))
        self.assertTrue((await captured).startswith(speech + pause + speech))

    async def test_short_pause_inside_a_phrase_does_not_end_the_turn(self):
        captured = asyncio.get_running_loop().create_future()
        vad = FakeVAD([0.9] * 10 + [0.02] * 15 + [0.9] * 10 + [0.02] * 60)
        utterance = Utterance(captured, turn_end_frames=60, vad=vad)
        speech = self.frame(6000)
        utterance.feed(speech * 10 + bytes(FRAME_BYTES * 15))
        self.assertFalse(captured.done())
        utterance.feed(speech * 10 + bytes(FRAME_BYTES * 40))
        self.assertTrue(captured.done())
        self.assertGreaterEqual(captured.result().count(speech), 20)


class SpokenDialogueTests(unittest.IsolatedAsyncioTestCase):
    confirmation = Reply(
        "listen", "Правильно понимаю: нет доступа в интернет; на устройствах — ноутбук? "
        "Передать это обращение специалисту?", confirmation_id="confirmation",
    )

    def test_laptop_summary_has_one_clear_question(self):
        self.assertEqual(spoken_reply(self.confirmation),
                         "На ноутбуке не работает интернет. Соединить вас с техподдержкой?")

    def test_summary_keeps_multiple_devices_and_payment(self):
        reply = Reply("listen", "Правильно понимаю: нет доступа в интернет; на устройствах — телефон, ноутбук; "
                      "по вашим словам, платёж зачислен? Передать это обращение специалисту?",
                      confirmation_id="confirmation")
        self.assertEqual(spoken_reply(reply), "На телефоне и ноутбуке не работает интернет. "
                         "Вы сказали, что платёж зачислен. Соединить вас с техподдержкой?")

    def test_summary_with_unfamiliar_details_is_preserved(self):
        text = "Правильно понимаю: нет доступа в интернет; на устройствах — новый роутер? Передать это обращение специалисту?"
        self.assertEqual(spoken_reply(Reply("listen", text, confirmation_id="confirmation")), text)

    def test_consent_variants_do_not_swallow_corrections_or_questions(self):
        self.assertEqual(confirmation_text("Да, давайте."), "Да")
        for phrase in ("Да, давайте, но только на телефоне", "Нет, не передавайте", "Да, давайте?"):
            self.assertEqual(confirmation_text(phrase), phrase)

    def test_stt_fillers_do_not_lose_consent(self):
        for phrase in ("и да", "Ну да.", "Да, да.", "Ага, всё верно.", "угу да"):
            self.assertEqual(confirmation_text(phrase), "Да", phrase)
        for phrase in ("да нет, не передавайте", "да, но только на телефоне", "не да"):
            self.assertEqual(confirmation_text(phrase), phrase, phrase)

    def test_latin_stt_junk_at_confirmation_is_reasked_locally(self):
        # "Да" was transcribed as "done."; that is not an answer to Core.
        for phrase in ("done.", "yes", "OK", "1"):
            self.assertTrue(is_unintelligible_answer(phrase), phrase)
        for phrase in ("Да", "и да", "нет", "подождите", "не передавайте"):
            self.assertFalse(is_unintelligible_answer(phrase), phrase)

    def test_repeat_request_at_confirmation_is_re_told(self):
        for phrase in ("Повторите, пожалуйста.", "Ещё раз.", "Не поняла.", "Что вы сказали?",
                       "Не расслышал"):
            self.assertTrue(requests_repeat(phrase), phrase)
        for phrase in ("Да", "Нет, не передавайте", "Да, но только на телефоне"):
            self.assertFalse(requests_repeat(phrase), phrase)

    def test_confirmation_verdict_keeps_consent_corrections_and_junk_apart(self):
        for phrase in ("Да", "и да", "Ну да.", "Да, да.", "Ага, всё верно.", "угу да"):
            self.assertEqual(confirmation_verdict(phrase), "consent", phrase)
        for phrase in ("нет", "Нет, не передавайте", "Да, но только на телефоне",
                       "Да, на телефоне", "Нет, адрес другой", "Да, давайте?"):
            self.assertEqual(confirmation_verdict(phrase), "answer", phrase)
        for phrase in ("done.", "yes", "", "Ааа...", "листу, да", "повторите", "не поняла"):
            self.assertEqual(confirmation_verdict(phrase), "reask", phrase)

    def test_help_accepts_natural_results_and_keeps_qualified_replies(self):
        self.assertEqual(help_result_text("Да, помогло."), "Да")
        self.assertEqual(help_result_text("Нет, не помогло."), "Нет")
        self.assertEqual(help_result_text("Помогло, но связь снова пропала."), "Помогло, но связь снова пропала.")

    def test_troubleshoot_answers_are_normalized_and_qualified_replies_kept(self):
        for phrase in ("Да, помогло.", "Получилось", "Заработало, спасибо", "Теперь работает", "ага"):
            self.assertEqual(troubleshoot_result_text(phrase), "Да", phrase)
        for phrase in ("Нет, не помогло.", "Не получилось", "Всё ещё не работает", "Не сработало", "нет"):
            self.assertEqual(troubleshoot_result_text(phrase), "Нет", phrase)
        qualified = "Помогло, но связь снова пропала."
        self.assertEqual(troubleshoot_result_text(qualified), qualified)

    def test_wait_request_accepts_a_natural_checking_phrase(self):
        for phrase in ("Секунду", "Секунду, проверяю", "Подождите, пожалуйста",
                       "Минутку, сейчас проверю", "Дайте минуту"):
            self.assertTrue(is_wait_request(phrase), phrase)
        for phrase in ("Минуту назад всё работало", "Не помогло", "Помогло", "Нет"):
            self.assertFalse(is_wait_request(phrase), phrase)

    def test_failed_diagnostic_note_is_spoken_before_handoff(self):
        reply = Reply("listen", "Правильно понимаю: нет доступа в интернет; на устройствах — ноутбук? "
                                "Удалённая диагностика не помогла. Передать это обращение специалисту?",
                      confirmation_id="c", state="confirm")
        self.assertEqual(spoken_reply(reply),
                         "Поняла. На ноутбуке не работает интернет. Удалённая диагностика не помогла. "
                         "Соединить вас с техподдержкой?")

    def test_checks_the_service_outcome_with_a_specific_question(self):
        reply = Reply("listen", WIFI_ADVICE + HELP_QUESTION, state="answer_followup")
        self.assertEqual(spoken_reply(reply), WIFI_ADVICE + " Получилось открыть сайт?")
        self.assertEqual(spoken_reply(self.confirmation, troubleshooting_failed=True),
                         "Поняла. На ноутбуке не работает интернет. Соединить вас с техподдержкой?")

    async def test_wait_request_keeps_the_same_problem_open(self):
        call = CorePhoneCall(None, None, None, Mock(), "windows", False)
        call.session = Mock()
        call.session.begin.return_value = Reply("listen", WIFI_ADVICE + HELP_QUESTION, state="answer_followup")
        call.session.turn.return_value = Reply("end", "До свидания.")
        call.speech.transcribe.side_effect = ["Сейчас проверю.", "", "Да, помогло."]
        call.prompt_and_capture = AsyncMock(return_value=(b"\0\0", False))
        call.say = AsyncMock()
        await call.dialog()
        call.session.turn.assert_called_once_with("speech.final", text="Да")
        second_prompt = call.prompt_and_capture.await_args_list[1]
        self.assertEqual(second_prompt.args[0], "Конечно, я подожду.")
        self.assertEqual(second_prompt.kwargs["idle_seconds"], 60)
        third_prompt = call.prompt_and_capture.await_args_list[2]
        self.assertEqual(third_prompt.args[0], "")
        self.assertEqual(third_prompt.kwargs["idle_seconds"], 60)
        call.say.assert_awaited_once_with("Отлично, связь вернулась. Спасибо, что позвонили.")

    async def test_troubleshoot_turn_maps_result_and_allows_time_to_check(self):
        call = CorePhoneCall(None, None, None, Mock(), "windows", False)
        call.session = Mock()
        call.session.begin.return_value = Reply("listen", "Шаг 1 из 3. Выключите и включите вай-фай. Получилось?",
                                                state="troubleshoot")
        call.session.turn.return_value = Reply("end", "")
        call.speech.transcribe.side_effect = ["Не помогло."]
        call.prompt_and_capture = AsyncMock(return_value=(b"\0\0", False))
        call.say = AsyncMock()
        await call.dialog()
        call.session.turn.assert_called_once_with("speech.final", text="Нет")
        first_prompt = call.prompt_and_capture.await_args_list[0]
        self.assertEqual(first_prompt.kwargs["idle_seconds"], 60)
        self.assertEqual(first_prompt.kwargs["turn_end_frames"], OPEN_QUESTION_END_FRAMES)
        self.assertEqual(first_prompt.kwargs["endpoint_frames"], OPEN_QUESTION_ENDPOINT_FRAMES)

    async def test_empty_capture_at_confirmation_repeats_the_summary(self):
        for echo in ("", "На ноутбуке не работает интернет."):
            call = CorePhoneCall(None, None, None, Mock(), "windows", False)
            call.session = Mock()
            call.session.begin.return_value = self.confirmation
            call.session.turn.return_value = Reply("end", "")
            call.speech.transcribe.side_effect = [echo, "Только на телефоне."]
            call.prompt_and_capture = AsyncMock(side_effect=[(b"\0\0", True), (b"\0\0", False)])
            await call.dialog()
            waiting = call.prompt_and_capture.await_args_list[1]
            self.assertEqual(waiting.args[0], "На ноутбуке не работает интернет. "
                             "Соединить вас с техподдержкой?")
            self.assertEqual(waiting.kwargs["idle_seconds"], 8)
            call.session.turn.assert_called_once_with("speech.final", text="Только на телефоне.")

    async def test_failed_handoff_speech_leaves_announcement_for_pbx(self):
        call = CorePhoneCall(None, None, None, Mock(), "windows", False)
        call.session = Mock()
        transfer = Reply("handoff_ready", "Сейчас соединю.", "support", "card")
        call.session.begin.return_value = transfer
        call.say = AsyncMock(side_effect=SpeakerError("synthetic error"))
        with self.assertLogs("skynet_voice", level="WARNING"):
            await call.dialog()
        call.session.media_result.assert_called_once_with(transfer)
        call.session.mark_announced.assert_not_called()

    async def test_consent_only_applies_to_an_uninterrupted_confirmation(self):
        for reply, captured, expected in (
            (self.confirmation, [(b"\0\0", False)], "Да"),
            (self.confirmation, [(b"\0\0", True)], "Да, давайте"),
            (self.confirmation, [(b"", False), (b"\0\0", False)], "Да"),
            (self.confirmation, [(b"", True), (b"\0\0", False)], "Да, давайте"),
            (Reply("listen", "Как помочь?"), [(b"\0\0", False)], "Да, давайте"),
        ):
            with self.subTest(reply=reply, captured=captured):
                call = CorePhoneCall(None, None, None, Mock(), "windows", False)
                call.speech.transcribe.return_value = "Да, давайте"
                call.session = Mock()
                call.session.begin.return_value = reply
                call.session.turn.return_value = Reply("end", "")
                call.prompt_and_capture = AsyncMock(side_effect=captured)
                await call.dialog()
                call.session.turn.assert_called_once_with("speech.final", text=expected)


class PhoneProsodyTests(unittest.TestCase):
    def test_only_known_yes_no_question_can_be_split_from_recap(self):
        question = "Соединить вас с техподдержкой?"
        prefix = "На ноутбуке не работает интернет."
        self.assertEqual(split_question(question), ("", question))
        self.assertEqual(split_question(f"{prefix} {question}"), (prefix, question))
        for text in ("Чем могу помочь?", "Попросить: " + question, question[:-1] + "."):
            self.assertEqual(split_question(text), (text, ""))

    def test_auto_prefers_local_russian_voice_then_existing_engines(self):
        self.assertEqual(choose_voice({"tera:ru_f1", "supertonic:F2", "silero:xenia"}), "tera:ru_f1")
        self.assertEqual(choose_voice({"silero:xenia", "windows", "supertonic:F2"}), "supertonic:F2")
        self.assertEqual(choose_voice({"silero:xenia", "windows"}), "silero:xenia")

    def test_auto_checks_the_next_engine_after_a_failed_russian_voice(self):
        speech = LocalSpeech()
        tera, supertonic = Mock(), Mock()
        speech.optional_synths = {"tera": tera, "supertonic": supertonic}
        tera.speak.side_effect = SpeakerError("invalid audio")
        installed = {"tera:ru_f1", "supertonic:F2", "silero:xenia"}
        with patch.object(speech, "available_voices", return_value=installed):
            with self.assertLogs("voice.tts", "WARNING"):
                self.assertEqual(speech.select_voice("auto"), "supertonic:F2")
        tera.speak.assert_called_once_with("Здравствуйте.", "ru_f1")
        supertonic.speak.assert_called_once_with("Здравствуйте.", "F2")

    def test_supertonic_preflight_exposes_failures_and_runtime_has_fallback(self):
        speech = LocalSpeech()
        speech.supertonic = Mock()
        speech.optional_synths["supertonic"] = speech.supertonic
        speech.supertonic.speak.side_effect = SpeakerError("invalid audio")
        speech.silero = Mock()
        with patch.object(speech, "available_voices", return_value={"supertonic:F2", "silero:xenia"}):
            with self.assertRaises(SpeakerError):
                speech.select_voice("supertonic:F2")
            with self.assertLogs("voice.tts", "WARNING"):
                self.assertEqual(speech.select_voice("auto"), "silero:xenia")
        with patch("skynet_voice_audio.importlib.util.find_spec", return_value=object()):
            with self.assertLogs("voice.tts", "WARNING"):
                result = speech.speak("Чем помочь?", "supertonic:F2")
        speech.supertonic.speak.assert_called_with("Чем помочь?", "F2")
        speech.silero.speak.assert_called_once_with("Чем помочь?", "xenia")
        self.assertIs(result, speech.silero.speak.return_value)

    def test_recap_and_question_have_separate_prosody(self):
        self.assertEqual(
            phone_ssml("На ноутбуке не работает интернет. Соединить вас с техподдержкой?"),
            '<speak>На ноутбуке не работает интернет.<break time="110ms"/> '
            'Соединить вас с техподдержкой?</speak>',
        )

    def test_arbitrary_reply_text_cannot_insert_markup(self):
        self.assertEqual(phone_ssml("Тариф <быстрый> & *выгодный*."),
                         "<speak>Тариф &lt;быстрый&gt; &amp; выгодный.</speak>")

    def test_other_synthesizers_receive_plain_text(self):
        speech = Mock()
        wrapper = SkyNetSpeech(speech, "windows")
        self.assertIs(wrapper.speak("Чем помочь?", "windows"), speech.speak.return_value)
        speech.speak.assert_called_once_with("Чем помочь?", "windows")

    def test_silero_uses_shared_wave_renderer_and_plain_text_fallback(self):
        speech = Mock()
        wrapper = SkyNetSpeech(speech, "silero:xenia")
        speech.silero.speak.reset_mock()
        phrase = "Чем вам помочь?"
        self.assertIs(wrapper.speak(phrase, "silero:xenia"), speech.silero.speak.return_value)
        speech.silero.speak.assert_called_once_with(phone_ssml(phrase), "xenia", ssml=True)
        speech.silero.speak.side_effect = SpeakerError("SSML failure")
        with self.assertLogs("skynet_voice_prosody", "WARNING"):
            self.assertIs(wrapper.speak(phrase, "silero:xenia"), speech.speak.return_value)
        speech.speak.assert_called_once_with(phrase, "silero:xenia")

    def test_warmup_reuses_only_fixed_lines_for_the_configured_voice(self):
        speech = Mock()
        wrapper = SkyNetSpeech(speech, "windows")
        wrapper.warmup(("Здравствуйте, это SkyNet.",))
        static_audio = wrapper.speak("Здравствуйте, это Скайнет.", "")
        self.assertIs(static_audio, speech.speak.return_value)
        speech.speak.assert_called_once_with("Здравствуйте, это Скайнет.", "")
        for _ in range(2):
            wrapper.speak("Wi‑Fi не работает.", "")
        self.assertEqual(speech.speak.call_args_list[1:], [call("вай-фай не работает.", "")] * 2)
