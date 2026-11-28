"""Run synthetic SIP calls through Voice and the team's pinned Core checkout."""

import argparse
import json
import os
import secrets
import socket
import sqlite3
import subprocess
import sys
import tempfile
from contextlib import ExitStack, closing
from pathlib import Path
from struct import iter_unpack, pack
from urllib.error import URLError
from urllib.request import Request, urlopen

from skynet_voice_audio import LocalSpeech
from skynet_voice_prosody import TRANSFER_NOTICE
from skynet_voice_testkit import IMAGE, PJSIP, ROOT, port, wait_for
from skynet_voice_transport import FRAME_BYTES, SAMPLE_RATE, speak_pcm, wave_input


CASES = {
    "payment": (("После оплаты опять нет интернета.", "Деньги на месте. Но ни телефон, ни ноутбук не грузят.", "Да, всё верно."),
                "support"),
    "correction": (("Нет интернета на телефоне и ноутбуке.", "Только на телефоне.", "Да, всё верно."), "support"),
    "spoken-consent": (("Нет интернета на ноутбуке.", "Да, давайте."), "support"),
    "mic-noise": (("Нет интернета на ноутбуке.", "Да, давайте."), "support"),
    "cancel": (("Нет интернета на телефоне.", "Не создавайте заявку.", "До свидания."), None),
    "barge": (("Нет интернета на телефоне.", "Да, всё верно.", "Да, всё верно."), "support"),
    "retry": (("Нет интернета на телефоне.", "Да, всё верно.", "Хочу попробовать ещё раз."), "support"),
    "two-needs": (("Маме хочу провести интернет. А у меня дома он со вчерашнего дня пропадает.",
                    "С моего, у меня через час встреча.", "На телефоне и ноутбуке.", "Да, всё верно.",
                    "Нет, спасибо."), "support"),
}
HELP_CASES = {
    "wifi-help": (("Нет интернета на ноутбуке.", "Да, помогло."), None),
    "paused-help": ((("С утра пропал интернет.", "На ноутбуке."), "Да, помогло."), None),
    "wait-help": (("Нет интернета на ноутбуке.", "Сейчас проверю.", "Да, помогло."), None),
    "wifi-escalate": (("Нет интернета на ноутбуке.", "Нет, не помогло.", "Да, давайте."), "support"),
    "connection-help": (("Как подключить интернет?", "Улица Тестовая, дом двенадцать.", "Да, всё верно."), None),
    "fallback-notice": ((), None),
}


def caller_audio(speech, phrase):
    if isinstance(phrase, str):
        return speak_pcm(speech, phrase)
    parts = []
    for text in phrase:
        pcm = speak_pcm(speech, text)
        frames = [index for index in range(0, len(pcm) - FRAME_BYTES, FRAME_BYTES)
                  if sum(sample ** 2 for sample, in iter_unpack("<h", pcm[index:index + FRAME_BYTES])) >= 300 ** 2 * 160]
        parts.append(pcm[frames[0]:frames[-1] + FRAME_BYTES])
    return bytes(FRAME_BYTES * 3) + bytes(round(SAMPLE_RATE * 1.40) * 2).join(parts)


def write_asterisk_config(folder, selected, scenarios):
    dialplan = (ROOT / "skynet_voice_pbx.conf").read_text(encoding="utf-8")
    dialplan += """
[skynet-voice-operators]
exten => support,1,GotoIf($["${DB(skyvoice/reject)}" = "yes"]?busy)
 same => n,Answer()
 same => n,Set(DB(skyvoice/route)=support|${SKYNET_VOICE_CARD})
 same => n,Wait(0.6)
 same => n,Hangup()
 same => n(busy),Set(DB(skyvoice/reject)=no)
 same => n,Busy(1)
exten => general,1,Answer()
 same => n,Set(DB(skyvoice/route)=general|${SKYNET_VOICE_CARD}|${SKYNET_VOICE_PBX_PLAYBACK})
 same => n,Wait(0.6)
 same => n,Hangup()

[skynet-voice-demo](+)
exten => 799,1,Answer()
 same => n,Goto(skynet-voice-demo,700,fallback)

[skyvoice-driver]
exten => fallback-notice,1,Answer()
 same => n,WaitForNoise(100,1,12)
 same => n,Set(DB(skyvoice/heard)=${WAITSTATUS})
 same => n,Wait(16)
 same => n,Hangup()
"""
    samples = {}
    speech = LocalSpeech()
    (folder / "transfer.wav").write_bytes(wave_input(speak_pcm(speech, TRANSFER_NOTICE)))
    if "mic-noise" in selected:
        click = pack("<320h", *([1800] * 5 + [-1800] * 5) * 32)
        (folder / "mic-noise.wav").write_bytes(wave_input(click + bytes(FRAME_BYTES * 20)))
    for case in selected:
        if case == "fallback-notice":
            continue
        dialplan += f"exten => {case},1,Answer()\n"
        for index, phrase in enumerate(scenarios[case][0]):
            if phrase not in samples:
                sound = samples[phrase] = f"turn-{len(samples)}"
                audio = caller_audio(speech, phrase)
                (folder / f"{sound}.wav").write_bytes(wave_input(audio + bytes(8000)))
            dialplan += " same => n,WaitForNoise(100,1,28)\n"
            dialplan += f" same => n,Set(DB(skyvoice/heard-{index})=${{WAITSTATUS}})\n"
            if case == "barge" and index == 1:
                dialplan += " same => n,Wait(0.45)\n"
            else:
                dialplan += " same => n,WaitForSilence(1800,1,28)\n"
            if case == "wait-help" and index == 2:
                dialplan += " same => n,Wait(9)\n"
            if case == "mic-noise" and index == 0:
                dialplan += (" same => n,Playback(/probe/mic-noise)\n"
                             " same => n,WaitForNoise(100,1,4)\n"
                             " same => n,Set(DB(skyvoice/noise-response)=${WAITSTATUS})\n")
            dialplan += f" same => n,Playback(/probe/{samples[phrase]})\n"
        dialplan += " same => n,Wait(25)\n same => n,Hangup()\n"
    (folder / "extensions.conf").write_text(dialplan, encoding="utf-8", newline="\n")
    (folder / "pjsip.conf").write_text(PJSIP.replace("context=skynet-demo", "context=skynet-voice-demo"),
                                       encoding="utf-8", newline="\n")


def cleanup(process):
    if process.poll() is None:
        process.terminate()
        process.wait(timeout=8)


def checked(value, message):
    if not value:
        raise RuntimeError(message)


def audit(database, call_id):
    with closing(sqlite3.connect(database)) as connection:
        events = [json.loads(body) for body, in connection.execute(
            "SELECT body FROM records WHERE kind='event' ORDER BY rowid")]
    return [event for event in events if event["payload"]["call_id"] == call_id]


def rehearse(folder, core, core_deps, selected, voice, first_line):
    scenarios = HELP_CASES if first_line else CASES
    write_asterisk_config(folder, selected, scenarios)
    with closing(socket.socket()) as a, closing(socket.socket()) as b, closing(socket.socket()) as c:
        core_port, audio_port, pbx_port = port(a), port(b), port(c)
    database = folder / "core.sqlite3"
    core_url = f"http://127.0.0.1:{core_port}"
    pbx_key = secrets.token_urlsafe(32)
    token_names = [f"CORE_TOKEN_{role}" for role in ("VOICE", "EMPLOYEE", "SUPERVISOR", "AI")]
    tokens = {name: secrets.token_urlsafe(32) for name in token_names}
    core_env = {**os.environ, **tokens, "CORE_DB": str(database), "CORE_AUTH_ENABLED": "1", "AI_URL": "",
                "PYTHONPATH": os.pathsep.join((str(core_deps), str(ROOT)))}
    voice_env = {**os.environ, "CORE_TOKEN_VOICE": tokens["CORE_TOKEN_VOICE"], "SKYNET_VOICE_PBX_TOKEN": pbx_key}
    pbx_env = {**os.environ, "SKYNET_VOICE_PBX_TOKEN": pbx_key,
               "SKYNET_VOICE_AUDIO": f"host.docker.internal:{audio_port}",
               "SKYNET_VOICE_HTTP": f"http://host.docker.internal:{pbx_port}",
               "SKYNET_VOICE_TRANSFER_PROMPT": "/probe/transfer"}
    name = "skynet-voice-" + secrets.token_hex(5)

    def docker(*args):
        result = subprocess.run(["docker", *args], env=pbx_env, capture_output=True, encoding="utf-8",
                                errors="replace", timeout=15)
        if result.returncode:
            raise RuntimeError(result.stderr.replace(pbx_key, "[ключ скрыт]"))
        return result.stdout

    def cli(command):
        return docker("exec", name, "asterisk", "-rx", command)

    def core_get(path):
        try:
            headers = {"Authorization": f"Bearer {tokens['CORE_TOKEN_EMPLOYEE']}"}
            with urlopen(Request(core_url + path, headers=headers), timeout=2) as response:
                return json.load(response)
        except URLError:
            return None

    logs = [folder / "core.log", folder / "voice.log"]
    with ExitStack() as stack:
        def start(arguments, folder, environment, log_path):
            log = stack.enter_context(log_path.open("w", encoding="utf-8"))
            process = subprocess.Popen([sys.executable, "-B", "-X", "utf8", *arguments], cwd=folder,
                                       env=environment, stdout=log, stderr=subprocess.STDOUT)
            stack.callback(cleanup, process)

        try:
            entrypoint = "skynet_voice_demo_core:app" if first_line else "main:app"
            start(["-m", "uvicorn", entrypoint, "--host", "127.0.0.1", "--port", str(core_port)],
                  core, core_env, logs[0])
            expected_ai = "DemoFirstLineAI" if first_line else "MockAI"
            checked(wait_for(lambda: core_get("/health"), 15, "Core не запустился")["ai_adapter"] == expected_ai,
                    "Запущен другой тестовый режим Core")
            checked(core_get("/v1/crm/requests") == [], "Очередь Core должна быть пустой")
            start([str(ROOT / "skynet_voice.py"), "--core-url", core_url, "--audio-port", str(audio_port),
                   "--pbx-port", str(pbx_port), "--voice", voice], ROOT, voice_env, logs[1])
            wait_for(lambda: "Voice готов" in logs[1].read_text(encoding="utf-8"), 50, "Voice не запустился")
            command = ["run", "--pull", "never", "--rm", "-d", "--name", name,
                       "--user", "1000:999", "--cap-drop", "ALL", "--security-opt", "no-new-privileges"]
            for env_key in ("SKYNET_VOICE_PBX_TOKEN", "SKYNET_VOICE_AUDIO", "SKYNET_VOICE_HTTP", "SKYNET_VOICE_TRANSFER_PROMPT"):
                command.extend(("--env", env_key))
            for source, target in ((folder, "/probe"), (folder / "extensions.conf", "/etc/asterisk/extensions.conf"),
                                   (folder / "pjsip.conf", "/etc/asterisk/pjsip.conf")):
                command.extend(("--mount", f"type=bind,source={source},target={target},readonly"))
            docker(*command, "--entrypoint", "/usr/sbin/asterisk", IMAGE, "-f")
            stack.callback(docker, "stop", "--timeout", "3", name)

            def sip_ready():
                try:
                    return ("Endpoint:  probe-phone " in cli("pjsip show endpoint probe-phone")
                            and "AudioSocket" in cli("dialplan show 700@skynet-voice-demo"))
                except RuntimeError:
                    return False

            wait_for(sip_ready, 40, "АТС не загрузила тестовую линию")
            seen = set()
            for case in selected:
                print(f"Звонок {case}", flush=True)
                cli("database deltree skyvoice")
                if case == "retry":
                    cli("database put skyvoice reject yes")
                if case == "fallback-notice":
                    cli(f"channel originate PJSIP/799@probe-phone extension {case}@skyvoice-driver")
                    def fallback_route():
                        route = cli("database get skyvoice route").strip()
                        return route if route.startswith("Value:") else None

                    try:
                        route = wait_for(fallback_route, 18, "АТС не перевела резервный звонок")
                        checked(route == "Value: general||SUCCESS", f"Не подтверждено воспроизведение объявления: {route}")
                    except RuntimeError:
                        print(cli("database show skyvoice").strip(), file=sys.stderr)
                        print(cli("dialplan show 799@skynet-voice-demo").strip(), file=sys.stderr)
                        print(docker("logs", "--tail", "12", name).replace(pbx_key, "[ключ скрыт]"), file=sys.stderr)
                        raise
                    checked("Value: NOISE" in cli("database get skyvoice heard"), "Абонент не получил звук объявления")
                    wait_for(lambda: "0 active channels" in cli("core show channels count"), 10,
                             "Тестовый звонок резервного маршрута не завершился")
                    print("fallback-notice: объявление получено до ответа оператора", flush=True)
                    continue
                cli(f"channel originate PJSIP/700@probe-phone extension {case}@skyvoice-driver")

                def ended():
                    with closing(sqlite3.connect(database)) as connection:
                        rows = connection.execute("SELECT body FROM records WHERE kind='event'")
                        for body, in rows:
                            event = json.loads(body)["payload"]
                            if event["type"] == "call.ended" and event["call_id"] not in seen:
                                return event["call_id"]
                    return None

                try:
                    call_id = wait_for(ended, 95, f"{case}: Core не завершил звонок")
                except RuntimeError:
                    print(cli("core show channels concise").strip(), file=sys.stderr)
                    print(cli("database show skyvoice").strip(), file=sys.stderr)
                    raise
                seen.add(call_id)
                events = audit(database, call_id)
                types = [x["payload"]["type"] for x in events]
                checked(types[0] == "call.started" and types[-1] == "call.ended" and types.count("call.started") == 1,
                        f"{case}: неверная последовательность {types}")
                cards = [card for card in core_get("/v1/crm/requests") if card["call_id"] == call_id]
                route = cli("database get skyvoice route").strip()
                department = scenarios[case][1]
                if department:
                    checked(len(cards) == 1, f"{case}: ожидалась одна карточка, получено {len(cards)}")
                    card = cards[0]
                    checked(card["confirmation_status"] == "confirmed" and card["department"] == department
                            and card["handoff"]["status"] == "connected" and card["open_questions"],
                            f"{case}: неверная карточка или нет подтверждённой передачи")
                    checked(route == f"Value: {department}|{card['id']}", f"{case}: АТС получила другой маршрут {route}")
                    if case == "payment":
                        checked(card["facts"]["devices"]["value"] == "телефон, ноутбук"
                                and any(need["category"] == "billing"
                                        and need["facts"].get("payment_status", {}).get("value") == "зачислен"
                                        for need in card["secondary_needs"]),
                                "Карточка потеряла сведения об устройствах или о зачисленном платеже")
                    if case == "correction":
                        checked(card["facts"]["devices"]["value"] == "телефон"
                                and card["facts"]["devices"]["previous_value"] == "телефон, ноутбук",
                                "Исправление не заменило сведения об устройствах")
                    if case == "spoken-consent":
                        checked(card["facts"]["devices"]["value"] == "ноутбук"
                                and any(event["payload"].get("text") == "Да" and event["response"]["action"] == "handoff_ready"
                                        for event in events), "Голосовое согласие не привело к переводу")
                    if case == "mic-noise":
                        checked("Value: TIMEOUT" in cli("database get skyvoice noise-response"),
                                "После щелчка ассистент заговорил до ответа абонента")
                        checked("speech.interrupted" not in types and types.count("speech.final") == 2,
                                "Щелчок был принят за речь клиента")
                    if case == "two-needs":
                        checked(any(need["category"] == "connection" and need["status"] == "pending"
                                    for need in card["secondary_needs"]),
                                "В карточке техподдержки потерялся второй вопрос о подключении")
                else:
                    checked(not cards and "Value:" not in route, "Звонок завершился с неожиданной карточкой или переводом")
                    if case == "cancel":
                        checked(any("не буду оформлять" in e["response"]["text"] for e in events),
                                "Core не подтвердил отмену")
                if case in HELP_CASES:
                    expected = "можно подключить интернет" if case == "connection-help" else "выключите вай-фай и включите снова"
                    checked(any(e["response"]["state"] == "answer_followup" and expected in e["response"]["text"]
                                for e in events), "Core не вернул конкретную помощь")
                    checked(all("Value: NOISE" in cli(f"database get skyvoice heard-{i}")
                                for i in range(len(scenarios[case][0]))), "Абонент не получил голосовой ответ")
                    if case in {"paused-help", "wait-help"}:
                        replies = [event["response"]["state"] for event in events if event["payload"]["type"] == "speech.final"]
                        checked(replies == ["answer_followup", "ended"],
                                "Пауза в речи или просьба подождать разорвала разговор")
                if case == "barge":
                    position = types.index("speech.interrupted")
                    checked(events[position]["response"]["action"] == "stop_tts" and types[position + 1] == "speech.final"
                            and events[position + 1]["response"]["action"] == "listen",
                            "Перебивание не сбросило подтверждение резюме")
                if case == "retry":
                    checked(types.index("handoff.failed") < types.index("handoff.connected"),
                            "Нет подтверждённого перевода после неудачной попытки")
                print(f"{case}: {department or 'без карточки'}, {len(events)} событий", flush=True)
                for line in cli("core show channels concise").splitlines():
                    channel, _, fields = line.partition("!")
                    if channel.startswith("PJSIP/probe-phone-") and "skyvoice-driver" in fields:
                        cli("channel request hangup " + channel)
                wait_for(lambda: "0 active channels" in cli("core show channels count"), 10,
                         f"{case}: тестовые каналы не закрылись")
        except Exception:
            if database.exists():
                with closing(sqlite3.connect(database)) as connection:
                    for body, in connection.execute("SELECT body FROM records WHERE kind='event' ORDER BY rowid"):
                        row = json.loads(body)
                        print(row["payload"]["type"], row["payload"].get("text", ""), row["response"]["state"],
                              file=sys.stderr)
            for log in logs:
                if log.exists():
                    text = "\n".join(log.read_text(encoding="utf-8").splitlines()[-15:])
                    for token in (*tokens.values(), pbx_key):
                        text = text.replace(token, "[ключ скрыт]")
                    print(text, file=sys.stderr)
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core", type=Path, default=ROOT / "runtime/team-core")
    parser.add_argument("--core-deps", type=Path, default=ROOT / "runtime/team-core-deps")
    parser.add_argument("--first-line", action="store_true")
    parser.add_argument("--only", nargs="+", choices=tuple(CASES | HELP_CASES))
    parser.add_argument("--voice", default="auto")
    args = parser.parse_args()
    scenarios = HELP_CASES if args.first_line else CASES
    cases = tuple(dict.fromkeys(args.only)) if args.only else tuple(scenarios)
    if any(case not in scenarios for case in cases):
        parser.error("Сценарии помощи и резервного объявления запускаются с --first-line")
    with tempfile.TemporaryDirectory(prefix="skynet-voice-rehearsal-", dir=ROOT / "runtime") as folder:
        rehearse(Path(folder), args.core.resolve(), args.core_deps.resolve(), cases, args.voice, args.first_line)
    print(f"Подтверждено SIP-звонков: {len(cases)}.")


if __name__ == "__main__":
    main()
