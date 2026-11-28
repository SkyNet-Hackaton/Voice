"""Start the local, interactive SkyNet test line on Windows."""

import argparse
import json
import os
import secrets
import socket
import subprocess
import sys
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener

from skynet_voice_audio import LocalSpeech
from skynet_voice_prosody import TRANSFER_NOTICE
from skynet_voice_testkit import IMAGE, ROOT, wait_for
from skynet_voice_transport import speak_pcm, wave_input


LIVE = ROOT / "runtime" / "skynet-live"
PBX = "skynet-live-pbx"
SIP_PORT, CORE_PORT, AUDIO_PORT, PBX_PORT = 15060, 18080, 18771, 18772
RTP_START, RTP_END = 22000, 22019
CORE_URL = f"http://127.0.0.1:{CORE_PORT}"
CORE_ROLES = ("VOICE", "EMPLOYEE", "SUPERVISOR", "AI")


def docker(*args, check=True):
    return subprocess.run(["docker", *args], capture_output=True, encoding="utf-8",
                          errors="replace", timeout=30, check=check)


def cli(command):
    return docker("exec", PBX, "asterisk", "-rx", command, check=False).stdout


def local_port_open(port):
    with socket.socket() as probe:
        probe.settimeout(0.2)
        return probe.connect_ex(("127.0.0.1", port)) == 0


def core_ready():
    try:
        with build_opener(ProxyHandler({})).open(CORE_URL + "/health", timeout=1) as response:
            return json.load(response).get("ai_adapter") == "DemoFirstLineAI"
    except (OSError, URLError, ValueError):
        return False


def credentials():
    path = LIVE / "credentials.json"
    if not path.exists():
        values = {f"CORE_TOKEN_{role}": secrets.token_urlsafe(32) for role in CORE_ROLES}
        values["SKYNET_VOICE_PBX_TOKEN"] = secrets.token_urlsafe(32)
        values["SIP_PASSWORD"] = secrets.token_hex(24)
        with path.open("x", encoding="utf-8") as target:
            json.dump(values, target)
    return json.loads(path.read_text(encoding="utf-8"))


def write_pbx(sip_password):
    (LIVE / "pjsip.conf").write_text(f"""[transport-local]
type=transport
protocol=udp
bind=0.0.0.0:{SIP_PORT}
local_net=127.0.0.1/32
external_signaling_address=127.0.0.1
external_signaling_port={SIP_PORT}
external_media_address=127.0.0.1

[skynet-test]
type=endpoint
transport=transport-local
context=skynet-voice-demo
disallow=all
allow=ulaw
auth=skynet-test-auth
aors=skynet-test
direct_media=no
media_address=127.0.0.1
rtp_symmetric=yes
force_rport=yes
rewrite_contact=yes

[skynet-test-auth]
type=auth
auth_type=userpass
username=skynet-test
password={sip_password}

[skynet-test]
type=aor
max_contacts=1
remove_existing=yes
""", encoding="ascii", newline="\n")
    (LIVE / "rtp.conf").write_text(f"[general]\nrtpstart={RTP_START}\nrtpend={RTP_END}\nicesupport=no\n",
                                    encoding="ascii", newline="\n")
    dialplan = (ROOT / "skynet_voice_pbx.conf").read_text(encoding="utf-8")
    dialplan += """
[skynet-voice-operators]
exten => support,1,Goto(skynet-live-operator,s,1)
exten => billing,1,Goto(skynet-live-operator,s,1)
exten => sales,1,Goto(skynet-live-operator,s,1)
exten => business,1,Goto(skynet-live-operator,s,1)
exten => general,1,Goto(skynet-live-operator,s,1)

[skynet-live-operator]
exten => s,1,Answer()
 same => n,Wait(0.5)
 same => n,Playback(/skynet/handoff)
 same => n,Hangup()
"""
    (LIVE / "extensions.conf").write_text(dialplan, encoding="utf-8", newline="\n")
    handoff = LIVE / "handoff.wav"
    if not handoff.exists():
        phrase = "Это тестовая линия оператора. Звонок дошёл."
        handoff.write_bytes(wave_input(speak_pcm(LocalSpeech(), phrase)))
    transfer = LIVE / "transfer.wav"
    if not transfer.exists():
        transfer.write_bytes(wave_input(speak_pcm(LocalSpeech(), TRANSFER_NOTICE)))


def write_phone(sip_password):
    phone = LIVE / "phone" / "MicroSIP.exe"
    if not phone.is_file():
        raise RuntimeError("Распакуй официальный MicroSIP Lite в runtime/skynet-live/phone")
    profile = phone.with_suffix(".ini")
    if not profile.exists():
        profile.write_text(f"""[Settings]
accountId=1
enableLocalAccount=0
updatesInterval=never
crashReport=0
enableSTUN=0
enableLog=0
autoRecording=0
recordingButton=0
vad=0
ec=1
singleMode=1

[Account1]
label=SkyNet 700
server=127.0.0.1:{SIP_PORT}
domain=127.0.0.1:{SIP_PORT}
username=skynet-test
authID=skynet-test
password={sip_password}
transport=udp
ICE=0
publish=0
""", encoding="utf-16")
    return phone


def start_python(name, arguments, folder, env):
    with (LIVE / f"{name}.log").open("a", encoding="utf-8") as log:
        return subprocess.Popen([sys.executable, "-B", "-X", "utf8", *arguments], cwd=folder, env=env,
                                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                creationflags=subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS)


def start_pbx(pbx_token):
    if docker("inspect", "--format", "{{.State.Running}}", PBX, check=False).stdout.strip() == "true":
        return
    env = {**os.environ, "SKYNET_VOICE_PBX_TOKEN": pbx_token,
           "SKYNET_VOICE_AUDIO": f"host.docker.internal:{AUDIO_PORT}",
           "SKYNET_VOICE_HTTP": f"http://host.docker.internal:{PBX_PORT}",
           "SKYNET_VOICE_TRANSFER_PROMPT": "/skynet/transfer"}
    args = ["docker", "run", "--name", PBX, "--rm", "-d", "--pull", "never", "--user", "1000:999",
            "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--publish",
            f"127.0.0.1:{SIP_PORT}:{SIP_PORT}/udp", "--publish",
            f"127.0.0.1:{RTP_START}-{RTP_END}:{RTP_START}-{RTP_END}/udp"]
    for key in ("SKYNET_VOICE_PBX_TOKEN", "SKYNET_VOICE_AUDIO", "SKYNET_VOICE_HTTP", "SKYNET_VOICE_TRANSFER_PROMPT"):
        args.extend(("--env", key))
    for filename in ("pjsip.conf", "extensions.conf", "rtp.conf"):
        source = LIVE / filename
        args.extend(("--mount", f"type=bind,source={source},target=/etc/asterisk/{filename},readonly"))
    for sound in ("handoff.wav", "transfer.wav"):
        args.extend(("--mount", f"type=bind,source={LIVE / sound},target=/skynet/{sound},readonly"))
    args.extend(("--entrypoint", "/usr/sbin/asterisk", IMAGE, "-f"))
    subprocess.run(args, env=env, check=True, stdout=subprocess.DEVNULL, timeout=35)


def start(open_phone):
    LIVE.mkdir(parents=True, exist_ok=True)
    data = credentials()
    phone = write_phone(data["SIP_PASSWORD"])
    core_env = {**os.environ, **{key: data[key] for key in data if key.startswith("CORE_TOKEN_")},
                "CORE_DB": str(LIVE / "core.sqlite3"), "CORE_AUTH_ENABLED": "1", "AI_URL": "",
                "AI_HEALTH_URL": "", "PYTHONPATH": os.pathsep.join((str(ROOT / "runtime" / "team-core-deps"), str(ROOT)))}
    voice_env = {**os.environ, "CORE_TOKEN_VOICE": data["CORE_TOKEN_VOICE"],
                 "SKYNET_VOICE_PBX_TOKEN": data["SKYNET_VOICE_PBX_TOKEN"], "PYTHONPATH": os.pathsep.join(
                     str(ROOT / "runtime" / folder)
                     for folder in ("tera-deps", "tera-intonation-deps", "skynet-deps", "silero-deps",
                                    "supertonic-deps", "tera-assets"))}
    if not core_ready():
        if local_port_open(CORE_PORT):
            raise RuntimeError(f"Порт Core {CORE_PORT} занят другим сервисом")
        start_python("core", ["-m", "uvicorn", "skynet_voice_demo_core:app", "--host", "127.0.0.1", "--port", str(CORE_PORT)],
                     ROOT / "runtime" / "team-core", core_env)
        wait_for(core_ready, 20, "Не запустился Core. Смотри runtime/skynet-live/core.log")
    if not local_port_open(PBX_PORT):
        if local_port_open(AUDIO_PORT):
            raise RuntimeError(f"Порт Voice {AUDIO_PORT} занят другим сервисом")
        start_python("voice", ["skynet_voice.py", "--core-url", CORE_URL, "--audio-port", str(AUDIO_PORT),
                              "--pbx-port", str(PBX_PORT)], ROOT, voice_env)
        wait_for(lambda: local_port_open(PBX_PORT), 55, "Не запустился Voice. Смотри runtime/skynet-live/voice.log")
    if docker("inspect", "--format", "{{.State.Running}}", PBX, check=False).stdout.strip() != "true":
        write_pbx(data["SIP_PASSWORD"])
        start_pbx(data["SKYNET_VOICE_PBX_TOKEN"])
    wait_for(lambda: "Endpoint:  skynet-test " in cli("pjsip show endpoint skynet-test"), 30,
             "Астериск запустился без тестовой линии")
    if open_phone:
        subprocess.Popen([str(phone)], cwd=phone.parent)
        wait_for(lambda: "skynet-test/sip:" in cli("pjsip show contacts"), 20,
                 "MicroSIP не зарегистрировался в тестовой АТС")
    print("SkyNet готов. Набери 700 в MicroSIP.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-phone", action="store_true", help="Start Core, Voice and Asterisk without opening MicroSIP")
    start(open_phone=not parser.parse_args().no_phone)
