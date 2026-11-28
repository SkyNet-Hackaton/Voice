"""Local, isolated demo PBX credentials and config; never commit runtime/."""
import os
import secrets
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUN = ROOT / 'runtime' / 'voice-linux'
RUN.mkdir(mode=0o700, parents=True, exist_ok=True)


def save_private(path, text):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, 'w', encoding='utf-8') as f:
        os.fchmod(f.fileno(), 0o600)
        f.write(text)


credentials = RUN / 'voice.env'
if not credentials.exists():
    save_private(credentials, f'SKYNET_VOICE_PBX_TOKEN={secrets.token_urlsafe(32)}\n'
                 f'SIP_PASSWORD={secrets.token_hex(24)}\nVOICE_UID={os.getuid()}\n')
values = dict(line.split('=', 1) for line in credentials.read_text().splitlines() if line)
password = values['SIP_PASSWORD']
if not password.isalnum():
    raise ValueError('Invalid local SIP password')
save_private(RUN / 'pjsip.conf', f'''[transport-local]
type=transport
protocol=udp
bind=127.0.0.1:15060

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
bind_rtp_to_media_address=yes
rtp_symmetric=yes
force_rport=yes
rewrite_contact=yes

[skynet-test-auth]
type=auth
auth_type=userpass
username=skynet-test
password={password}

[skynet-test]
type=aor
max_contacts=1
remove_existing=yes
''')
save_private(RUN / 'rtp.conf', '[general]\nrtpstart=22000\nrtpend=22019\nicesupport=no\n')
dialplan = (ROOT / 'skynet_voice_pbx.conf').read_text(encoding='utf-8')
dialplan += '\n[skynet-voice-operators]\n'
for department in ('support','billing','sales','business','general'):
    dialplan += f'exten => {department},1,Goto(skynet-linux-test-operator,s,1)\n'
dialplan += '''\n[skynet-linux-test-operator]
exten => s,1,Answer()
 same => n,Wait(0.5)
 same => n,Playback(/skynet/handoff)
 same => n,Hangup()
'''
save_private(RUN / 'extensions.conf', dialplan)
print('Local PBX configuration ready; credentials in runtime/voice-linux/voice.env')
