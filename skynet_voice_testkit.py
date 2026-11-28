"""Local SIP rehearsal settings."""

import time
from pathlib import Path


ROOT = Path(__file__).resolve().parent
IMAGE = "ghcr.io/andrius/asterisk@sha256:d4aa1629e92b24e42c3b4555db8e3b2b54eca29e2c9ce7a56653d4257381e3c4"

PJSIP = """[transport-local]
type=transport
protocol=udp
bind=127.0.0.1:5060

[probe-phone]
type=endpoint
transport=transport-local
context=skynet-demo
disallow=all
allow=ulaw
aors=probe-phone
from_user=probe-phone
direct_media=no

[probe-phone]
type=aor
contact=sip:127.0.0.1:5060
"""


def wait_for(callback, timeout, error):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = callback()
        if result:
            return result
        time.sleep(0.25)
    raise RuntimeError(error)


def port(sock):
    sock.bind(("127.0.0.1", 0))
    return sock.getsockname()[1]
