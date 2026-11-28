"""Real Voice CoreClient -> existing HTTPAI-backed Core. Synthetic test data only."""
import argparse
import json
import os
from urllib.request import ProxyHandler, build_opener
from uuid import uuid4

from skynet_voice import CoreClient, VoiceSession


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--create-test-card', action='store_true', help='Creates one synthetic billing card in the current demo DB')
    args = parser.parse_args()
    url = os.getenv('CORE_BASE_URL', 'http://127.0.0.1:8000')
    with build_opener(ProxyHandler({})).open(url+'/health', timeout=5) as r:
        health = json.load(r)
    require(health.get('ai_adapter') == 'HTTPAI', f'Unexpected Core adapter: {health.get("ai_adapter")}')
    print('Core adapter: HTTPAI')
    with build_opener(ProxyHandler({})).open(url+'/health/ready', timeout=5) as r:
        ready = json.load(r)
    require(ready.get('checks', {}).get('ai') == 'ok', 'AI readiness not confirmed')
    core = CoreClient(url, os.getenv('CORE_TOKEN_VOICE', ''))
    session = VoiceSession(core, str(uuid4()))
    print('Synthetic call_id:', session.call_id, flush=True)
    try:
        reply = session.begin()
        print('call.started:', reply.state, reply.action, reply.text, flush=True)
        require(reply.action == 'listen', 'Expected greeting/listen')
        reply = session.turn('speech.final', text='Не прошел платеж')
        print('speech.final:', reply.state, reply.action, reply.text, flush=True)
        require(reply.state == 'confirm' and bool(reply.confirmation_id), 'Expected confirmation before card creation')
        if args.create_test_card:
            reply = session.turn('speech.final', text='Да')
            print('speech.final:', reply.state, reply.action, reply.text, flush=True)
            require(reply.action == 'handoff_ready' and reply.department == 'billing' and bool(reply.request_id), 'Expected billing handoff')
            session.media_result(reply)
            print('Synthetic request_id:', reply.request_id, flush=True)
            print('PBX route:', session.route(), flush=True)
        else:
            print('No consent sent; no confirmed card should be created.', flush=True)
    finally:
        session.finish()
    print('PASS: Voice CoreClient integration (no live audio or actual transfer tested).')


if __name__ == '__main__':
    main()
