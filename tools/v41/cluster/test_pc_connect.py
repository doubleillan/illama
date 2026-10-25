"""HTTP UI/worker -> real native TCP stages; small untrained fixture, no downloads."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import secrets
import shutil
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request

from pc_connect import Controller, make_server


def port():
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0)); return s.getsockname()[1]


def call(server, path, body=None, key=None, headers=None):
    h = {'Content-Type': 'application/json'}
    if key: h['X-Illama-Token'] = key
    h.update(headers or {})
    req = urllib.request.Request(f'http://127.0.0.1:{server.server_port}' + path,
        data=json.dumps(body).encode() if body is not None else None, headers=h)
    try:
        with urllib.request.urlopen(req, timeout=50) as r:
            kind = r.headers.get_content_type()
            if kind == 'application/x-ndjson':
                return r.status, [json.loads(line) for line in r if line.strip()]
            data = r.read()
            return r.status, json.loads(data) if kind == 'application/json' else data
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())


def wait(app, wanted, role='front'):
    deadline = time.monotonic() + 45
    while time.monotonic() < deadline:
        s = app.status()[role]
        if s['phase'] in wanted: return s
        if s['phase'] == 'failed': raise AssertionError(s)
        time.sleep(.05)
    raise AssertionError(app.status())


def run(args):
    repo, out = args.repo.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    profiles = repo / 'tools/v41/cluster/profiles'
    fixture = repo / 'test-output/mini-mixed.gguf'
    front_model = args.front_model.resolve() if args.front_model else fixture
    back_model = args.back_model.resolve() if args.back_model else fixture
    exe = args.engine.resolve() if args.engine else repo / 'build-cluster-cpu/ds41_cluster.exe'
    tokenizer = out / 'tokenizer'
    shutil.copytree(repo / 'test-output/client/tokenizer', tokenizer, dirs_exist_ok=True)
    (tokenizer / 'chat_template.jinja').write_text("{% for message in messages %}{{ message.content }} {% endfor %}", encoding='utf-8')
    checks = []
    apps, servers = [], []
    def checked(label): checks.append({'test': label, 'passed': True})
    def ok(server, path, body=None, app=None):
        status, result = call(server, path, body, app.csrf if app else None)
        assert status == 200, (path, status, result)
        return result
    try:
        for name in ('hub', 'worker'):
            app = Controller(out / name, profiles); apps.append(app)
            cfgs = copy.deepcopy(app.saved['profiles'])
            for role, cfg in cfgs.items():
                cfg.update(engine=str(exe), model=str(front_model if role == 'front' else back_model), tokenizer=str(tokenizer), engram=[], split=3,
                           capacity=1024, context=256, batch=8, span=4, threads=2, timeout=5,
                           speculation='off', cpu=not args.cuda, **{'arena-gib': 0, 'slots-gib': 0, 'async-copy': False})
            app.configure({'name': name, 'profiles': cfgs, 'worker': {'bind': '127.0.0.1', 'allow': '127.0.0.1',
                'advertise': '127.0.0.1', 'port': port(), 'engine_port': port()}})
            server = make_server(app, '127.0.0.1', 0); servers.append(server)
            threading.Thread(target=server.serve_forever, daemon=True).start()
        hub, back = apps; hs, bs = servers
        assert b'illama' in ok(hs, '/')
        for asset in ('app.js', 'style.css'): assert ok(hs, '/' + asset)
        assert call(hs, '/api/nodes/save', {}, None)[0] == 403
        assert call(hs, '/api/state', headers={'Origin': 'http://evil.invalid'})[0] == 403
        assert call(hs, '/api/state', headers={'Host': 'evil.invalid'})[0] == 403
        assert call(hs, '/api/config', [], hub.csrf)[0] == 400
        checked('admin-host-origin-csrf-and-body-validation')
        ok(bs, '/api/worker/start', {}, back)
        pair = ok(bs, '/api/worker/pairing', {}, back)
        ws = back.worker_server
        auth = {'Authorization': 'Bearer ' + pair['key']}
        assert call(ws, '/worker/status')[0] == 401
        assert call(ws, '/worker/status', headers=auth | {'Origin': 'http://127.0.0.1'})[0] == 403
        previous = back.saved['worker']['allow']; back.saved['worker']['allow'] = '192.0.2.2'
        assert call(ws, '/worker/status', headers=auth)[0] == 403
        back.saved['worker']['allow'] = previous
        assert call(ws, '/api/config', {}, headers=auth)[0] == 404
        checked('worker-auth-source-ip-and-route-isolation')
        nid = ok(hs, '/api/nodes/save', dict(pair, name='asdasd'), hub)['id']
        another = ok(hs, '/api/nodes/save', dict(pair, name='다른 컴퓨터'), hub)['id']
        state = ok(hs, '/api/state')
        assert len(state['nodes']) == 2 and pair['key'] not in json.dumps(state)
        ok(hs, '/api/nodes/save', {'id': another, 'name': '작업실 PC', 'url': pair['url']}, hub)
        assert hub.node(another)['key'] == pair['key']
        assert ok(hs, '/api/nodes/check', {'id': another}, hub)['online']
        assert call(hs, '/api/nodes/save', dict(pair, url='http://u:p@127.0.0.1:1'), hub.csrf)[0] == 400
        assert call(hs, '/api/nodes/save', dict(pair, url='http://127.0.0.1:1/redirect'), hub.csrf)[0] == 400
        checked('multiple-pcs-edit-preserve-secret-probe-and-url-validation')
        # Removed admin generation endpoints must stay removed. Model lifecycle and
        # inference belong to the app API; the worker listener stays alive on unload.
        assert call(hs, '/api/session/start', {'id': nid}, hub.csrf)[0] == 404
        assert call(hs, '/api/session/command', {'action': 'reset'}, hub.csrf)[0] == 404
        checked('removed-admin-inference-routes-stay-removed')
        hub.last_node_id=nid
        ok(hs, '/v1/illama/load', {'model':hub.api.model})
        wait(hub, {'ready'})
        assert hub.status()['front']['node_id']==nid
        assert call(ws, '/worker/stop', {'session': 'x'*32}, headers=auth)[0]==409
        assert call(hs, '/api/nodes/delete', {'id':nid}, hub.csrf)[0]==409
        front_pid,back_pid=hub.front.proc.pid,back.back.proc.pid
        time.sleep(6)
        assert hub.front.proc.poll() is None and back.back.proc.poll() is None
        checked('loaded-idle-session-survives-timeout')
        model=hub.api.info()['model']
        request={'model':model,'messages':[{'role':'user','content':'좋은 아침'}],'max_tokens':3,'stream':False}
        response=ok(hs,'/v1/chat/completions',request)
        assert response['choices'] and response['usage']['completion_tokens']>0,response
        tokens=response['usage']['completion_tokens']
        assert hub.front.proc.pid==front_pid and back.back.proc.pid==back_pid
        checked('app-api-generation-with-existing-native-processes')
        hub.front.guard.acquire()
        try:
            assert call(hs,'/v1/chat/completions',request)[0]!=200
        finally: hub.front.guard.release()
        assert hub.front.proc.pid==front_pid and back.back.proc.pid==back_pid
        checked('busy-command-refused-without-unloading')
        ok(hs,'/v1/illama/unload',{'model':hub.api.model})
        assert hub.front is None and back.back is None
        assert call(ws,'/worker/status',headers=auth)[0]==200
        assert call(hs,'/v1/models')[0]==200
        checked('model-unload-preserves-manager-api-and-worker-listener')
        # Reverse orientation is an internal coordinator operation. Exercise the
        # public app API after it is ready, without resurrecting removed UI routes.
        hub.start_front(nid,'back');wait(hub,{'ready'})
        assert hub.front is None and hub.back.proc.poll() is None and back.front.proc.poll() is None
        reverse=ok(hs,'/v1/chat/completions',request)
        assert reverse['choices'][0]['message']==response['choices'][0]['message']
        ok(hs,'/v1/illama/unload',{'model':hub.api.model})
        assert hub.back is None and back.front is None
        checked('reverse-role-app-api-and-model-unload')
        # A model with different bytes must never be connected to the local stage.
        altered = out / 'different.gguf'; altered.write_bytes(fixture.read_bytes() + b'changed')
        back.saved['profiles']['back']['model'] = str(altered)
        hub.start_front(nid, 'front')
        failed = wait(hub, {'failed'})
        assert 'SHA-256' in failed['error'], failed
        assert hub.front is None or hub.front.proc.poll() is not None
        hub.stop_front()
        back.saved['profiles']['back']['model'] = str(back_model)
        checked('model-hash-mismatch-rejected-before-front-load')
        back.saved['profiles']['back']['split'] = 2
        hub.start_front(nid, 'front')
        assert '설정' in wait(hub, {'failed'})['error']
        hub.stop_front()
        back.saved['profiles']['back']['split'] = 3
        wait(hub, {'idle'})
        checked('incompatible-partition-preflight')
        entered, release = threading.Event(), threading.Event()
        original = hub.digest
        def delayed(cfg):
            entered.set(); release.wait(10); return original(cfg)
        hub.digest = delayed
        hub.start_front(nid, 'front')
        assert entered.wait(5)
        hub.stop_front()
        release.set(); hub.front_job.join(5); hub.digest = original
        assert hub.front is None and hub.front_state['phase'] == 'idle' and back.back_state['phase'] == 'idle'
        checked('cancel-during-preparation-does-not-launch-later')
        ok(hs, '/api/nodes/delete', {'id': nid}, hub)
        assert len(hub.saved['nodes']) == 1
        ok(bs, '/api/worker/stop', {}, back)
        checked('registry-delete-and-worker-listener-stop')
        for server in servers: server.shutdown(); server.server_close()
        servers.clear()
        for app in apps: app.close()
        apps.clear()
        reopened = Controller(out / 'hub', profiles); apps.append(reopened)
        assert len(reopened.saved['nodes']) == 1 and reopened.node(another)['key'] == pair['key']
        assert not reopened.worker_server and reopened.front_state['phase'] == 'idle'
        checked('registry-persists-without-automatic-runtime-start')
        report = {'checks': checks, 'backend': 'cuda' if args.cuda else 'cpu', 'real_native_engine': True,
                  'physical_remote_pc_tested': False, 'trained_model_tested': False, 'compact_stage_files': bool(args.front_model and args.back_model), 'tokens': tokens}
        (out / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        print(json.dumps(report, ensure_ascii=False, indent=2))
    finally:
        for server in servers: server.shutdown(); server.server_close()
        for app in apps: app.close()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--repo', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--engine', type=Path)
    p.add_argument('--cuda', action='store_true')
    p.add_argument('--front-model', type=Path)
    p.add_argument('--back-model', type=Path)
    run(p.parse_args())
