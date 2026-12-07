"""A llama.cpp model's layers across PCs: the stages before the last run as `illama stage --kind llama` processes (on
this PC or on registered workers), the last layers in this PC's `illama serve --stage-prev`, which keeps the
tokenizer, the chat template, the sampling and the API (engines.LlamaBackend).

The layout is the one saved on the layer placement screen (pc_connect.layer_layout): rows {pc, start, end, memory,
gpu}, 0 to the last layer once each.  Nothing is placed automatically; the last row must be this PC (it serves the
API).  Each PC runs its rows from its own copy of the model (the whole file, or a stage file cut with `illama slice`):
the stages check at their handshake that all of them hold the same model (its file name and size, or the whole
model's for a stage file) - nothing about a model file crosses the network.

A row may name its own model (a catalog id on its PC): the chain then mixes files ("chimera": a fine-tune's early
layers in BF16, the base model's late ones in IQ3, say).  The stages run with --mix: their handshake only warns about
another file or architecture, and what does not fit (a hidden width, a token outside a vocabulary) stops the chain
when it runs, with the reason.

The stages authenticate with a key made for the session (MOE_CLUSTER_KEY of each process).  Every row of one PC runs
in one process listening on the PC's compute port (the worker's engine_port, 19441 by default), on the PC's worker
address: use Tailscale addresses only.  A stage connects to the next one as HOST:PORT#ID, the ID being the next row's
place in the chain, so a layout may put any number of rows on a PC with one port (and one firewall rule) for all.
"""
import os
import re
import struct
import subprocess
import threading
import time
from pathlib import Path

import standalone_layout as layout
import preset_resources
import local_execution
import json
import ram_reserve


class StageError(Exception):
    pass


def log_tail(path, limit):
    """A bounded UTF-8 diagnostic tail, using the EOF observed when opened."""
    with open(path, 'rb') as stream:
        end = os.fstat(stream.fileno()).st_size
        start = max(0, end - (4 * limit + 4))
        stream.seek(start)
        text = stream.read(end - start).decode('utf-8', 'replace')
    return text.replace('\r\n', '\n').replace('\r', '\n')[-limit:]


class ReadinessLog:
    """Incremental marker scan; bounded work per poll and no persistent file handle."""
    marker = b'waiting for the previous stage'
    chunk_size = 65536
    poll_bytes = 4 * chunk_size

    def __init__(self, path):
        self.path, self.identity, self.offset, self.carry = path, None, 0, b''

    def ready(self, process, deadline):
        with open(self.path, 'rb') as stream:
            stat = os.fstat(stream.fileno())
            identity = (stat.st_dev, stat.st_ino)
            if identity != self.identity or stat.st_size < self.offset:
                self.offset, self.carry = 0, b''
            self.identity = identity
            end = min(stat.st_size, self.offset + self.poll_bytes)
            stream.seek(self.offset)
            while self.offset < end:
                chunk = stream.read(min(self.chunk_size, end - self.offset))
                if not chunk: break
                self.offset += len(chunk)
                data = self.carry + chunk
                if self.marker in data: return True
                self.carry = data[-(len(self.marker) - 1):]
                if process.poll() is not None or time.monotonic() > deadline: break
        return False


def gguf_meta(path, keys, *, read_arrays=False):
    """Read requested GGUF header scalars, and numeric arrays when opted in; no tensor payload."""
    found = {}
    with open(path, 'rb') as f:
        if f.read(4) != b'GGUF': raise StageError(f'{path}: not a GGUF file')
        r = lambda fmt: struct.unpack('<' + fmt, f.read(struct.calcsize('<' + fmt)))[0]
        s = lambda: f.read(r('Q')).decode('utf-8', 'replace')
        sizes = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}
        r('I'); r('Q')
        for _ in range(r('Q')):
            key, t = s(), r('I')
            if t == 8: value = s()
            elif t == 9:
                et, n = r('I'), r('Q')
                if read_arrays and key in keys and et in sizes:
                    if n > 1048576: raise StageError('requested GGUF array exceeds bounded header read')
                    size = n * struct.calcsize('<' + sizes[et])
                    raw = f.read(size)
                    if len(raw) != size: raise StageError('truncated requested GGUF array')
                    found[key] = list(struct.unpack('<' + str(n) + sizes[et], raw)) if n else []
                    continue
                for _ in range(n):
                    if et == 8: f.seek(r('Q'), 1)
                    else: f.seek(struct.calcsize('<' + sizes[et]), 1)
                continue
            else: value = struct.unpack('<' + sizes[t], f.read(struct.calcsize('<' + sizes[t])))[0]
            if key in keys: found[key] = value
    return found


def model_facts(path):
    """layer count (without MTP blocks), identity (as the stages compare it) and a stage file's own range"""
    path = Path(path)
    arch = gguf_meta(path, {'general.architecture'}).get('general.architecture')
    m = gguf_meta(path, {f'{arch}.block_count', f'{arch}.nextn_predict_layers', 'illama.stage.source', 'illama.stage.lo', 'illama.stage.hi'})
    layers = int(m.get(f'{arch}.block_count', 0)) - int(m.get(f'{arch}.nextn_predict_layers', 0) or 0)
    identity = m.get('illama.stage.source') or f'{path.name}:{path.stat().st_size}'
    stage = (m['illama.stage.lo'], m['illama.stage.hi']) if 'illama.stage.lo' in m else None
    return {'arch': arch, 'layers': layers, 'identity': identity, 'stage': stage}


def stage_rows(model, rows, kind='llama', moe_tier=None):
    """the --rows file of one PC's stage process: ID, LO:HI, the next stage (or the end of the chain: llama.cpp's
    gives its rows back to the server, hidden-out; a DeepSeek chain ends with the head, last), the model file, and
    the row's own options (llama.cpp: --gpu N, that GPU, or --gpu -1, the CPU and RAM only; DeepSeek: row['args'])"""
    lines = []
    for r in rows:
        place = r.get('args')
        if not place:
            if moe_tier in ('moe', 'dense', 'tier', 'vram') or any(k in r for k in ('structure','expert_placement','engram','expert_rank','execution_settings')):
                from engines import gguf_header
                target_path = r.get('path') or model
                place=preset_resources.quote_args(preset_resources.llama_row_args(r,gguf_header(target_path) or {},target_path,moe_tier=moe_tier))
            else:place=f"--gpu-layers 99 --gpu {int(r.get('gpu',0))}" if r['memory']=='gpu' else '--gpu -1'
        path = str(r.get('path') or model)
        if '\t' in path or '\n' in path or '\t' in place: raise StageError('a model path holds a tab or a line break')
        end = 'last' if kind == 'moe' else 'hidden-out'
        lines.append('\t'.join([str(r['id']), f"{r['start']}:{r['end']}", r.get('next') or end, path, place]))
    return '\n'.join(lines) + '\n'


def stage_command(server, rows_file, bind, port, options):
    """one PC's stage process: every row in rows_file, all listening on bind:port.  options['kind'] 'moe': DeepSeek's
    own engine, with options['engine_args'] (its profile's) and options['exe']"""
    if options.get('routes_only'):
        return [str(server), 'stage', '--routes-only', '--bind', bind, '--port', str(port),
                '--timeout', str(options.get('timeout', 1800))]
    if options.get('kind') == 'moe':
        return [str(options.get('exe') or server), 'stage', '--kind', 'moe', '--rows', str(rows_file), '--bind', bind, '--port', str(port)] + \
               list(options['engine_args']) + ['--timeout', str(options.get('timeout', 1800))]
    cmd = [str(server), 'stage', '--kind', 'llama', '--rows', str(rows_file),
           '--context', str(options['context']), '--batch', str(options['batch']), '--bind', bind, '--port', str(port),
           '--flash-attn', options.get('flash_attn', 'auto')]
    if options.get('threads'): cmd += ['--threads', str(options['threads'])]
    cmd += ['--cache-ram-floor-bytes',str(ram_reserve.reserve_bytes(options))]
    if options.get('mix'): cmd += ['--mix']   # rows of other model files: warn, do not refuse
    if options.get('rollback'): cmd += ['--rollback', str(options['rollback'])]   # the server's draft size
    for flag in ('cache_k', 'cache_v'):   # the server's KV precision, so the early layers compute as on one PC
        if options.get(flag): cmd += ['--cache-type-' + flag[-1], options[flag]]
    # the stages start together: one may wait this long for the next one to finish loading
    cmd += ['--timeout', str(options.get('timeout', 1800))]
    return cmd


def placement_environment(row, environment):
    env = dict(environment)
    env['CUDA_VISIBLE_DEVICES'] = str(row.get('gpu', 0)) if row['memory'] == 'gpu' else '-1'
    return env


class Stages:
    """The stage processes one PC runs for a session (a worker's, or this PC's own rows)."""
    def __init__(self, server, data):
        self.server, self.data = Path(server), Path(data)
        self.session, self.procs, self.error = None, [], ''
        self.lock = threading.RLock()
        self.loading = threading.Event()
        self.details, self.rows = None, {}
        self.ram_guards = []

    def active(self):
        return self.loading.is_set() or any(p.poll() is None for p, _ in tuple(self.procs))

    def record_exit(self):
        if self.error:
            return
        for process, log in self.procs:
            code = process.poll()
            if not code:
                continue
            self.error = f'스테이지 PID {process.pid} 종료 코드 0x{code & 0xFFFFFFFF:08X} ({log.name})'
            try:
                lines = [line for line in log_tail(log, 8192).splitlines() if line.startswith(('stage: ', 'MoeFileBlobs: '))]
                if lines:
                    self.error += '\n' + '\n'.join(lines[-4:])[-1500:]
            except OSError:
                pass
            return

    def status(self):
        with self.lock:
            self.record_exit()
            alive = [p.poll() is None for p, _ in self.procs]
            return {'session': self.session, 'stages': len(self.procs), 'alive': sum(alive),
                    'loading': self.loading.is_set(), 'error': self.error}

    def start(self, session, key, model, identity, rows, bind, options, timeout=600):
        """rows: [{id, start, end, memory, gpu, port, next}] in layer order, one port for all; one process loads them all
        (a stage connects to the next one only when the chain is first used, and waits for it).  Returns when it listens."""
        if not isinstance(key, str) or len(key) < 32: raise StageError('the session key is missing')
        if not options.get('mix') and not options.get('routes_only'):
            facts = model_facts(model)
            if facts['identity'] != identity:
                raise StageError(f'this PC holds a different model ({facts["identity"]}, the session runs {identity})')
        with self.lock:
            details = (key, identity, None if options.get('mix') else str(model), dict(options), bind)
            if self.session == session:
                if self.details != details: raise StageError('this stage session has different settings or credentials')
                if any(p.poll() is not None for p, _ in self.procs):
                    raise StageError('a stage exited; stop and restart the whole session')
            else:
                if self.active(): raise StageError('another session runs these stages')
                self.stop()
                self.session, self.details, self.error = session, details, ''
            self.loading.set()
            try:
                self.data.mkdir(parents=True, exist_ok=True)
                wanted = {r['id']: dict(r) for r in rows}
                if self.procs:
                    if self.rows != wanted: raise StageError('this stage session already runs other rows')
                    return self.status()
                ports = {r['port'] for r in rows} if rows else ({options['route_port']} if options.get('routes_only') else set())
                if len(ports) != 1: raise StageError('the rows of one PC share one port')
                port = ports.pop()
                ranges = ', '.join(f"{r['start']}-{r['end'] - 1}" for r in rows)
                rows_file = self.data / f"illama-stage-{port}-{session[:8]}.rows"
                rows_file.write_text(stage_rows(model, rows, options.get('kind', 'llama'), moe_tier=options.get('moe-tier')), encoding='utf-8')
                # engine_env: the CUDA runtime in illama\runtime\cuda on PATH - without it a PC with no CUDA toolkit
                # installed ends the stage at once (0xC0000135, missing DLL) and the log stays empty.  Each row picks
                # its own device (--gpu), so the process sees every GPU.
                env = dict(layout.engine_env(performance=options.get('performance')), MOE_CLUSTER_KEY=key)
                env.pop('CUDA_VISIBLE_DEVICES', None)
                import reasoning_cache
                reasoning_cache.tidy(self.data / 'prefixes')
                env['ILLAMA_REASONING_PREFIX_DIR'] = str(reasoning_cache.native_directory(self.data / 'prefixes'))
                log = self.data / f"illama-stage-{port}-{session[:8]}.log"
                with log.open('w', encoding='utf-8') as out:
                    p = subprocess.Popen(stage_command(self.server, rows_file, bind, port, options),
                                         stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, env=env,
                                         creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
                    layout.contain_process(p)
                self.procs.append((p, log))
                self.ram_guards.append(ram_reserve.attach(p, ram_reserve.process_options(options, rows), self.data))
                self.rows = wanted
                deadline = time.monotonic() + timeout
                readiness = ReadinessLog(log)
                while True:
                    if readiness.ready(p, deadline): break
                    if p.poll() is not None or time.monotonic() > deadline:
                        raise StageError(f"layers {ranges}: " + (log_tail(log, 1500) or 'the stage did not start' +
                                         (f' (exit code 0x{p.returncode & 0xFFFFFFFF:08X})' if p.returncode is not None else '')))
                    time.sleep(.2)
            except Exception as exc:
                self.error = str(exc)
                self.stop(keep_error=True)
                raise
            finally:
                self.loading.clear()
            return self.status()

    def stop(self, session=None, keep_error=False):
        with self.lock:
            if session is not None and self.session not in (None, session): raise StageError('another session runs these stages')
            self.record_exit()
            keep_error = keep_error or bool(self.error)
            for p, _ in self.procs:
                if p.poll() is None: p.terminate()
            for p, _ in self.procs:
                try: p.wait(timeout=20)
                except subprocess.TimeoutExpired: p.kill(); p.wait(timeout=10)
            for pid in self.ram_guards:
                ram_reserve.release(pid)
            self.ram_guards = []
            self.procs, self.session = [], None
            self.details, self.rows = None, {}
            self.loading.clear()
            if not keep_error: self.error = ''
            return self.status()


class Chain:
    """On the PC that serves the API: the saved layout's rows before the last, started on their PCs - or every row, when
    the last one is on another PC: this PC's server then holds only the output head (layers N:N), as DeepSeek's first
    stage takes the last stage's result back (the order stays the user's)."""
    def __init__(self, rows, local, remote_start, remote_stop, address_of, port_of, resolve=lambda model_id: None, free_order=False,
                 reserved=lambda pc: ()):
        """rows: the layout; local: this PC's Stages and run(rows) for them; remote_start(pc, payload) / remote_stop(pc,
        session): a worker's stage routes; address_of(pc): the address the other PCs reach it at; port_of(pc): its
        compute port; resolve(model_id): a catalog model's file on this PC (rows naming their own model)"""
        if not rows: raise StageError('the execution chain has no rows')
        self.free_order = free_order
        self.head_only = rows[-1]['pc'] != 'local' or any(
            any(k in r for k in ('structure','expert_placement','engram'))
            or r.get('expert_rank') not in (None, '', 'auto', 'none')
            for r in rows
        )
        self.rows, self.local = local_execution.coalesce(rows), local
        self.embedded=False
        self.remote_start, self.remote_stop, self.address_of, self.port_of = remote_start, remote_stop, address_of, port_of
        self.reserved = reserved   # reserved(pc): ports the PC's manager listens on (its worker and app API), never a stage's
        self.resolve = resolve
        self.session, self.started = None, []
        self.lifecycle_lock = threading.RLock()
        self.stopped = threading.Event()
        self.starting = False
        self.cleanup_errors = {}

    def local_healthy(self):
        """A surviving sampler does not prove its separate layer processes live."""
        if 'local' not in getattr(self, 'started', ()):
            return True  # embedded rows share the sampler process itself
        local=self.local
        processes=tuple(local.procs)
        return (local.session==self.session and not local.loading.is_set()
                and bool(processes) and all(p.poll() is None for p,_ in processes))

    def plan(self):
        """the earlier rows with their id (place in the chain), their PC's port and the next stage (HOST:PORT#ID)"""
        earlier, ports = [dict(r) for r in (self.rows if self.head_only else self.rows[:-1])], {}
        for i, r in enumerate(earlier):
            if r['pc'] not in ports:
                ports[r['pc']] = self.port_of(r['pc'])
                if ports[r['pc']] in set(self.reserved(r['pc'])):
                    raise StageError(f"the compute port {ports[r['pc']]} of {r['pc']} is one of its manager's own ports")
            r['id'], r['port'] = i, ports[r['pc']]
        for i, r in enumerate(earlier):
            nxt = earlier[i + 1] if i + 1 < len(earlier) else None
            r['next'] = f"{self.address_of(nxt['pc'])}:{nxt['port']}#{nxt['id']}" if nxt else None
        return earlier

    def server_layers(self):
        """--layers LO:HI of this PC's server: the last row's, or only the output head (N:N) after a last row elsewhere"""
        end = self.rows[-1]['end']
        return f"{end}:{end}" if self.head_only else f"{self.rows[-1]['start']}:{end}"

    def server_placement(self):
        """where this PC's server computes: the last row's device, or (head only) this PC's first row's, else GPU 0"""
        if not self.head_only: return dict(self.rows[-1])
        own = next((r for r in self.rows if r['pc'] == 'local'), None)
        return ({'memory':own['memory'],'gpu':own.get('gpu',0)} | ({'engram':own['engram']} if 'engram' in own else {})) if own else {'memory':'gpu','gpu':0}

    def mixed(self, model_id):
        """rows naming another model than the layout's: the chain mixes files"""
        return self.free_order or any(r.get('model') not in (None, '', model_id) for r in self.rows)

    def server_model(self, model_id):
        """the model this PC's server loads: the last row's own, or the layout's"""
        return self.rows[-1].get('model') or model_id

    def endpoints(self):
        """(--stage-prev HOST:PORT or None, --layers LO:HI) of this PC's server: known before anything starts"""
        rows = self.plan()
        prev = f"{self.address_of(rows[0]['pc'])}:{rows[0]['port']}#{rows[0]['id']}" if rows else None
        return prev, self.server_layers()

    def route_endpoint(self):
        rows = self.plan()
        if not rows: return None
        # Local chains need the same direct result route as cross-PC chains.
        # Otherwise the final hidden payload is relayed through every earlier row.
        # Rendezvous at the final existing stage listener. In particular, an
        # API-only head connects outward to a remote listener rather than
        # requiring a fresh inbound connection to its own PC.
        pc = rows[-1]['pc']
        port = self.port_of(pc)
        if port in set(self.reserved(pc)): raise StageError("the route PC's compute port is reserved by its manager")
        return f"{self.address_of(pc)}:{port}"

    def embed(self, local_model, options):
        """This PC's stage rows live in the API/sampler process, including the first row."""
        own=[r for r in self.plan() if r['pc']=='local']
        if not own:return None
        for r in own:
            r['path']=self.resolve(r.get('model')) or local_model
        self.local.data.mkdir(parents=True,exist_ok=True)
        import hashlib
        name=hashlib.sha256(json.dumps(own,sort_keys=True).encode()).hexdigest()[:20]
        rows_file=self.local.data/('embedded-'+name+'.rows');rows_file.write_text(stage_rows(local_model,own,moe_tier=options.get('moe-tier')),encoding='utf-8')
        command=stage_command(self.local.server,rows_file,self.address_of('local'),self.port_of('local'),dict(options,mix=self.mixed('')))
        config=rows_file.with_suffix('.args');config.write_text(preset_resources.quote_args(command[2:]),encoding='utf-8')
        self.embedded=True
        return str(config)

    def start(self, session, key, model_id, identity, local_model, options):
        """start every earlier stage, all PCs at once; returns (--stage-prev HOST:PORT, --layers LO:HI of this PC's server)"""
        with self.lifecycle_lock:
            if self.stopped.is_set(): raise StageError('the stage session was stopped')
            self.starting = True
        try:
            return self.start_stages(session, key, model_id, identity, local_model, options)
        finally:
            with self.lifecycle_lock: self.starting = False

    def start_stages(self, session, key, model_id, identity, local_model, options):
        if self.stopped.is_set(): raise StageError('the stage session was stopped')
        rows = self.plan()
        options = dict(options, mix=self.mixed(model_id))
        for r in rows:
            if r['pc'] == 'local' and r.get('model') not in (None, '', model_id):
                path = self.resolve(r['model'])
                if not path: raise StageError(f"this PC has no model {r['model']}")
                r['path'] = path
        # every PC's rows at once (a stage connects to the next one when the chain is first used, and waits for it)
        groups = {}
        for r in rows: groups.setdefault(r['pc'], []).append(r)
        if self.embedded:groups.pop(getattr(self,"sampler_pc","local"),None)
        with self.lifecycle_lock:
            # Planning can wait for a worker's status while the sampler fails locally.
            if self.stopped.is_set(): raise StageError('the stage session was stopped')
            self.session, self.started = session, list(groups)
        errors = []
        def run(pc, group):
            try:
                if self.stopped.is_set(): return
                if pc == 'local':
                    own_options = options if group else dict(options, routes_only=True, route_port=self.port_of('local'))
                    self.local.start(session, key, local_model, identity, group, self.address_of('local'), own_options)
                else:
                    self.remote_start(pc, {'session': session, 'key': key, 'model': model_id, 'identity': identity,
                                           'rows': group, 'options': options})
            except Exception as exc: errors.append(exc)
            finally:
                # A stop may arrive before the worker receives this start request.
                # Once that request finishes, repeat the session-scoped cleanup.
                if self.stopped.is_set(): self.stop_pc(pc, session)
        threads = [threading.Thread(target=run, args=item, daemon=True) for item in groups.items()]
        for t in threads: t.start()
        for t in threads: t.join()
        if errors:
            self.stop()
            raise errors[0]
        if self.stopped.is_set(): raise StageError('the stage session was stopped')
        if not rows:return None, self.server_layers()
        first = rows[0]
        return f"{self.address_of(first['pc'])}:{first['port']}#{first['id']}", self.server_layers()

    def stop_pc(self, pc, session):
        try:
            if pc == 'local': self.local.stop(session)
            else: self.remote_stop(pc, session)
        except Exception as error:
            with self.lifecycle_lock:
                # An earlier stop may have succeeded before the start arrived.
                if pc not in self.started: self.started.append(pc)
                self.cleanup_errors[pc] = str(error)
            return
        with self.lifecycle_lock:
            if pc in self.started: self.started.remove(pc)
            self.cleanup_errors.pop(pc, None)

    def cleanup_pending(self):
        with self.lifecycle_lock: return self.starting or bool(self.started)

    def stop(self):
        with self.lifecycle_lock:
            self.stopped.set()
            started, session = tuple(self.started), self.session
        for pc in reversed(started): self.stop_pc(pc, session)


def valid_rows(rows):
    """worker side: the rows a central PC asks this PC to run"""
    if not isinstance(rows, list) or not 1 <= len(rows) <= 256: raise StageError('invalid stage rows')
    for r in rows:
        if not isinstance(r, dict) or not all(isinstance(r.get(k), int) for k in ('id', 'start', 'end', 'port')) or r['end'] <= r['start']:
            raise StageError('invalid stage row (this PC needs the update that runs all of its rows in one process)')
        if r.get('memory') not in ('gpu', 'ram') or not (1024 <= r['port'] <= 65535) or not 0 <= r['id'] < 1024: raise StageError('invalid stage row')
        if not isinstance(r.get('gpu', 0), int) or not 0 <= r.get('gpu', 0) < 64: raise StageError('invalid stage row')
        if r.get('next') is not None and not (isinstance(r['next'], str) and re.fullmatch(r'\d{1,3}(\.\d{1,3}){3}:\d{2,5}#\d{1,4}', r['next'])):
            raise StageError('the next stage must be an IPv4 address, port and stage id')
        if r.get('model') is not None and not (isinstance(r['model'], str) and len(r['model']) <= 300):
            raise StageError('invalid model of a stage row')
        preset_resources.checked(r)
        r.pop('path', None)   # a file path is this PC's to choose, from its catalog
    return rows
