"""Transport RAM embedding records to and from illama's mtmd command."""
import base64
from contextlib import contextmanager
import io
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

from standalone_layout import engine_env
from vision_lifecycle import read_frame


@contextmanager
def start_encoder(request, *, resident=False):
    if request.get('kind') != 'mtmd':
        raise ValueError('Unknown encoder adapter')
    args = [request['encoder'], 'vision', '--mmproj', request['weights'],
            '--threads', str(request.get('threads', 8)),
            '--max-tokens', str(request.get('max_tokens', 1024)), '--ram-server']
    if request.get('model'):
        args += ['--model', request['model']]
    if request.get('sve'):
        args += ['--sve-output']
    if request.get('device') == 'cuda':
        args += ['--gpu']
    encoder = subprocess.Popen(args, env=engine_env(), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=sys.stderr, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    try:
        if read_frame(encoder.stdout) != b'READY':
            raise RuntimeError('Image encoder readiness failed')
        yield encoder
    finally:
        if encoder.poll() is None:
            try:
                encoder.stdin.write(b'QUIT\n')
                encoder.stdin.flush()
                encoder.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                encoder.kill()
                encoder.wait(timeout=10)
        for pipe in (encoder.stdin, encoder.stdout):
            if pipe is not None:
                try:
                    pipe.close()
                except OSError:
                    pass


def encode(encoder, images):
    if not isinstance(images, list) or not images:
        raise ValueError('Invalid image count')
    rows = []
    with tempfile.TemporaryDirectory(prefix='illama-image-') as directory:
        path = Path(directory) / 'image'
        for item in images:
            path.write_bytes(base64.b64decode(item, validate=True))
            encoder.stdin.write((str(path) + '\n').encode('utf-8'))
            encoder.stdin.flush()
            row = read_frame(encoder.stdout)
            if row.startswith(b'ERR:'):
                raise RuntimeError(row[4:].decode('utf-8', 'replace'))
            rows.append(row)
    return rows


def write_batch(rows, target):
    target.write(b'SVB1' + struct.pack('<I', len(rows)))
    for row in rows:
        target.write(struct.pack('<Q', len(row)))
        target.write(row)
    target.flush()


def frame(data):
    target = sys.stdout.buffer
    target.write(struct.pack('<Q', len(data)))
    target.write(data)
    target.flush()


def resident_main():
    request = json.loads(sys.stdin.buffer.readline())
    try:
        with start_encoder(request, resident=True) as encoder:
            frame(b'READY')
            for line in sys.stdin.buffer:
                command = json.loads(line)
                if command.get('quit'):
                    break
                target = io.BytesIO()
                write_batch(encode(encoder, command.get('images')), target)
                frame(target.getvalue())
    except Exception as exc:
        frame(('ERR:' + str(exc)).encode('utf-8'))
        raise


def main():
    if '--resident' in sys.argv:
        return resident_main()
    request = json.load(sys.stdin)
    with start_encoder(request) as encoder:
        write_batch(encode(encoder, request.get('images')), sys.stdout.buffer)


if __name__ == '__main__':
    main()
