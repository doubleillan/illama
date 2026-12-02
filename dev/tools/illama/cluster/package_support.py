"""Windows release dependency and manifest helpers (no compiler tools required)."""
from pathlib import Path
import hashlib
import json
import mmap
import os
import struct
from package_client import copy_file


def pe_imports(path):
    """Read normal and delay-load DLL imports without loading the executable."""
    with Path(path).open('rb') as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as data:
        if data[:2] != b'MZ': return []
        pe = struct.unpack_from('<I', data, 0x3c)[0]
        if data[pe:pe+4] != b'PE\0\0': raise ValueError('Invalid PE: ' + str(path))
        sections, optional_size = struct.unpack_from('<H', data, pe+6)[0], struct.unpack_from('<H', data, pe+20)[0]
        optional = pe + 24
        magic = struct.unpack_from('<H', data, optional)[0]
        directory = optional + (112 if magic == 0x20b else 96)
        image_base = struct.unpack_from('<Q' if magic == 0x20b else '<I', data, optional+(24 if magic == 0x20b else 28))[0]
        spans = []
        for index in range(sections):
            start = optional + optional_size + index*40
            size, va, raw_size, raw = struct.unpack_from('<IIII', data, start+8)
            spans.append((va, va+max(size, raw_size), raw))
        def offset(rva):
            for a, b, raw in spans:
                if a <= rva < b: return raw+rva-a
            raise ValueError('Invalid PE RVA: ' + str(path))
        def name(rva):
            start = offset(rva); end = data.find(b'\0', start, start+1024)
            if end < 0: raise ValueError('Invalid PE import: ' + str(path))
            return data[start:end].decode('ascii').lower()
        result = set()
        for index, width in ((1, 20), (13, 32)):
            rva, size = struct.unpack_from('<II', data, directory+index*8)
            if not rva: continue
            start = offset(rva)
            for entry in range(start, start+size, width):
                values = struct.unpack_from('<'+'I'*(width//4), data, entry)
                if not any(values): break
                target = values[3] if index == 1 else values[1]
                if index == 13 and not (values[0] & 1): target -= image_base
                result.add(name(target))
        return sorted(result)


def find_cuda(root=None):
    candidates = [Path(root)] if root else []
    if not root:
        for key in ('CUDA_PATH', 'CUDA_PATH_V13_2', 'CUDA_PATH_V13_0'):
            if os.environ.get(key): candidates.append(Path(os.environ[key]))
        base = Path(os.environ.get('ProgramFiles', r'C:\Program Files')) / 'NVIDIA GPU Computing Toolkit/CUDA'
        candidates += sorted(base.glob('v13.*'), reverse=True)
    for candidate in candidates:
        if (candidate / 'EULA.txt').is_file(): return candidate
    raise FileNotFoundError('CUDA EULA not found; pass --cuda-root for the toolkit used to build this release')


def find_redist(root=None):
    if root:
        candidates = [Path(root)]
    else:
        base = Path(os.environ.get('ProgramFiles', r'C:\Program Files')) / 'Microsoft Visual Studio'
        candidates = sorted(base.glob('*/**/VC/Redist/MSVC/*/x64'), reverse=True)
    for candidate in candidates:
        if list(candidate.glob('Microsoft.VC*.CRT/msvcp140.dll')): return candidate
    raise FileNotFoundError('MSVC x64 redistributable directory not found; pass --msvc-redist')


def native_payload(repo, out, cuda_root=None, msvc_redist=None):
    repo, out = Path(repo), Path(out)
    required = ['bin/illama.exe', 'bin/illama_stage.exe']
    for rel in required: copy_file(repo / rel, out / rel)
    for path in sorted((repo / 'runtime/raon-nano').iterdir()):
        if path.suffix.lower() in ('.exe', '.dll'): copy_file(path, out / 'runtime/raon-nano' / path.name)
    if not (out / 'runtime/raon-nano/llama-server.exe').is_file():
        raise FileNotFoundError('RAON compatibility runtime is missing')
    for name in ('draft_vocab.bin', 'draft_vocab_en.bin', 'draft_vocab_fr.bin', 'draft_vocab_cyrillic.bin'):
        copy_file(repo / 'runtime/native-data' / name, out / 'runtime/native-data' / name)
    cuda = find_cuda(cuda_root)
    # Only documented runtime redistributables, never drivers/toolkit tools.
    for name in ('cublas64_13.dll', 'cublasLt64_13.dll', 'cudart64_13.dll'):
        copy_file(repo / 'runtime/cuda' / name, out / 'runtime/cuda' / name)
    copy_file(cuda / 'EULA.txt', out / 'licenses/NVIDIA-CUDA-EULA.txt')
    for rel, name in (('engine/deps/illama/LICENSE', 'illama-LICENSE'),
                      ('engine/deps/llama.cpp-LICENSE', 'llama.cpp-LICENSE'),
                      ('engine/third_party/ggml/LICENSE', 'ggml-LICENSE')):
        copy_file(repo / rel, out / 'licenses' / name)
    for source in (repo / 'engine/deps/illama/licenses').glob('LICENSE*'):
        copy_file(source, out / 'licenses/llama-third-party' / source.name)
    redist = find_redist(msvc_redist)
    # Keep each library set intact, as specified by Microsoft's redistribution list.
    for folder in ('Microsoft.VC143.CRT', 'Microsoft.VC143.OpenMP'):
        sources = list((redist / folder).glob('*.dll'))
        if not sources: raise FileNotFoundError(redist / folder)
        for source in sources: copy_file(source, out / 'runtime/cuda' / source.name)
    vs = next((p for p in redist.parents if (p/'Licenses').is_dir()), None)
    if vs:
        for name in ('Redist.txt', 'ThirdPartyNotices.txt'):
            paths = sorted((vs/'Licenses').glob('*/'+name))
            if paths: copy_file(paths[0], out/'licenses'/('Microsoft-'+name))
    optional = []
    for backend, destination in (('cuda', 'engine'), ('cpu', 'cpu')):
        source = repo / ('dev/빌드/build-cluster-'+backend) / 'moe_cluster.exe'
        if source.is_file():
            copy_file(source, out / destination / source.name)
            optional.append(destination+'/'+source.name)
    (out/'illama-engine.cmd').write_bytes(b'@echo off\r\nsetlocal\r\nchcp 65001 >nul\r\ncd /d "%~dp0"\r\nset "PATH=%~dp0runtime\\cuda;%PATH%"\r\n"%~dp0'+
        'bin\\illama.exe'.encode('utf-8')+b'" %*\r\nexit /b %ERRORLEVEL%\r\n')
    return {'legacy_cluster_executables': optional, 'cuda_toolkit': cuda.name}


def check_native_dependencies(out):
    out = Path(out)
    native = [p for p in out.rglob('*') if p.suffix.lower() in ('.exe', '.dll', '.pyd') and 'python' not in p.relative_to(out).parts]
    by_name = {p.name.lower(): p for p in native}
    system = Path(os.environ.get('SystemRoot', r'C:\Windows'))/'System32'
    external, missing = set(), set()
    for path in native:
        for name in pe_imports(path):
            if name in by_name: continue
            # Driver and Windows API DLLs belong to the target OS, not this package.
            if name == 'nvcuda.dll' or name.startswith(('api-ms-', 'ext-ms-')):
                external.add(name); continue
            if (system/name).is_file() and not name.startswith(('msvcp', 'vcruntime', 'vcomp', 'cublas', 'cudart', 'ggml', 'llama')):
                external.add(name); continue
            missing.add((path.relative_to(out).as_posix(), name))
    if missing: raise RuntimeError('Missing native dependencies: ' + repr(sorted(missing)))
    return {'checked_files': len(native), 'windows_or_driver_libraries': sorted(external)}


def write_manifest(out, metadata):
    out = Path(out); files = []
    for path in sorted(out.rglob('*')):
        if not path.is_file() or path.name == 'manifest.json': continue
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(8 << 20), b''): digest.update(block)
        files.append({'path': path.relative_to(out).as_posix(), 'bytes': path.stat().st_size, 'sha256': digest.hexdigest()})
    result = dict(project='illama', format_version=1, **metadata, files=files)
    (out/'manifest.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    return {'output': str(out), 'files': len(files), 'bytes': sum(item['bytes'] for item in files)}
