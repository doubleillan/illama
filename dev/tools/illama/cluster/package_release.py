"""Assemble the current Windows application in a new, empty release directory."""
from pathlib import Path
import argparse
import datetime
import json
from package_client import INSTALL_ROOT, assemble_client, bundle_python, copy_file, default_output, package_output
from package_support import native_payload, check_native_dependencies, write_manifest

README = '''# illama Windows portable

`illama 실행.cmd`를 실행하면 채팅과 모델 관리 화면이 열립니다.
`Start-PC-Connect.cmd`는 PC 연결 관리자만 엽니다.
`illama-engine.cmd --help`는 포함된 통합 추론 엔진의 도움말을 표시합니다.

이 폴더 전체를 새 PC로 옮기십시오. Python과 토크나이저 패키지, CUDA 런타임 DLL,
이미지 인코더 및 RAON 호환 엔진을 포함합니다. 모델 가중치, 기존 PC 설정,
대화, API 키, 연결 키, 로그는 포함하지 않습니다. 처음 실행하면 새 설정을 만듭니다.
모델은 `models` 폴더에 별도로 배치하거나 화면에서 등록하십시오.
새 대화와 설정의 기본 저장 위치는 이 폴더의 `connection-data`입니다.

Windows x64와 현재 바이너리가 지원하는 CPU/GPU가 필요합니다.
GPU 실행에는 호환 NVIDIA 드라이버가 필요하며 드라이버는 동봉하지 않습니다.
DeepSeek 이미지 모델의 별도 Python/Torch 환경 및 모델별 자원은 해당 모델 설치에 포함되어야 합니다.
이 패키지는 소스 변경을 빌드하지 않으므로 실행파일의 버전은 설치된 로컬 빌드와 같습니다.
`manifest.json`에 포함 파일의 SHA-256, Python 패키지 버전 및 DLL 검사 결과가 있습니다.
모델별 실제 추론 품질/속도를 새 PC에서 검증했다는 의미는 아닙니다.

이전 배포본과 합치지 말고 별도 폴더에서 시작하십시오. 생성기는 기존 출력 폴더를 덮어쓰지 않습니다.
사용 전 `licenses`와 각 Python 배포 패키지의 `.dist-info` 라이선스를 확인하십시오.
'''

NOTICES = '''# Third-party runtime notices

illama, ggml and llama.cpp license copies are included in this directory.
KaTeX's license remains beside its web assets. Python's license is included here
and in runtime/python; package licenses remain in Lib/site-packages/*.dist-info.

The CUDA payload is limited to cublas64_13.dll, cublasLt64_13.dll and cudart64_13.dll.
These component families are listed in Attachment A of the included CUDA Toolkit EULA.
The NVIDIA driver, nvcuda.dll, compiler and development tools are not redistributed.
CUDA terms: https://docs.nvidia.com/cuda/eula/index.html

MSVC CRT and OpenMP DLLs are copied only from the installed Visual Studio
VC/Redist/MSVC x64 Microsoft.VC143.CRT and Microsoft.VC143.OpenMP directories.
Microsoft's redistribution terms continue to apply; they are not covered by illama's MIT license.
Redistribution list: https://learn.microsoft.com/en-us/visualstudio/releases/2022/redistribution
License terms: https://visualstudio.microsoft.com/license-terms/
'''


def assemble_release(repo, out, python=None, cuda_root=None, msvc_redist=None, without_python=False):
    repo, final = Path(repo).resolve(), Path(out).resolve()
    with package_output(repo, final) as out:
        assemble_client(repo, out)
        native = native_payload(repo, out, cuda_root, msvc_redist)
        interpreter = None if without_python else bundle_python(python or repo/'.venv-client/Scripts/python.exe', out)
        dependencies = check_native_dependencies(out)
        (out/'README.md').write_text(README, encoding='utf-8')
        (out/'licenses/THIRD-PARTY-NOTICES.md').write_text(NOTICES, encoding='utf-8')
        copy_file(repo/'dev/tools/illama/cluster/PC-CONNECTIONS.ko.md', out/'PC-CONNECTIONS.ko.md')
        if without_python:
            with (out/'README.md').open('a', encoding='utf-8') as stream:
                stream.write('\n이 빌드는 --without-python으로 생성되어 Python 런타임이 없습니다. 호환 Python과 클라이언트 의존성을 별도로 설치하십시오.\n')
        result = write_manifest(out, {'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
            'kind': 'windows-portable' if interpreter else 'windows-external-python',
            'python': interpreter, 'native': native, 'native_dependencies': dependencies})
    return dict(result, output=str(final))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=INSTALL_ROOT)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--python', type=Path)
    parser.add_argument('--cuda-root', type=Path)
    parser.add_argument('--msvc-redist', type=Path)
    parser.add_argument('--without-python', action='store_true')
    args = parser.parse_args()
    print(json.dumps(assemble_release(args.repo, args.output or default_output(args.repo, 'windows'),
        args.python, args.cuda_root, args.msvc_redist, args.without_python), ensure_ascii=False, indent=2))


if __name__ == '__main__': main()
