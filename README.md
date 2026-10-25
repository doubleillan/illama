# illama

통합 채팅, 모델·PC 관리화면, OpenAI 호환 API와 네이티브 추론 엔진을 묶은 개인용 프로젝트입니다.

## Windows 새 설치

[GitHub Releases](https://github.com/doubleillan/illama/releases)의 `illama-2026.10.25.2-windows-x64-sm120-setup.exe`를 내려받아 실행합니다.
기본 경로는 `%USERPROFILE%\AI\illama`입니다. 같은 경로에 완전한 새 배포본을 설치합니다.
설치 완료 후 이 폴더의 **illama 실행.cmd**를 실행합니다.

- 대상: Windows x64, AVX2 CPU, NVIDIA RTX 50 시리즈(CUDA compute capability 12.0).
- Python 3.11.9, 필수 Python 패키지 및 CUDA 라이브러리를 포함합니다. NVIDIA 드라이버는 별도로 필요합니다.
- 기존 설치가 있으면 연결·모델 설정을 유지합니다. `dist/connection-data` 형태도 인식합니다.
- 교체되는 프로그램 파일과 설정은 `connection-data/updates/full-날짜/files`에 백업합니다. 모델 경로를 유지하도록 기존 폴더 이름은 바꾸지 않습니다.
- 실행 중인 illama가 있으면 설치를 중단합니다. 파일 설치·실행환경 검사 실패 시 기존 파일을 복원합니다.
- 모델·Engram·MTP·토크나이저 파일은 복사하거나 이동하지 않습니다. 기존 경로를 사용합니다.
- 대화 기록은 기존 `LLM/ollama_mobile_data`를 참조하며, 가져오기 없는 새 설치는 `chat-data`를 사용합니다.
- 설치 전에 기존 illama 서버를 직접 종료하십시오. 설치기가 서버를 자동 종료하지는 않습니다.
- 기존 자동 시작 항목은 바꾸지 않습니다. 새 버전 확인 후 관리화면에서 자동 시작을 다시 등록하십시오.
- 새 GPU 커널 설정은 기본 OFF입니다. 실제 모델 성능 향상은 아직 측정하지 않았습니다.

첫 화면: `http://127.0.0.1:8000/`. 기기별 모델 경로와 연결 허용 주소는 관리화면에서 확인하십시오.
설치는 실제 모델 로드·생성 검증을 포함하지 않습니다. 설치기는 디지털 서명되지 않았습니다.

## 소스 및 빌드

`src/`, `include/`: 네이티브 엔진. `tools/v41/engine/`: 분산 엔진과 통합 실행 진입점.
`deps/kllama/`: 수정된 llama.cpp 계열 모델·GGML 소스(프로젝트 내부 의존 코드).
`chat/`, `tools/v41/cluster/`, `serve/`: 채팅·관리·API. `packaging/`: 새 설치기와 배포 도구.

Windows C++ Build Tools, CUDA 13.2, CMake, Ninja를 준비한 뒤:

```bat
packaging\build-windows.cmd
```

기본 GPU 아키텍처는 120입니다. 이 배포본은 다른 GPU용으로 검증되지 않았습니다.
빌드 결과는 `build-release/illama.exe`입니다. 일반 GGUF는 `serve`, native expert/PLE는 `native --serve`,
DeepSeek 분산 실행은 자체 cluster 경로를 사용합니다. 이 소스의 Strata/kllama 이름은 내부 경로·API 호환성을 위해 남아 있습니다.

새 설치 패키지는 `packaging/build_release.py`로 만듭니다. `--help`에 입력 경로가 있습니다.
모델, 대화, API 키, 연결 인증키, 실행 로그, CUDA DLL 및 Python 실행 파일은 Git에 포함하지 않습니다.

## 검증 범위

이번 CUDA 엔진: GPU 행렬 비교 30건, GDN 전이 검사 56건, GDN 회귀 0 failures, 합성 HTTP 4종 검증.
실제 Qwen/DeepSeek TPS, 실제 MTP/DFlash, ASDASD 설치·두 PC 추론은 별도 검증 대상입니다.
세부 내용: `docs/ILLAMA_COMMON_OPTIMIZATIONS.md`, `docs/ILLAMA_SPECIALIZED_KERNELS.md`.

## 출처와 라이선스

Xolotl/Strata 및 llama.cpp를 기반으로 변경했습니다. 원래 MIT 저작권과 의존 라이선스를 유지합니다.
기준 소스는 `release/provenance.json`, 배포 라이브러리 라이선스는 설치본의 `licenses/`에 있습니다.
