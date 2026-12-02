# illama

Windows 로컬 배치: 실행은 루트의 **illama 실행.cmd**, 모델은 `models/`, 연결 설정은 `connection-data/`입니다. 채팅 화면과 서버 코드는 `앱·서버/`, 네이티브 소스는 `추론엔진/`, 빌드·테스트·도구는 `개발/`, 완료된 로그는 `기록/`에 있습니다. 앱과 빌드는 각 폴더의 실제 경로를 사용합니다.

**일반 실행: `illama 실행.cmd`를 더블클릭하십시오.**

- `1`: 관리자 화면 열기. 모델은 화면에서 실행할 때 적재합니다.
- `2`: llm.py·캐릭터챗·Local Historia 앱 연결 켜기. 첫 메시지에서 모델을 적재합니다.
- `3`: 설치·업데이트·빌드·진단용 `관리도구` 폴더 열기.

기존 실행 파일은 `관리도구/`에 보존했습니다.

Windows용 두 PC 분산 추론엔진입니다. Xolotl의 DeepSeek V4.1 연산을 기반으로
레이어 분할, KV 증분 전송, Engram 캐시, 선택 프리픽스 저장과 추측 실행을 추가했습니다.

- [한국어 사용법](tools/v41/cluster/README.ko.md)
- [빌드·프로토콜 상세](tools/v41/cluster/README.md)
- 실행 패키지: `dist/`
- CPU 빌드: `관리도구\build-win.bat --backend cpu`
- CUDA 빌드: `관리도구\build-win.bat --backend cuda`
- 패키징: `python 개발/tools/v41/cluster/package_release.py`
- [원본 Xolotl 설명과 출처](README.xolotl.md)

프로젝트 경로는 `C:\Users\yy200\AI\illama`입니다.
빌드에 쓰는 고정 llama.cpp 소스는 `추론엔진/deps/`에 포함합니다.
내부 C++ 타깃과 실행 파일 이름은 `ds41_cluster`를 유지합니다.

## 원격 작업기 시작

양쪽 PC에서 최초 한 번 로그인 원격 대기를 설정하면 상대 PC의 작업기를 원격으로 켜고 끌 수 있습니다.
관리 화면의 `연결된 PC → 원격 작업기 켜기/끄기`를 사용하십시오.
원격 대기는 모델을 적재하지 않습니다. PC가 켜져 있고 Windows에 로그인되어 있어야 합니다.
관리 화면과 메뉴를 닫아도 백그라운드 관리자는 유지됩니다.

## PC 연결 화면

`illama 실행.cmd`에서 `1`을 선택하면 `http://127.0.0.1:19440/`에서 여러 PC를 등록하고
뒤쪽 연산을 맡길 PC를 선택할 수 있습니다. [연결 사용법](개발/tools/v41/cluster/PC-CONNECTIONS.ko.md).
현재 분산 실행은 앞쪽·뒤쪽 두 대의 DeepSeek 엔진입니다.


## Windows 로컬 빌드

관리도구/build-win.bat은 개발/스크립트/build_native.py를 실행합니다. 기본 CUDA 빌드는 설치된 CUDA 13.2와 SM120 설정을 사용합니다. --jobs로 병렬 작업 수를 지정하고, --backend cpu로 CPU 캐시 검사 실행 파일을 빌드할 수 있습니다.

NVIDIA Windows 컴파일러의 한글 경로 문제를 처리하기 위해 모델과 사용자 설정을 제외한 빌드 입력을 영문 임시 폴더에 복사합니다. 결과는 개발/빌드/direct-cuda 또는 direct-cpu에 저장합니다. 실제 소스와 실행 경로는 앱·서버, 추론엔진, 개발 폴더를 사용합니다.
