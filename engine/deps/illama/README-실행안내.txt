Raon / kllama.cpp 설치 및 실행 안내

설치 폴더: C:\Users\yy200\AI\kllama.cpp
소스: KRAFTON llama.cpp, raon-1-mini-preview 브랜치
고정 커밋: fb895662d25868756a19253ca5e0688f99b18994
CUDA 13.2, RTX 5090(SM120)용 빌드

일반 실행: Start-Raon-Q4-Q8-262K.cmd
DFlash2 실행: Start-Raon-Q4-DFlash2-Q8-262K.cmd
종료: Stop-Raon.cmd
두 모드는 같은 포트를 사용합니다. 모드를 바꿀 때 Stop-Raon.cmd 실행 후 원하는 실행기를 시작하십시오.
실행기는 서버를 백그라운드로 시작합니다. 모델 로딩 완료까지 약 10~15초 걸렸습니다.

웹 UI: http://127.0.0.1:8032/
OpenAI 호환 API: http://127.0.0.1:8032/v1
일반 모드 모델명: raon-1-mini-q4
DFlash2 모드 모델명: raon-1-mini-q4-dflash

본체: 공식 Raon-1-mini-preview Q4_K_M
DFlash2 초안 모델: 공식 dflash-raon-1-mini-preview Q8_0 (678M, 732,539,296 bytes)
문맥 상한: 262144
토큰 배치: 512
마이크로배치: 512
본체 K/V 캐시: Q8_0
초안 모델 K/V 캐시: Q8_0
동시 처리 슬롯: 1
DFlash2: 최대 초안 토큰 7, probabilistic sampling
생성 기본 상한: 32768 (API 요청에서 max_tokens로 별도 지정 가능)

확인한 사항:
- 일반 모드와 DFlash2 모드 모두 17+25 질문에 42 응답
- DFlash2 실제 초안 토큰 제안 및 채택 확인
- 한국어 응답의 SSE 실시간 출력 확인
- 262144 문맥 설정으로 서버 시작 및 Q8 캐시/배치 적용 로그 확인
- 262144 토큰을 가득 채운 장문 입력 실험은 수행하지 않았음

Ollama:
raon-1-mini-q4:latest 및 raon-1-mini-q4-dflash:latest 등록은 유지됩니다.
현재 Ollama 0.40.4는 raon1 아키텍처를 지원하지 않으므로 두 등록 항목은 실행 불가 상태입니다.
실제 실행에는 위 kllama.cpp 실행기를 사용하십시오.
원본, Ollama, kllama.cpp는 검증된 동일 모델 데이터를 하드 링크로 공유합니다.

실행 로그: logs 폴더
현재 서버 정보: raon-server.json
설치 및 검증 기록: installation-receipt.json

DeepSeek 1017 Engram 다운로드:
E:\AI\Models\DeepSeek-V4.1-Flash-1017\engram
약 203.08GB를 E:에 직접 저장합니다. 부분 파일도 E:에 있습니다.
진행 상태는 해당 폴더의 download-status.json을 확인하십시오.
중단되면 해당 폴더의 Resume-Engram-Download.cmd로 이어받을 수 있습니다.
다운로드 완료 시 SHA-256 확인 후 .partial 확장자를 제거합니다.
