# illama — 두 PC 분산 추론엔진

Xolotl의 C++/CUDA 연산에 두 PC TCP 실행을 추가한 `ds41_cluster`입니다.
Windows x64 / AVX2 / RTX 50 시리즈용 CPU·CUDA 바이너리를 포함합니다.
필요한 CUDA 13 cuBLAS DLL을 동봉했습니다.

## 적용된 기능

| 기능 | 동작 및 설정 |
| --- | --- |
| Engram RAM 캐시 | 빈도·최근 사용·빈도 감쇠로 교체, 총 512 MiB 예산. `engram-cache=adaptive` |
| Windows I/O Ring | 여러 Engram 읽기를 묶어 제출. 지원하지 않는 환경에서는 기존 읽기 사용. `engram-io=ring` |
| GPU→RAM→TCP 비동기 전송 | 별도 CUDA 스트림·이벤트, 최대 32 MiB pinned 버퍼와 64 MiB 전송 큐. `async-copy=true` |
| 프리픽스 저장 | **명시적으로 선택한 경우에만 저장. 자동 저장 없음.** 양쪽 상태와 토큰 기록, SHA-256 검증 |
| YOCO 검증 | 전체 프리필과 축약 프리필의 완료 지점 및 후속 teacher-forcing 로짓·상위 8개 비교 |
| 적응형 추측 실행 | 후보 수와 거절 후 대기 조절, 본 모델 검증 및 거절된 KV 상태 롤백 |
| DSpark 연결 | 마지막 3개 레이어를 담당하는 뒤 노드에서 drafter 실행. 신뢰도 필터와 head 공유 |

제공 프로필은 추가 가중치 없이 동작하는 `speculation=lookup`을 사용합니다.
DSpark 실행 코드는 포함되어 있지만 **실제 모델용 DSpark GGUF는 연결하지 않았습니다.**
호환 가중치가 있으면 양쪽 `speculation`을 `dspark`로 바꾸고 뒤 노드의
`draft-sidecar`에 경로를 지정합니다. 기본 `draft-confidence=0.5`, `draft-max=5`입니다.

추측 검증은 기존과 동일한 토큰 1개짜리 연산 그래프를 사용합니다. 앞 노드가
여러 후보를 미리 계산·전송하여 양쪽 계산을 겹칩니다. 다중 토큰 그래프로 검증하면
현재 CUDA 경로에서 양자화 연산 결과가 바뀌는 문제가 있어 그 방식은 사용하지 않습니다.
후보가 틀리면 캐시를 복구하고 수락된 토큰만 다시 계산합니다. 실제 TPS 향상은 미측정입니다.

## 프리픽스 선택 저장 및 복원

설정의 `prefix-dir`는 저장 위치만 지정합니다. 일반 입력·생성·종료 시 파일을 만들지 않습니다.

```powershell
# 앞 노드에서 입력 프리픽스 저장을 직접 선택 (저장은 응답 생성 전)
python client/run_cluster.py profiles/5090-front.json --prompt-file context.txt --save-prefix project_a --max-new-tokens 128

# 선택했던 프리픽스 복원 후 생성
python client/run_cluster.py profiles/5090-front.json --load-prefix project_a --max-new-tokens 128
```

네이티브 입력에서는 `save-prefix project_a`, `load-prefix project_a`를 사용합니다.
이 경우 저장 시점까지 수락된 전체 대화 상태를 저장합니다. 이름은 영문·숫자·`_`·`-`의
1~80자이며 같은 이름을 덮어쓰지 않습니다. 각 PC에 같은 이름의 `.front.dsp`, `.back.dsp`가
각각 저장되며, 저장 식별자·모델·설정·체크섬이 일치해야 복원합니다.
저장 도중 실패한 `.partial` 파일은 자동 복원하지 않습니다.

DSpark의 보조 초안 창은 저장하지 않고 복원 뒤 새로 수락한 토큰으로 채웁니다.
본 모델의 캐시와 다음 토큰은 복원됩니다. 자동 체크포인트나 자동 재접속 기능은 없습니다.

## 파일과 검증

- `engine/ds41_cluster.exe`: CUDA 엔진과 cuBLAS DLL
- `cpu/ds41_cluster.exe`: CPU 엔진
- `profiles/5090-front.json`: 레이어 0–20, Engram 앞 노드, RAM 전문가 예산 48 GiB
- `profiles/5070ti-back.json`: 레이어 21–39와 출력 헤드, RAM 전문가 예산 48 GiB
- `client/run_cluster.py`: 모델 SHA-256 확인, 로컬 토크나이저, 선택 저장·복원
- `validation/*.json`: 실행한 검사 결과
- `source-changes.zip`: 고정 upstream revision에 적용할 수정·추가 소스
- `ENGINE-DETAILS.md`: 프로토콜, 빌드, 옵션 및 참조 출처

`Test-Local-CPU.cmd`, `Test-Local-CUDA.cmd`는 작은 비학습 합성 모델을 실행합니다.
`Test-Local-DSpark-CPU.cmd`, `Test-Local-DSpark-CUDA.cmd`는 합성 drafter까지 연결합니다.
이 결과는 언어 품질이나 실제 대형 모델 속도 검증이 아닙니다.

검사는 로컬의 두 프로세스 사이에서 수행했습니다. CPU·CUDA 토큰/로짓 일치,
저장 뒤 프로세스 재시작·복원, 저장 미선택 시 파일 미생성, 손상·잘못된 파일 쌍 거절,
추측 수락·일부 수락·거절·홀짝 경계 롤백, 비동기 전송, YOCO, DSpark 경로를 검사합니다.
컴포넌트 검사는 Windows I/O Ring의 실제 읽기와 짧은 읽기 오류 복구,
Engram 읽기 값 일치, RAM 캐시 교체·감쇠를 포함합니다.

**실제 DeepSeek 전체 모델, 실제 5070 Ti 원격 PC, 100 Mbps 환경의 TPS,
실제 1M 토큰 프리필 및 메모리 여유는 미검증입니다.** 전문가를 CPU/GPU 중 어디에서
계산하는지 바뀌면 양자화 수치 차이가 생길 수 있으므로 서로 다른 배치 간 비트 일치는
보장하지 않습니다. Windows CPU/CUDA만 빌드·실행했습니다.

## 실제 두 PC 실행

양쪽 프로필에 호환 GGUF 경로를 넣습니다. 전체 단일 파일 또는 `stage_weights.py`로
만든 앞/뒤 부분 파일을 지원하며 메모리에는 담당 레이어만 적재합니다. 앞쪽에는 토크나이저·Engram 경로와
뒤쪽 IP인 `peer`를, 뒤쪽에는 자신의 LAN/VPN IP인 `bind`를 지정합니다.
DSX 전용 회전 양자화(`dsx.expert_rot`)는 지원하지 않습니다.

양쪽에 동일한 `DS41_CLUSTER_KEY` 환경변수(무작위 32~256자)를 설정하고 뒤 노드부터 실행합니다.
TCP 자체 암호화는 없으므로 신뢰하는 LAN이나 암호화 VPN을 사용합니다.

```powershell
python -m pip install -r client/requirements-client.txt
python client/run_cluster.py profiles/5070ti-back.json
# 앞 PC에서
python client/run_cluster.py profiles/5090-front.json --prompt "안녕하세요." --max-new-tokens 128
```

Q8 KV, capacity/context=1,048,576, batch=128, span=16을 유지합니다.
`context N`은 모델 재로드 없이 논리 상한을 바꾸지만 **물리 KV는 시작 시 최대 용량으로
확보**합니다. 상한을 낮춰도 점유량은 줄지 않습니다. DSpark 메모리는 VRAM 전문가 캐시
예산 계산 전에 확보합니다. 실제 모델의 5070 Ti 메모리 여유는 별도 확인이 필요합니다.

동적 VRAM(`--vram-dynamic on`, 기본값)은 전문가 캐시가 VRAM 여유와 다음 패스의 계산
버퍼를 뺀 나머지를 모두 쓰게 합니다. 패스마다 계산 버퍼가 얼마나 커질지 미리 계산하고,
모자라면 캐시를 그만큼만 작게 다시 엽니다. 프롬프트의 첫 패스 뒤에는 전문가 쪽 버퍼가
실제로 쓴 양을 기록해 다음 프롬프트에 남겨 둡니다. Windows CUDA는 VRAM이 모자라면
할당을 실패시키지 않고 시스템 메모리로 넘기므로, 실패를 기다리지 않고 할당 전에
줄입니다. 이때 VRAM 여유는 예측 외에 추가로 남길 양이며 0보다 크면 됩니다.
`--vram-dynamic off`는 캐시를 시작 크기로 고정합니다. 소형 픽스처(RTX 5090)로만
측정했고 실제 모델에서는 아직 측정하지 않았습니다.

RAM도 같은 방식입니다. `--ram-margin-gib`(기본 2, 0보다 큰 값)는 arena를 잡은 뒤 남길
RAM입니다. arena가 시작 시 사용 가능한 RAM에서 이 값을 뺀 것보다 크면 거부하지 않고
줄여서 시작합니다. `--ram-dynamic on`(기본값)은 시작할 때 첫 프롬프트의 고정 RAM 버퍼
몫도 남기고, 계산 단계 전에 RAM이 모자라거나 단계 뒤에 사용 가능한 RAM이 여유보다
적으면 arena 끝부분(덜 쓰는 전문가, 이후 모델 파일에서 읽음)을 OS에 돌려줍니다. 줄이기만
하며, 한 번에 고정한 일반 페이지 arena에서만 동작합니다. 프롬프트의 고정 RAM 중간 버퍼는
남은 RAM에 맞춰 크기를 정하고, 할당이 거부되면 절반씩 줄여 다시 시도합니다.
소형 픽스처로만 측정했습니다.

한 대화·greedy 생성·append/reset·토큰 스트리밍을 지원합니다. OpenAI HTTP API,
물리 KV 동적 증설과 동시 요청은 포함하지 않습니다.

## PC 연결 관리자

`Start-PC-Connect.cmd`로 여러 PC를 등록하고 사용할 작업기를 선택할 수 있습니다.
[직접 연결 안내](PC-CONNECTIONS.ko.md)를 참고하십시오.

## 필요한 레이어만 다운로드

`client/stage_weights.py`는 고정된 DeepSeek-V4.1-Flash-1017 XQ V3 원본의 필요한 HTTP
범위만 받아 하나의 부분 GGUF를 만듭니다. 앞쪽 0–20 레이어와 입력 임베딩은 약 93.30 GB입니다.
뒤쪽 21–39 레이어와 출력 헤드는 별도로 준비해야 합니다. 원본 전체 163 GB는 받지 않습니다.

```powershell
python client/stage_weights.py plan --lo 0 --hi 21 --out front-plan.json
python client/stage_weights.py download --plan front-plan.json --dest E:/AI/Models/DeepSeek-V4.1-Flash-1017/v3-front-00-20
```

중단되면 같은 명령으로 재개합니다. 이미 기록된 64 MiB 이하 청크의 해시를 확인한 뒤
이어서 받습니다. 실행 중에는 `.partial`이며 완료와 로컬 SHA-256 계산 후 자동으로
`.gguf`가 됩니다. `.gguf.stage.json`도 모델과 같은 폴더에 보관하십시오.

부분 파일끼리는 실제 파일 해시가 달라도 원본 SHA-256으로 동일 모델임을 식별합니다.
Python 실행기와 PC 연결 관리자는 각 파일의 해시·완료 기록·레이어 범위를 먼저 검증합니다.
네이티브 엔진은 앞/뒤 역할과 `split`이 파일에 기록된 범위와 일치하는지 확인합니다.
부분 파일은 `solo`로 실행할 수 없습니다. 양쪽 모두 이 버전의 엔진과 실행기가 필요합니다.

검증 범위는 고정 revision의 HTTPS 범위 요청, 다운로드 청크와 완성된 부분 파일의 로컬
SHA-256입니다. **받지 않은 원본 전체 바이트의 SHA-256을 재계산했다는 의미는 아닙니다.**
부분 파일 실행 검증에는 작은 비학습 혼합 양자화 모델을 사용합니다. 실제 93 GB 모델과
물리적으로 떨어진 PC 두 대에서의 실행은 별도 검증 대상입니다.
