# 모든 모델용 레이어 분할·분산 추론: 설계와 단계별 계획 (2026-10-28)

## 목표

illama는 어떤 모델이든 레이어 구간 단위로 여러 PC에 나눠 올리고 함께 추론하는 엔진이다.

- A PC: 모델 X의 레이어 0–19, B PC: 모델 X의 레이어 20–39 → 두 PC가 하나의 답을 만든다.
- C PC: 모델 Y의 레이어 0–69 → 한 PC 단독. 이것도 "구간이 하나인 분할"로 같은 시스템이 처리한다.
- 세 대 이상, 한 PC가 여러 GPU를 쓰는 경우도 같은 구조 안에 들어간다.
- 레이어를 나누는 방법(단계 실행, 단계 사이 전송, 조정)은 하나로 공통이고, 모델마다 다른 것은 "계산 방식 등록"뿐이다.

## 지금 상태 (2026-10-28 확인)

| 계산 경로 | 쓰는 모델 | PC 간 분할 | 한 PC 안 여러 GPU 분할 |
| --- | --- | --- | --- |
| ds41 (`ds41_cluster`, `illama.exe` 내장) | DeepSeek V4.1 | 있음. 앞/뒤 2단계 고정, DeepSeek 전용 메시지 | 있음 (`Ds41Pipeline`, N단계) |
| Strata 네이티브 (`illama native`) | Qwen3.8-Flash-Next 계열 | 없음 | 있음 (`--layer-split`, 파이프라인 병렬) |
| llama.cpp (`illama serve`) | Qwen 27B, Gemma, Muse, MiMo, Raon 등 | 없음 (RPC 기능은 빌드에서 꺼져 있음: `GGML_RPC=OFF`) | llama.cpp 기본 기능 |

연결 관리자(`pc_connect.py`)에는 이미 모델별 **레이어 배치 화면**(구간마다 PC, 시작·끝 레이어, GPU/RAM)이 있지만,
계획만 저장하고 실행에는 쓰이지 않는다 (DeepSeek 제외).

## 참고한 기존 구조

1. **ds41 PC 간 분할**: 앞 단계가 자기 레이어를 계산한 뒤 hidden state(`export_handoff`)를 TCP로 보내고, 뒤 단계가
   받아(`import_handoff`) 이어 계산한다. 추측 검증, 되돌리기(undo), 접두사 저장, 진단 로그(wire_bytes 등)가 이미 있다.
   측정: 토큰당 약 120 KB, 100 Mbps에서 전송은 전체 시간의 10–15%.
2. **Strata 다중 GPU 분할** (`docs/MULTI_GPU.md`): 레이어를 연속 구간으로 GPU마다 나누고, 각 GPU는 자기 레이어의 전문가만
   캐시한다. 토큰은 검증 창마다 한 번 다음 GPU로 넘어가고(고정 RAM을 거쳐 수백 KB), 마지막 단계가 출력층과 MTP를
   맡는다. 창을 겹쳐 돌리는 `--pipeline-windows`가 있다. 넘기는 지점이 이미 호스트 메모리를 거치므로, 그 지점을
   네트워크 전송으로 바꾸는 것이 가장 자연스러운 연결점이다.
3. **llama.cpp RPC** (`deps/kllama/tools/rpc`): 원격 PC의 GPU를 장치로 노출하고, 가중치와 KV를 장치 메모리 비율대로
   나눈다(`--tensor-split`로 조정). 원격 쪽 로컬 캐시(`-c`)로 두 번째 적재부터는 가중치를 다시 보내지 않는다. 한계:
   - 첫 적재 때 가중치를 네트워크로 보낸다(20 GB를 100 Mbps로 약 27분). 원격 PC에 있는 파일을 직접 읽지 않는다.
   - 저장소 스스로 "개념 증명 단계, 안전하지 않음, 열린 네트워크에서 쓰지 말 것"이라고 적어 둠. 인증이 없다.
   - 토큰마다 여러 번의 왕복(텐서 설정, 그래프 계산, 결과 읽기)이 생긴다.
   - 주 PC 하나가 그래프 전체를 지휘하고 다른 PC는 장치로 빌려 쓰는 구조라, "각 PC가 자기 레이어를 맡는다"는 목표와
     다르고, 주 PC에 전체 모델 파일이 있어야 한다.
   그래서 공통 구조에 쓰지 않는다. llama.cpp 계열도 공통 단계 구조로 붙인다.

## 외부·기존 구조에서 가져오는 것 (2026-10-28 결정)

- **llama.cpp RPC에서 새로 가져오는 것: 없음.** 후보였던 두 가지는 ds41에 이미 있다.
  - 응답을 기다리지 않는 전송: `illama_net.hpp`(옛 이름 `ds41_net`)의 `Sender`(전송 전용 스레드, 크기 제한 FIFO, 뒤 프레임이 앞 프레임을
    앞지르지 않음).
  - 버전 확인: `Hello`의 서명(모델 ID, 구성값, `:v2:`)이 다르면 거절.
  - 그 밖에 이미 있는 것: 끊긴 연결 이어 붙이기(`ResumeHello/ResumeData/ResumeAck`), `Rollback/Commit/Snapshot/Draft`,
    `Memory`, `SavePrefix/LoadPrefix`.
- **가져오지 않는 것:** 해시 기반 가중치 캐시(주 PC에 전체 파일이 필요해짐), 그래프 재실행(ds41·Strata에 이미 있음),
  RDMA 등 전송 방식 협상(Tailscale 주소의 TCP만 사용), 텐서 병렬(allreduce).
- **공통 프로토콜은 공통 전송 계층 `illama_net`(프레임, Sender, 이어 붙이기; ds41에서 온 것)을 그대로 바탕으로 하고**, 바꾸는 것은 메시지 내용뿐이다:
  서명에 "계산 방식 이름·버전·레이어 구간"을 넣고, Handoff를 모델이 정한 형식(hidden + 부가 상태)으로 일반화하고,
  2단계 고정을 N단계 사슬(단계 k는 k-1에게서 받고 k+1에게 보냄)로 바꾼다.
- **Strata 다중 GPU 분할:** 우리 엔진의 일부라 "가져오기"가 아니라 PC 사이로 넓혀 쓴다. 창 겹치기(`--pipeline-windows`,
  추측 실패 시 낭비를 측정해 켤지 결정), 단계별 연결 측정, 단계별 자기 레이어 전문가 캐시, 자기 레이어 가중치만 적재.
- **하지 않는 것:** 배치 자동 제안, 빠른 장치를 마지막 단계로 두는 재배치, 여유 메모리 기반 자동 배치(`--layer-split auto`),
  한 PC에 들어가면 분할을 생략하는 동작(`split_skip_if_fits`). 배치는 레이어 배치 화면에서 사용자가 정한 대로만 실행한다.

## 공통 구조

### 1. 단계(stage) 실행기
- 각 PC는 "모델 X, 레이어 [lo, hi)"만 맡는 단계 프로세스를 하나 띄운다. 한 PC 안에서 여러 GPU를 쓰면 그 단계가
  내부에서 다시 나눈다(Strata/ds41의 기존 다중 GPU 분할을 그대로 사용).
- 첫 단계는 토큰 임베딩을, 마지막 단계는 출력층·샘플링·추측 초안(MTP/DFlash 등)을 맡는다.
- 입력 쪽 부가 표는 그 표를 쓰는 레이어를 맡은 단계만 갖는다. Flash-Next의 PLE(`per_layer_token_embd`)는 이름과 달리
  레이어별로 나뉜 표가 아니라 [160 x 320,001,536] n-gram 해시 표 하나이고, 이를 쓰는 텐서(`ple_*`)는 48개 레이어 중
  레이어 1에만 있다(IQ3_S 헤더로 확인). 그래서 PLE 표(26.8–50.7 GiB)는 첫 단계 PC에만 필요하다.
- 추측 실패로 되돌릴 때 순환 상태(GDN 등)를 쓰는 모델은 각 단계가 자기 레이어 상태를 같은 위치로 함께 되돌린다.
- KV 캐시와 상태 메모리(SWA, 순환 상태)는 각 단계가 자기 레이어 몫만 가진다. 전문가 캐시도 자기 레이어 것만.

### 2. 단계 사이 전송 (illama stage protocol)
ds41의 메시지를 모델과 무관한 형태로 일반화한다.
- 연결: Tailscale 주소만(두 PC를 랜선으로 이어도 Tailscale 주소로 통신), 연결 관리자의 기존 방식(키 없는 IP 확인 또는 키)
  재사용. 공인 인터넷에 열지 않는다. 방화벽 변경이 필요 없도록 기존 포트(연산 19441, 관리 19442)를 재사용한다.
- 시작 인사: 모델 식별자(SHA256), 계산 방식 이름과 버전, 레이어 구간, hidden 크기와 전송 형식 → 앞뒤가 맞지 않으면 거절.
- 계산 요청: 위치(pos0), 열 수 n, hidden state(형식은 모델이 정함: f32/bf16/f16), 모델별 부가 상태(예: DeepSeek의
  import 레이어, hyper-connection 등)를 같은 프레임의 추가 구역으로.
- 검증 창: n열을 한 번에 흘려보내고 마지막 단계가 수락 길이를 돌려준다 → 모든 단계가 그 위치로 되돌린다(rollback).
- 관리: reset, context(용량), save/load-prefix, 통계(단계 시간, 전송 바이트).
- 파이프라인: 단계 k가 창 K+1을 계산하는 동안 단계 k+1이 창 K를 검증 (Strata의 `--pipeline-windows`를 PC 사이로 넓힘).
  추측이 틀리면 앞 단계가 먼저 계산한 창은 버려지므로, 켤지는 측정 후 결정한다.
- 전송 계층(프레임, `Sender`, 이어 붙이기, 키 없는 IP 확인)은 `illama_net`을 그대로 쓴다.

### 3. 모델별 계산 방식 등록
모델마다 다른 것만 등록한다.
- 레이어 수, hidden 크기, 단계 경계에서 넘길 것(hidden 외 부가 상태), 경계를 둘 수 없는 레이어(예: DeepSeek의
  KV 원천 레이어 제약), 레이어별 상태 종류(KV / SWA / 순환), 입력 쪽·출력 쪽 부품, 추측 초안 위치.
- 레이어 [lo, hi)만 적재하고 계산하는 함수. 세 계산 경로마다 하나씩 구현한다:
  - ds41: 이미 있음(`Stage`의 lo/hi). 2단계 고정을 N단계로.
  - Strata: 다중 GPU 분할의 단계 구조를 네트워크 단계로.
  - llama.cpp: 레이어 구간만 그래프로 만드는 기능이 llama.cpp에 없어 새로 넣어야 한다(아래 4단계).

### 4. 조정자 (연결 관리자)
- 레이어 배치 화면의 계획을 검사: 0부터 끝까지 빈틈·겹침 없이 덮는지, 각 PC에 파일이 있는지. 메모리가 모자라 보이면
  알리기만 하고 배치를 바꾸지 않는다.
- 모든 모델을 같은 방식으로 다룬다. Gemma의 한 PC 전용 제한(`engines.SOLO_ONLY`)은 푼다.
- 각 PC의 작업기(19442)에 단계 시작을 요청하고, 순서대로 연결한 뒤, 채팅·API(8000/19443) 요청을 첫 단계에 넣고
  마지막 단계에서 결과를 받아 지금과 같은 형식으로 돌려준다.
- 한 PC 단독도 같은 흐름(단계 1개)으로 처리해 경로를 하나로 만든다.

### 5. 모델 파일
- 1차: 각 PC가 전체 파일을 갖고 자기 레이어 부분만 읽는다.
- 2차: 레이어 구간만 담은 파일로 잘라 각 PC에 자기 몫만 둔다(ds41의 compact stage 파일을 일반화, `illama.stage.lo/hi`).

## 단계별 계획

| 단계 | 내용 | 끝났다고 볼 기준 |
| --- | --- | --- |
| P0 | 프로토콜 명세, 모델 등록 인터페이스, 한 PC 안에서 두 프로세스를 루프백으로 잇는 시험 틀 | 시험 틀에서 가짜 모델로 전송·검증·되돌리기 통과 |
| P1 | ds41을 공통 프로토콜과 N단계로 옮김. 공통값(split 21, capacity/context 1048576, batch 128, span 16, enc-skip, lookup)과 지금 배치는 그대로 | 기존 `ds41_cluster.exe`와 완전히 같은 토큰(그리디 일치), 속도 손실 없음, 기존 검사 전부 통과. 그 전까지 운영은 기존 경로 |
| P2 | illama 전체(llama.cpp 계열 `serve` 경로 + Strata 네이티브 `native` 경로)를 공통 단계 구조에 올림. 구조만 만듦 | 시험 모델·작은 고정 파일로 한 PC에서 단일 실행과 분할 실행이 같은 결과 (아래 P2 설계) |
| P3 | 아키텍처별 부가 상태(Gemma의 공유 KV·레이어별 입력 등)로 막힌 경계 풀기. Gemma 한 PC 전용 제한 해제 | 해당 아키텍처 고정 파일로 분할 = 단일 |
| P4 | 레이어별 파일 자르기, 화면 배치대로 시작·정지(운영 연결), DeepSeek 새 경로 전환, asdasd 업데이트 묶음 | 화면만으로 두 PC 실행, 각 PC에 자기 몫 파일만 있음 |

각 단계는 이전 경로를 지우지 않고 옆에 만들며, 비교 측정 뒤에 기본값을 바꾼다.

### P2 설계 (2026-10-28 초안)

illama의 계산 경로 세 개를 모두 `illama stage --kind ...`의 모델 등록으로 붙인다. ds41은 P1에서 끝났다.

1. **`--kind llama` (llama.cpp 계열 전부, `serve`가 돌리는 모든 아키텍처)**
   - 아키텍처별 그래프 코드(166개 파일)는 고치지 않고, llama.cpp 핵심부에 레이어 구간 [lo, hi)를 한 번만 넣는다.
   - 적재: 구간 밖 레이어의 텐서는 모양만 만들고 데이터를 읽지 않는다(메모리 0). 토큰 임베딩은 첫 단계(와 그것을
     쓰는 단계)만, 출력층은 마지막 단계만. KV·순환 상태도 자기 레이어 몫만 할당.
   - 그래프: 평소처럼 전체 그래프를 만든 뒤, 레이어 lo-1의 출력(`l_out-(lo-1)`)을 입력으로 바꾸고 레이어 hi-1의
     출력(뒤 단계가 있으면) 또는 logits에서 그래프를 다시 모은다. 구간 밖 계산은 도달하지 않으므로 실행되지 않는다.
   - 경계 검사가 자동: 다시 모은 그래프가 구간 밖 가중치·KV에 닿으면(Gemma의 공유 KV, 레이어별 입력 등)
     그 경계는 "부가 상태 필요"로 거절한다. 그런 아키텍처의 부가 상태 전송은 P3.
   - 검증: llama.cpp의 `test-llama-archs`가 아키텍처마다 무작위 소형 모델을 만든다. 이것으로 지원 아키텍처 전부에서
     1단계 = 2·3단계 (logit 비트 동일)를 한 PC에서 확인한다. 실제 모델은 쓰지 않는다.
2. **`--kind native` (Strata 네이티브 경로)**
   - 한 PC 다중 GPU 분할(`--layer-split`)이 이미 레이어 구간·단계 간 토큰 상태 넘기기·마지막 단계의 출력층/MTP를 갖고
     있으므로, 그 넘기는 지점을 공통 단계 프로토콜로 바꾼다. 특정 모델(Flash-Next) 전용 값은 모델 파일에서 읽는다.
   - 검증: 작은 고정 파일로 1단계 = 2단계.
3. 공통 실행기(`illama_stage`)는 그대로 쓰고, 필요하면 모델 등록 인터페이스만 넓힌다.

## 정해야 할 것
1. 우선순위: Flash-Next(P2)를 먼저 할지, 공통 프로토콜을 ds41(P1)로 먼저 검증할지. 위험이 적은 순서는 P0→P1→P2.
2. 두 PC를 랜선으로 직접 이을지(통신은 그대로 Tailscale 주소). 대역폭보다 왕복 지연이 속도를 좌우한다.
3. asdasd의 남은 디스크: 1차 방식(각 PC가 전체 파일 보유)이면 예를 들어 Flash-Next UD-Q5_K_XL은 PC마다 158 GB.

## 진행 기록

- **P0 완료 (2026-10-28):** `tools/v41/engine/illama_stage.hpp/.cpp`(단계 실행기, 모델 등록, 공통 전송 `illama_net` 재사용),
  `illama_stage_toy.cpp`(가중치 없는 시험 모델), 독립 실행 파일 `illama_stage`, `illama.exe stage ...`.
  시험 `tools/v41/cluster/test_stage.py`: 1·2·3·4단계가 같은 결과(프롬프트, 생성, 추측 검증, 되돌리기, 초기화, 잘못된 입력),
  잘못된 키·다른 모델·레이어 틈/겹침·금지 경계·컨텍스트 불일치·짧은 키 거절, 모든 프로세스 종료 — 36개 통과(두 실행 파일 모두).
  DeepSeek 회귀(`test_cluster.py --exe illama.exe --backend cuda --mixed`) 14개 통과.
- 검증 원칙: 실제 모델을 두 PC에 올려 확인하지 않는다(두 PC의 모델 파일이 다름). 시험 모델과 작은 고정 파일로 한 PC에서 확인한다.
- P2는 Flash-Next 전용이 아니라 Strata 경로로 도는 모든 모델에 쓰는 단계 구조로 만든다.
  → (2026-10-28 수정) Strata 네이티브만이 아니라 illama 전체(llama.cpp 계열 포함)를 대상으로 한다.
- **전송 계층 이름 변경 (2026-10-28):** `ds41_net.hpp/.cpp` → `illama_net.hpp/.cpp`, 네임스페이스 `illama::net`. 프레임 형식은 그대로.
- **P1 완료 (2026-10-28):** DeepSeek을 공통 단계 구조로 옮김.
  - 프로토콜 2판(`illama-stage/2`): Step [pos0, n, mode, want, 토큰] → Patch(앞 단계 레이어 상태, 첫 값이 레이어 번호; 읽지 않는 중간 단계는
    그대로 전달) → Handoff → StepEnd, 답은 Result(토큰이 필요 없는 단계는 바로 답해 단계들이 겹쳐 돎). Reset, Context, Snapshot/Commit/Rollback,
    Memory, Draft, SavePrefix/LoadPrefix, Quit은 뒤 단계가 모두 적용한 뒤 응답.
  - 모델 등록 인터페이스에 추가: 상태 패치 경로(`side_here/side_after`), 패스 모드(DeepSeek의 인코더 생략 접두 패스), 스냅샷/되돌리기,
    메모리 배치, DSpark 초안, 접두사, 통계. 첫 단계의 명령·이벤트·청크 나누기는 DeepSeek 앞단(Coordinator)을 옮긴 것으로 모든 모델 공통.
  - DeepSeek 계산부는 `ds41_cluster_stage.hpp`로 옮겨 기존 경로(front/back/solo)와 새 경로(`illama stage --kind ds41`)가 함께 씀.
  - N단계 규칙: 각 단계는 자기 레이어가 읽는 앞 레이어의 KV를 그림자로 가짐(`stage_import_layers(lo, hi)`), 그 레이어를 가진 단계가 새 행을
    보내고 사이 단계는 전달. 인코더 생략은 마지막 KV 원천 레이어를 가진 단계가 그 바로 다음에서 끝나야 함(그 앞 단계들은 접두 패스를 함께 계산).
  - 확인(`tools/v41/cluster/test_stage_ds41.py`, 127개): 1단계 = solo, 2단계 = front+back(분할 1·3·4, 인코더 생략, 복사 추측) 토큰·logit 비트 동일,
    전송 바이트 동일. 3·4단계도 solo와 비트 동일. 사슬 간 접두사 저장/불러오기. 속도는 고정 파일에서 기존 2단계와 같음.
  - 남은 것: 3단계 이상에서 생성 단계마다 중간 단계가 뒤 응답을 기다림(겹침 개선 여지). 운영 전환(연결 관리자가 새 경로로 실행)은 P4에서.
  - 정정 (P2 중 발견): 위 127개에 "복사 추측 초안이 채택됨" 확인이 들어 있다고 적었으나, 이 고정 파일에서는 초안이 채택된 적이 없어 그 확인은
    통과한 적이 없었다(P1 바이너리로 재현). 맞는 초안을 직접 넣는 verify 경우를 추가해 채택·되돌림을 실제로 시험한다(158개).
- **P2 (1/2) llama.cpp 계열 완료 (2026-10-28):** `illama stage --kind llama` (`tools/v41/engine/illama_stage_llama.cpp`).
  - llama.cpp 핵심부(`deps/kllama`)에 레이어 구간: `llama_model_params.layer_lo/hi`, `llama_set_stage_input`, `llama_get_stage_output`,
    `llama_model_layer_range`, `llama_model_stage_row_bytes`. 아키텍처별 그래프 코드는 그대로.
    - 적재기·KV 캐시·순환 상태: 구간 밖 레이어는 모양만 있는 텐서(`GGML_TENSOR_FLAG_STAGE_SKIP`), 버퍼·파일 읽기 없음.
    - 그래프(`llama_stage_cut`): 전체를 만든 뒤 레이어 lo-1 출력(`l_out`/`l_last`)을 입력으로, 구간 밖 텐서에 닿는 노드를 뺌(순서·계산 표시 유지),
      뒤 단계가 있으면 레이어 hi-1 출력이 결과. 결과가 구간 밖 상태에 닿으면 이유와 함께 거절. 비인과(확산) 모델은 거절.
    - 구간 밖 레이어의 융합 연산 검사(Flash Attention 자동 판정)는 건너뜀. 구간을 주지 않으면 기존 경로 그대로.
  - 확인(실제 모델 없음): llama.cpp `test-llama-archs -l 4 -o DIR`의 아키텍처별 무작위 4층 모델 134개.
    - `test_stage_llama_archs.py`(한 프로세스, 2·3·4단계 7가지 사슬 vs 전체, logit 비트 비교) CPU: 122개 모든 분할 동일, hy_v4 일부 경계만,
      거절 11(매 레이어가 토큰 임베딩을 읽음 3, 레이어 출력 표시 없음 4, 비인과 4), 실패 0.
      CUDA: 같은 결과에 llama4-moe 분할 하나(0,3,4)만 생성 첫 열부터 최대 7.9e-5 차이 — 단일 실행에서 경계 양쪽 연산을 묶는 CUDA 융합이
      분할에선 불가능해서이며 `GGML_CUDA_DISABLE_FUSION=1`이면 동일.
    - `test_stage_llama.py`(실행기, 프로세스+TCP): llama, gemma3(SWA), qwen35moe(GDN 혼합), qwen4exp(Flash-Next 계열, hc), deepseek32(DSA)
      × 2·3·4단계, 복사 추측, verify, 거절 — CPU 244, CUDA(FA 자동) 244 통과.
  - P3로: 거절된 경계(임베딩을 매 레이어가 읽는 구조, Gemma 공유 KV 등 부가 상태), 레이어 출력 표시가 없는 아키텍처(`l_out` 추가).
  - 남은 P2: Strata 네이티브(`--kind native`).
- **P2 (2/2) Strata 네이티브: 보류 (2026-10-28).** 네이티브 엔진은 Flash-Next 전용 커널·팩·전문가 프로필이 필요하고 설정·실행이
  `src/program/generate.cpp`의 한 함수(1만 줄 이상)에 묶여 있으며, 이를 받아들이는 소형 고정 파일이 없어 이 PC에서 분할 = 단일을 확인할 수단이 없다.
  검증 없는 변경을 운영 네이티브 엔진에 넣지 않았다. 연결 지점은 확인해 둠: `Verifier::set_stage(lo, hi, handoff_in, handoff_out)`와
  `set_next`의 위임(약 15곳)을 원격 단계로 바꾸면 된다. Flash-Next 계열은 `--kind llama`(qwen4exp)로 분할·운영 경로 모두 확인됨.
- **P3 완료 (2026-10-28):**
  - 레이어 출력 표시 추가: maion-coder, nemotron-h(+moe), plamo2 → 모든 분할 동일.
  - 입력층을 매 레이어가 읽는 구조(kimi-k3, talkie, Gemma 4의 레이어별 입력): llama.cpp가 "입력층 필요"를 알리면 그 단계가 입력층도 함께
    적재(`layer_inputs`, 자동 재시도). `blk.N.` 이름이 없는 전역 텐서(Gemma의 `per_layer_model_proj` 등)도 입력층처럼 다룸.
  - Gemma 4: llama.cpp 시험 도구의 gemma4 고정 파일을 살림(`ILLAMA_GEMMA4_FIXTURE=1`, 공유 KV 변형 `ILLAMA_GEMMA4_SHARED_KV=5`; 저장기에
    gemma4 키·텐서 추가). 공유 KV 없음: 11가지 분할 모두 비트 동일. 공유 KV: 공유 레이어와 KV 원천 레이어를 같은 단계에 두는 경계는 동일,
    가로지르는 경계는 원천 KV(`cache_k_l3`)가 필요하다고 거절. `engines.SOLO_ONLY` 해제.
  - 남은 거절: hrm_text(레이어 간 상태), hy_v4 경계 1·3(레이어 0·2의 가중치를 뒤 레이어가 읽음), 확산 모델 4, Gemma 공유 KV를 가로지르는 경계
    (KV 전송은 ds41의 Patch 방식으로 가능하나 미구현).
  - 확인: 136개 고정 파일 CPU 129개 모든 분할 동일, 일부 경계 2, 거절 5, 실패 0. CUDA는 같고 llama4-moe·maion-coder 각 1~2 분할만 융합 차이(≤1.2e-4,
    `GGML_CUDA_DISABLE_FUSION=1`이면 동일).
- **P4 (2026-10-28):**
  - 레이어별 파일 자르기: `llama_stage_slice` / `illama slice --model F --layers LO:HI [--inputs] --out F2`. 자기 레이어 텐서만 담고, 빠진 텐서의
    이름·형식·모양은 `illama.stage.absent.*`, 구간은 `illama.stage.lo/hi`, 원본 정체는 `illama.stage.source`. 적재하면 그 구간이 자동 적용.
    136개 고정 파일 모든 분할을 잘라 낸 파일로 실행해도 자르지 않은 것과 같은 결과(129 동일, 실패 0).
  - 운영 연결(llama.cpp 계열): 마지막 구간을 가진 PC에서 `illama serve --stage-prev HOST:PORT [--layers LO:N]`(llama.cpp 서버 그대로: 토크나이저,
    채팅 템플릿, 샘플링, API), 앞 구간은 `illama stage --kind llama ... --hidden-out` 사슬이 계산해 hidden만 돌려줌. 서버의 캐시 비우기·뒤 잘라내기는
    원격 단계에 전달(Truncate), 위치 이동·복사·상태 체크포인트는 쓰지 않음(`--ctx-checkpoints 0`, 문맥 이동 끔, 한 시퀀스).
    `test_stage_serve.py`: llama / gemma3 / qwen4exp × 단일 파일·잘라 낸 파일 × 원격 단계 1·2개, 단일 서버와 토큰·확률 동일(CPU 63, GPU 63).
  - 연결 관리자: 레이어 배치 화면에서 여러 PC로 저장한 llama.cpp 모델은 다음 실행부터 그 배치대로 실행(`llama_stages.py`; 마지막 구간은 이 PC,
    각 PC 작업기의 `/worker/stage/start|stop`, 세션 키, 각 PC의 연산 포트). 서버 KV 형식을 단계에도 적용.
    `test_llama_stages.py`: 3개 아키텍처, 실행·정지 경로 포함 단일 PC 실행과 동일(15).
  - DeepSeek 운영 전환: 앞/뒤 단계를 `illama stage --kind ds41`로 실행하는 것이 기본(사용자 결정 2026-10-28, 다른 모델과 같은 방식). 설정 `"stage-runner": false`면 예전 --role front/back. `test_pc_connect.py`(새 방식)와 `--old-runner`(예전) 모두 통과.
  - 파일 섞기(키메라, 사용자 요청 2026-10-28): 레이어 배치의 구간마다 자기 모델 파일을 지정. 단계는 `--mix`, 서버는 `--stage-mix`.
    섞을 때는 정체·구간 연속성 차이를 경고만 하고, 맞지 않는 것(hidden 폭, 어휘 밖 토큰)은 실행 중 오류. 서버(마지막 구간)는 시작 전
    데이터 없는 시험 적재로 입력층 필요 여부를 확인해 함께 적재. `test_stage_mix.py`(24): 원본 F32 + 미세조정 Q8_0 = 합친 파일과 토큰·확률 동일,
    --mix 없으면 거절, llama+qwen3 실행·경고, llama+gemma4(폭 다름) 실행 중 오류. `test_llama_stages.py` 섞기 배치 포함 20.
    고친 숨은 문제: Windows llama.cpp가 인자 개수만 같으면 원래 명령줄로 바꿔 읽던 것(`illama serve`가 인자를 빼고 더하면 우연히 맞을 수 있음) →
    모든 ASCII 인자가 같을 때만.
  - 분할 실행의 추측·메모리 맞춤·문맥 (사용자 요청 2026-10-29): 분할 배치와 한 PC 프리셋도 마지막 구간 모델의 초안 모델·MTP와 `--fit`을 그대로
    쓰고, 문맥은 채팅창의 입력+출력 컨텍스트(학습 문맥이 상한, 바뀌면 다시 적재). 틀린 초안은 Truncate로 앞 단계도 되돌림: 순환 상태 모델은
    단계가 `--rollback N`(초안 수+1)만큼 상태를 보관(llama.cpp `n_rs_seq`). 초안 모델 파일에는 레이어 범위를 걸지 않음(범위는 대상 파일 경로에만),
    MTP 컨텍스트는 자르지 않고 원격 입력도 받지 않음, MTP를 쓰면 서버가 입력층도 적재. 서버의 RAM 프롬프트 캐시(기본 8 GiB)는 분할 중 끔
    (서버 쪽 레이어만 되살려 앞 단계와 어긋남). `test_chain_spec.py`(136): llama·qwen35·gemma3 × 초안 4종(전부 거절·일부 채택·전부 채택)
    토큰은 초안 없는 단일 실행과 같고, 확률은 같은 초안의 단일 실행과 동일(qwen35는 반올림 차 4.8e-7). MTP 초안은 고정 파일이 없어 미확인.
  - 그래프 크기(코덱스 발견, 2026-10-28 gemma4 12B 세 모델 섞기): 단계 그래프는 자르기 전 전체를 만들므로 `n_tensors()`에 형태만 있는 텐서도 셈.
    64층 고정 파일의 30:31 단계가 수정 전 `GGML_ASSERT(cgraph->n_nodes < cgraph->size)`, 수정 후 정상(`test_chain_spec.py`에 포함).
  - 남은 것: 두 PC 실제 연결 확인(사용자 결정), asdasd 업데이트 묶음 전달(승인 필요), 네이티브 경로.
- **지휘 위치 통일 (2026-10-30, 사용자 요청 "두 실행기를 하나로"):** llama.cpp 계열도 DeepSeek처럼 API를 받는 PC가 지휘하고, 마지막 구간이 다른 PC여도 된다.
  - 전: 마지막 구간 = API 서버(`illama serve --stage-prev --layers LO:N`)여야 해서 마지막 행이 원격이면 거부.
  - 후: 마지막 행이 원격이면 이 PC 서버는 출력 헤드만(`--layers N:N`), 사슬의 마지막 단계는 마지막 층까지 계산하고 헤드 대신 그 행을
    돌려줌(`--hidden-out`을 마지막 층에서도 허용 → llama.cpp `layer_no_head`). 샘플링·추측 검증·되돌리기·API는 계속 이 PC. 배치 순서는 그대로.
  - llama.cpp: `[n_layer, n_layer)` 헤드 전용 범위, `layer_no_head`. 아키텍처가 마지막 층에서 답이 필요한 행만 남기면(inp_out_ids) 헤드 전용
    단계는 사슬이 준 전체 행에서 그 행만 고름(`llm_graph_input_stage::outputs_only`). 행 크기는 그 앞 층 출력에서(하이퍼 연결처럼 토큰당 여러 벡터).
  - 헤드 없는 마지막 단계는 어느 행이 필요한지 모르므로 마지막 층 FFN을 모든 행에 계산(단독 실행은 필요한 행만): CPU는 비트 동일,
    GPU는 행렬곱 크기가 달라 로그확률 차 최대 9.5e-6(gemma3), 토큰 동일.
  - ds41·toy 종류는 헤드 없는 단계를 거절(DeepSeek은 원래 앞 단계가 지휘해 해당 없음).
  - 같이 고친 것: 연결 관리자가 원격 구간 엔진을 PATH에 `runtime\cuda` 없이 띄워, CUDA 툴킷이 없는 PC(asdasd)에서 출력 없이 0xC0000135로 종료
    ("the stage did not start"). `layout.engine_env()` 사용, 빈 로그면 종료 코드 표시.
