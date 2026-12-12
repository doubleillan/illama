# illama

Windows 기반 통합 로컬·다중 PC 분산 LLM 추론 엔진 및 관리 시스템입니다.  
단일 실행 파일(`bin/illama.exe`)로 **로컬 채팅**, **OpenAI 호환 API 서버**, **다중 PC 레이어 분할 추론**, **3계층 MoE 전문가 티어링(VRAM / RAM / SSD)**, **내장 비전 인코더**를 통합 제공합니다.

---

## 주요 기능

- **통합 바이너리 (`bin/illama.exe`)**: `stage | serve | slice | native | vision` 단일 진입점
- **다중 PC 분산 추론**: 레이어 분할(Layer Split), 증분 KV 전송, 원격 PC 작업기 원격 기동/중지, Tailscale/LAN 연동
- **3계층 MoE 전문가 배치 (VRAM → Pinned RAM → SSD)**
  - 동적 VRAM (`--vram-dynamic` / `--vram-phase`): 프리필 버퍼 확보를 위한 부분 축소 후 디코드 재확장
  - 동적 RAM (`--ram-dynamic`): 64 MiB 세그먼트 단위 **2 MiB Large Pages** (`PinnedArena::Segmented`, `SeLockMemoryPrivilege` 자동 활성화 및 세그먼트별 4 KiB 폴백) 기반 **O(Δ) 부분 축소(`shrink_arena`) 및 재확장(`grow_arena`)** — 기존 헤드 세그먼트를 재등록 없이 유지하면서 로드 직후, 프리필 축소 → 디코드 전환, 유휴 시점에 여유 RAM으로 SSD 상주 전문가를 자동 승격
  - 웹 UI에서 레이어별 전문가 티어 수동 이동 및 LRU 승격 정책(`lru_win`, `lru_min_miss`, `lru_cpu_first`) 실시간 조정
- **프리필·샘플링 최적화**: `ubatch (-ub)`, `prefill-async`, DRY/반복 페널티·샘플러 전체 옵션 지원
- **Engram 캐시 · 프리픽스 스냅샷 · 추측 실행(DSpark/Draft) · 내장 비전(`illama vision`)**
- **앱 통합**: 내장 웹 채팅(`app/chat/`), OpenAI 호환 API(`127.0.0.1:19443`), DeepSeekChan / Local Historia / 캐릭터챗 연동

---

## 빠른 실행

루트의 **`illama 실행.cmd`** 를 더블클릭합니다.

- `1`: 웹 관리자 화면 열기 (`http://127.0.0.1:19440/`) — 모델 적재, PC 연결, 전문가 배치 관리
- `2`: API/앱 연결 서버 켜기 (`http://127.0.0.1:19443/`) — 첫 요청 시 모델 자동 적재
- `3`: `scripts/` 관리 도구 폴더 열기

상세 문서:
- [한국어 클러스터 사용법](dev/tools/illama/cluster/README.ko.md)
- [PC 연결 및 원격 작업기 설정](dev/tools/illama/cluster/PC-CONNECTIONS.ko.md)
- [빌드·프로토콜 상세 (EN)](dev/tools/illama/cluster/README.md)

---

## 디렉터리 구조

| 경로 | 역할 | Git 추적 |
|---|---|---|
| `engine/` | 코어 C++/CUDA 엔진 (`include/`, `src/`, 벤더링된 `deps/illama/`) | O |
| `dev/tools/illama/engine/` | 통합 `illama` 진입점, MoE 3계층 티어, 분산 스테이지, CMake 정의 | O |
| `dev/tools/illama/cluster/` | 다중 PC 관리자, 엔진 런처, API 브리지, 프로파일 | O |
| `dev/tools/vision/` | 내장 비전 인코더 소스 (`illama_vision.cpp`) | O |
| `app/` | 웹 채팅 UI 및 서버 애플리케이션 | O |
| `scripts/` | 실행·빌드·진단·Git 업데이트 및 릴리스 패키징 스크립트 | O |
| `bin/` | 빌드된 `illama.exe`, `illama_stage.exe` | X (Releases 배포) |
| `models/`, `connection-data/`, `runtime/`, `.venv-client/` | PC별 모델, 설정, CUDA 런타임, Python 환경 | X (로컬 유지) |

---

## Windows 소스 빌드 (CUDA 13.2 + MSVC 2022 + Ninja)

```cmd
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
cmake -S . -B build -G Ninja ^
  -DCMAKE_BUILD_TYPE=Release ^
  -DCMAKE_CUDA_ARCHITECTURES=120a ^
  -DILLAMA_ENABLE_CUDA=ON ^
  -DILLAMA_GGML_CUDA=ON ^
  -DILLAMA_GGML_DIR=%CD:\=/%/engine/deps/illama ^
  -DILLAMA_PORTABLE=ON ^
  -DILLAMA_BUILD_TESTS=OFF ^
  -DILLAMA_BUILD_CONVERSATION_TESTS=OFF ^
  -DILLAMA_CLUSTER_SM120_MMQ=ON ^
  -DILLAMA_DENSE=ON ^
  -DILLAMA_MOE_FQ_OP=ON ^
  -DILLAMA_MOE_HC_MIX=ON ^
  -DILLAMA_MMQ_KQUANTS=ON ^
  -DILLAMA_NATIVE_EXPERTS=ON ^
  -DILLAMA_Q6K_EXPERTS=ON ^
  -DILLAMA_WITH_LLAMA=ON
cmake --build build --target illama illama_stage -j 8
```

- 빌드 결과물: `build\illama.exe`, `build\illama_stage.exe` → `bin\`으로 복사(실행 중일 때는 NTFS rename 핫스왑 권장)
- 릴리스용 바이너리 압축 패키지 생성:
  ```cmd
  python scripts\publish_release_zip.py
  ```
  → `dist\illama-bin-win-x64.zip` (`illama.exe` + `illama_stage.exe` + `SHA256SUMS.txt`)

---

## Git 기반 업데이트 (메인 PC & 원격 PC)

소스 코드는 Git(`main` 브랜치)으로, 컴파일된 바이너리는 GitHub Releases(또는 LAN 공유 폴더)로 분리 관리합니다.

### 메인 PC에서 배포

1. 위의 Windows CUDA 빌드를 구성한 PC에서 **`PUSH-GIT.bat`** 을 실행합니다.
2. 기존 추적 파일의 수정·삭제, 스테이징한 파일, 아직 푸시하지 않은 커밋을 확인합니다. 새 파일도 올리려면 `+`를 입력하고 목록에서 번호를 고릅니다. Enter를 누르면 새 파일은 제외됩니다.
3. `y`를 입력한 뒤 커밋 메시지를 적거나 Enter로 자동 작성합니다. 두 엔진의 증분 빌드와 ZIP 생성이 성공하면 소스를 `origin/main`에 푸시하고 GitHub 최신 릴리스를 게시합니다.
4. **배포 완료**가 표시되면 원격 PC에서 `UPDATE-GIT.bat`을 실행하고 작업기를 다시 시작합니다. 배포 도구는 실행 중인 엔진을 종료하지 않습니다.

`PUSH-GIT.bat --dry-run`으로 배포 대상을 미리 볼 수 있습니다. `PUSH-GIT.bat --verify`는 GitHub 최신 ZIP을 임시 폴더에 받아 로컬 실행 파일 두 개와 대조합니다. GitHub 인증에는 Git 자격 증명 관리자 또는 `GH_TOKEN`을 사용합니다. 소스 푸시 후 릴리스 게시가 실패하면 원인을 해결하고 같은 파일을 다시 실행하세요.

### 원격 PC에서 업데이트

1. **원격 PC 최초 1회 연결** (기존 `models/`, `connection-data/`, `.venv-client/`, `runtime/` 보존):
   ```powershell
   git init
   git remote add origin https://github.com/doubleillan/illama.git
   git fetch origin main
   git reset --hard origin/main
   ```
2. **바이너리 배포 소스 지정** (PC별 로컬 파일 `update_binary_source.txt`, Git 미추적):
   ```text
   https://github.com/doubleillan/illama/releases/latest/download/illama-bin-win-x64.zip
   ```
   *(Private 저장소는 `gh:doubleillan/illama`, 내부망 공유는 `\\MAIN-PC\illama-dist` 형식 지원)*
3. **업데이트 실행**:
   - 일반 업데이트: **`scripts\UPDATE-GIT.bat`** → `git pull --ff-only` + 구형 잔재 정리 + `SHA256SUMS.txt` 검증 후 `bin\illama.exe` 자동 핫스왑
   - 구형 파일까지 한 번에 GitHub 기준으로 덮어쓰기(최초 정리/재설치): **`scripts\SYNC-CLEAN-GIT.bat`** → `models/`, `runtime/`, `connection-data/`, `.venv-client/`, `bin/`만 보존하고 나머지 파일을 `origin/main`과 100% 동일하게 동기화 (`--dry-run`으로 미리보기 가능)
