# xpuruntime Rust 코어 전환 계획

> 상태 (2026-12-14): **뼈대만 만들고 보류.** 커널은 직접 작성하기로 결정했고, 구현은 아직 없다.
> 표기: [확인] 원문 확인, [추측] 판단, [확인 필요] 아직 모름.

## 1. 목표

- 핵심 엔진(디바이스·메모리·스트림·커널 선택·실행)을 Rust 하나로 만든다.
- 언어별 패키지(Python, Java ...)는 얇은 바인딩만 둔다. 언어마다 엔진을 다시 짜지 않는다.
- 여러 가속기 계열과 OS에서 학습·추론에 쓰는 커널을 **직접 작성**해 매핑한다.
- 기존 철학 Policy as Code를 유지한다: 어떤 커널을 쓸지 정책으로 고정하고, 고른 근거를 기록한다.
- 외부 기여를 받되, 모든 머지는 메인테이너 승인 후.

## 2. 결정 사항

| 결정 | 내용 | 날짜 |
|---|---|---|
| 엔진 언어 | Rust | 2026-12-14 |
| 커널 | 직접 작성 (CubeCL 등 커널 생성기 위에 올리지 않음) | 2026-12-14 |
| 언어 경계 | 안정 C ABI(`crates/xpu-ffi`, cbindgen 생성 `xpu.h`) + Python만 PyO3 직접 | 2026-12-14 |
| 저장소 | 같은 저장소, `rust-core` 브랜치에서 새로 작성 | 2026-12-14 |
| 진행 | 뼈대 이후 보류 | 2026-12-14 |

검토했지만 고르지 않은 안: CubeCL 위에 커널 계층을 올리기. CubeCL 0.11.4는 CUDA·HIP·Metal·Vulkan·WebGPU·CPU로 JIT·자동 튜닝을 지원한다 [확인]. 직접 작성은 이와 겹치는 일을 하게 되므로, 차별점은 정책 계층·C ABI·CubeCL 미지원 가속기에서 찾아야 한다 [추측].

## 3. 가속기·OS

| BackendKind | 계열 | 커널 언어 | OS | 입수 |
|---|---|---|---|---|
| Cpu | 기준 구현 | Rust | 전부 | |
| Cuda | NVIDIA GPU | CUDA C++ → PTX | Linux, Windows | 구매 |
| Hip | AMD GPU | HIP C++ | Linux (Windows [확인 필요]) | 구매 |
| Metal | Apple GPU | MSL | macOS | 구매 |
| Vulkan | Intel/AMD/NVIDIA/Qualcomm GPU | GLSL/Slang → SPIR-V | Linux, Windows, Android | 구매 |
| Tenstorrent | Tenstorrent | TT-Metalium C++ (Apache-2.0) [확인] | Linux | 구매 |
| Ascend | Huawei Ascend | Ascend C [확인] | Linux | 구매(지역 제한) |
| Neuron | AWS Trainium | NKI (Python), CPU 시뮬레이터 있음 [확인] | Linux | AWS 전용 |

제외: Google TPU(커널은 Pallas/JAX, 클라우드 전용, Rust에서 직접 쓰기 어려움 [추측]), Groq LPU·Cerebras·SambaNova(공개 커널 인터페이스 없음 [확인]), 노트북 NPU(Core ML/QNN/OpenVINO 그래프 단위, 엔진 계층 대상), Intel Gaudi(단종 발표 [확인]).

## 4. 구조 (뼈대에 반영됨)

```
crates/xpu-core       BackendKind, Backend, DeviceInfo, TensorDesc, OpKind,
                      Kernel/KernelSpec/KernelId, KernelPolicy, Dispatcher(+선택 근거 로그)
crates/xpu-backends   cpu(동작) + cuda/hip/metal/vulkan/tenstorrent/ascend/neuron(빈 껍데기, 기능 플래그)
crates/xpu-kernels    백엔드별 커널 등록 자리 (커널 0개)
kernels/<backend>/    커널 소스 자리
crates/xpu-ffi        C ABI: xpu_version, xpu_abi_version, xpu_backend_name,
                      xpu_backend_is_available, xpu_device_count
bindings/python       PyO3 0.30.1 + maturin 1.16.0, 패키지 xpuruntime-rs
bindings/java         JDK 22+ FFM, 손으로 쓴 최소 호출
```

언어 바인딩 비교 요약: Python은 PyO3(휠·DLPack 연동이 쉬움), Java는 FFM+jextract(JDK 22 정식, 25 LTS [확인]), JDK 17 이하가 필요하면 JNI. UniFFI는 Java가 서드파티라 비권장.

## 5. 기존 C++/Python 코드 처리

- 개념 유지: KernelPolicy, ExecutionPolicy, 엔진 캐시 키, 실행 근거 로깅 (docs/plans/04, 06)
- Python API 모양 유지: `get_device_count`, `Device`, `create_openvino_session`
- Rust로 재작성: DeviceManager, MemoryManager, StreamManager, KernelRegistry, Dispatcher, BackendRegistry, Profiler
- 제거 예정 (아직 지우지 않음): CMake, cmake/Find*.cmake, pybind11 bindings, C++ 테스트, temp.py
- [확인 필요] PyPI에 `xpuruntime`가 배포됐는지. 전환 기간 Python 패키지는 `xpuruntime-rs`로 분리.

## 6. 다음 단계 (재개할 때)

1. 마일스톤 1: 버퍼·스트림 타입 확정 → `Kernel::launch` 시그니처 확정, CPU 기준 커널 matmul/softmax, KernelPolicy TOML 로드, 실행 근거 로그 출력
2. 첫 GPU 커널: Vulkan(SPIR-V) 경로 — CI에서 Mesa lavapipe로 하드웨어 없이 검증 가능 [확인 필요]
3. CUDA·Metal 커널, 실제 장치 테스트(self-hosted 러너, 비용은 별도 결정)
4. Java: jextract 생성 + Gradle, Python: DLPack 교환
5. 학습 경로: 역전파 커널, PyTorch 연동(DLPack + 커스텀 op)
6. Tenstorrent / Ascend / Neuron 백엔드

## 7. 테스트·CI (`.github/workflows/rust.yml`)

- Linux/Windows/macOS: fmt, clippy(-D warnings), 테스트(기본 + 모든 백엔드 껍데기)
- C ABI: cbindgen으로 헤더를 다시 만들어 커밋본과 다르면 실패, C 스모크 테스트
- Python: maturin 휠 빌드 + pytest
- Java: JDK 25로 컴파일·실행
- 하드웨어 백엔드: 지금은 컴파일만. 실제 장치 테스트는 나중에 라벨로 켜는 별도 러너

## 8. 외부 PR 흐름

- `.github/CODEOWNERS`: `* @devyulbae`, PR 템플릿, CONTRIBUTING의 Rust 절
- 저장소 설정에서 메인테이너가 직접 할 일 (이 브랜치는 설정을 바꾸지 않음):
  - main 브랜치 보호: PR 필수, 승인 1, Code Owners 리뷰 필수, CI 통과 필수, force push·삭제 금지
  - Actions: 첫 기여자 PR은 승인 후 실행
