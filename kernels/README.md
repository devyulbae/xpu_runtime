# kernels/

직접 작성하는 커널 소스의 자리입니다. 뼈대 단계라 아직 커널은 없습니다.

## 규칙

- 경로: `kernels/<backend>/<op>/<variant>.<ext>`
- 커널 ID: `<op>.<backend>.<variant>` (예: `matmul.cuda.tiled_16x16`). 정책 파일이 이 ID로 커널을 고정합니다.
- 모든 커널은 CPU 기준 구현(`crates/xpu-kernels/src/cpu.rs`)과 수치 비교 테스트를 함께 둡니다.

| 백엔드 | 폴더 | 언어 / 산출물 | 비고 |
|---|---|---|---|
| CPU | `crates/xpu-kernels/src/cpu.rs` | Rust | 기준값 |
| CUDA | `kernels/cuda/` | CUDA C++ → PTX | NVIDIA |
| HIP | `kernels/hip/` | HIP C++ → code object | AMD |
| Metal | `kernels/metal/` | Metal Shading Language → metallib | Apple |
| Vulkan | `kernels/vulkan/` | GLSL 또는 Slang → SPIR-V | Intel/AMD/NVIDIA/Qualcomm 공용 |
| Tenstorrent | `kernels/tenstorrent/` | TT-Metalium C++ 컴퓨트 커널 | |
| Ascend | `kernels/ascend/` | Ascend C | |
| Neuron | `kernels/neuron/` | NKI (Python) | AWS Trainium, CPU 시뮬레이터로 검증 |

## 첫 대상 연산

`matmul`, `softmax`, `layernorm`, `attention` (`crates/xpu-core/src/op.rs`의 `OpKind`)
