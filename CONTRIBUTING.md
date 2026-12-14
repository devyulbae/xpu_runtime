# xpuruntime에 기여하기

xpuruntime은 **오픈 소스·비영리**로 운영되며, 커뮤니티 기여를 환영합니다.

## 어떻게 기여할 수 있나요?

- **버그 리포트**: [Issues](https://github.com/devyulbae/xpu_runtime/issues)에서 Bug report 템플릿으로 이슈를 열어 주세요.
- **기능 제안**: Feature request 템플릿으로 아이디어를 공유해 주세요.
- **코드/문서 기여**: 아래 개발 환경 설정 후 PR을 보내 주세요. `good first issue` / `help wanted` 라벨이 붙은 이슈부터 도전해 보시면 좋습니다.

## 개발 환경 설정

1. **저장소 클론**
   ```bash
   git clone https://github.com/devyulbae/xpu_runtime.git
   cd xpu_runtime
   ```

2. **Python 환경 (필수)**
   ```bash
   py -3.14 -m venv venv
   # Windows: venv\Scripts\activate
   # Linux/macOS: source venv/bin/activate
   pip install -e ".[dev]"
   ```

3. **테스트 실행**
   ```bash
   pytest tests/python -v
   ```

4. **C++/CUDA 빌드 (선택)**  
   CUDA Toolkit + CMake가 있는 환경에서만 필요합니다.  
   자세한 내용은 [docs/plans/07_build_packaging.md](docs/plans/07_build_packaging.md)를 참고하세요.

## Pull Request 절차

1. 이 저장소를 fork한 뒤, 본인 fork에서 브랜치를 만듭니다.
2. 변경 후 `pytest tests/python -v`로 테스트가 통과하는지 확인합니다.
3. PR을 열 때 **어떤 이슈를 다루는지**, **변경 요약**을 적어 주세요.
4. 리뷰 반영 후 maintainer가 머지합니다.

## 코드 스타일

- **Python**: [Ruff](https://docs.astral.sh/ruff/), [Black](https://black.readthedocs.io/) 스타일을 따릅니다. (`pip install -e ".[dev]"` 시 포함)
- **C++**: 프로젝트 내 기존 스타일(들여쓰기, 네이밍)을 유지해 주세요.

## Rust 코어 (rust-core 브랜치, 전환 중)

xpuruntime의 핵심 엔진을 Rust로 옮기고 있습니다. 설계와 단계는 [docs/rust/PLAN.md](docs/rust/PLAN.md)를 보세요.

### 구조

| 경로 | 역할 |
|---|---|
| `crates/xpu-core` | 디바이스·텐서·백엔드·커널 trait, 정책(KernelPolicy), 디스패처 |
| `crates/xpu-backends` | 가속기 계열별 런타임 (CPU 외에는 빈 껍데기, 기능 플래그로 켬) |
| `crates/xpu-kernels` | 직접 작성한 커널의 등록 계층 |
| `kernels/<backend>/` | 커널 소스 (CUDA, HIP, Metal, Vulkan, Tenstorrent, Ascend, NKI) |
| `crates/xpu-ffi` | 언어 공통 C ABI, 생성된 헤더 `include/xpu.h` |
| `bindings/python` | PyO3 바인딩 (전환 기간 패키지 이름 `xpuruntime-rs`) |
| `bindings/java` | JDK 22+ FFM 바인딩 |

### 개발 환경

Rust 버전은 `rust-toolchain.toml`(1.97.0)로 고정되어 rustup이 자동으로 맞춥니다.

```bash
cargo test --workspace --exclude xpuruntime-python
cargo test --workspace --exclude xpuruntime-python --all-features   # 모든 백엔드 껍데기 포함
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo fmt --all
```

고정 버전 (CI와 같게 유지):

| 도구 | 버전 |
|---|---|
| Rust | 1.97.0 |
| pyo3 | =0.30.1 |
| maturin | 1.16.0 |
| cbindgen | 0.29.4 |
| pytest | 8.4.2 |
| JDK (Java 바인딩) | 25 |

새 의존성은 `Cargo.toml`의 `[workspace.dependencies]`에 `=x.y.z`로 정확히 고정해 추가하고, PR에 이유를 적어 주세요.

### C ABI를 바꿀 때

```bash
cargo install cbindgen --version =0.29.4 --locked
cbindgen --config crates/xpu-ffi/cbindgen.toml --crate xpu-ffi --output crates/xpu-ffi/include/xpu.h
```

생성된 `xpu.h`를 함께 커밋합니다. CI가 헤더와 소스가 어긋나면 실패시킵니다. 함수 시그니처를 바꾸거나 지우면 `XPU_ABI_VERSION`을 올립니다.

### 새 커널 추가

1. `kernels/<backend>/<op>/<variant>.<ext>`에 소스를 둡니다. 커널 ID는 `<op>.<backend>.<variant>`입니다.
2. `crates/xpu-kernels`의 해당 백엔드 모듈에서 `Kernel` trait을 구현한 래퍼를 등록합니다.
3. CPU 기준 구현과 수치를 비교하는 테스트를 넣습니다. 하드웨어가 필요한 테스트는 `#[ignore]`로 두고 PR에 실행한 장치를 적어 주세요.

### 새 백엔드 추가

1. `xpu_core::backend::BackendKind`에 끝에 이어서 추가합니다 (기존 번호는 C ABI라 바꾸지 않습니다).
2. `crates/xpu-backends`와 `crates/xpu-kernels`에 같은 이름의 기능 플래그와 모듈을 추가합니다.
3. 공개 커널 인터페이스가 있는 가속기만 대상입니다. Groq LPU처럼 API로만 쓸 수 있는 장치는 엔진 계층에서 다룹니다.

### PR과 리뷰

- 모든 PR은 메인테이너(@devyulbae)의 승인 후 머지됩니다 (`.github/CODEOWNERS`).
- 처음 기여하시는 분의 PR은 CI 실행도 메인테이너 승인 후 시작됩니다.

## 행동 강령

참여 시 서로 존중하는 커뮤니티를 위해, 상대방을 비하하거나 차별하는 언행은 자제해 주세요.  
문제가 있을 경우 이슈나 maintainer에게 연락해 주시면 됩니다.

---

질문이 있으면 [Issues](https://github.com/devyulbae/xpu_runtime/issues)에 이슈를 열어 주세요.
