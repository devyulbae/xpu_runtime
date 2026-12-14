//! xpuruntime 코어.
//!
//! 언어 중립 엔진의 중심 크레이트다. 하드웨어별 코드는 들어오지 않고,
//! 아래 추상화만 정의한다.
//!
//! - [`backend::Backend`]: 가속기 계열 하나 (CUDA, HIP, Metal ...)
//! - [`kernel::Kernel`]: 연산 하나를 특정 백엔드에서 실행하는 구현
//! - [`policy::KernelPolicy`]: 연산별로 어떤 커널을 쓸지 명시 (Policy as Code)
//! - [`dispatcher::Dispatcher`]: 정책에 따라 커널을 고르고, 고른 근거를 기록

pub mod backend;
pub mod device;
pub mod dispatcher;
pub mod error;
pub mod kernel;
pub mod op;
pub mod policy;
pub mod registry;
pub mod tensor;

pub use error::{Error, Result};

/// 크레이트 버전 (C ABI와 언어 바인딩이 같은 값을 노출한다).
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
