//! CPU 기준 커널 자리. 다른 백엔드 커널의 정답값을 내는 용도라
//! 속도보다 읽기 쉬운 구현을 우선한다.
//!
//! TODO(milestone-1): matmul.cpu.naive, softmax.cpu.naive

use xpu_core::registry::KernelRegistry;

pub fn register(_reg: &mut KernelRegistry) {}
