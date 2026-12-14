//! CPU 백엔드: 기준 구현. 다른 백엔드 커널의 결과를 이 백엔드 결과와 비교해 검증한다.

use xpu_core::Result;
use xpu_core::backend::{Backend, BackendKind};
use xpu_core::device::DeviceInfo;

#[derive(Debug, Default)]
pub struct CpuBackend;

impl Backend for CpuBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::Cpu
    }

    fn is_available(&self) -> bool {
        true
    }

    fn devices(&self) -> Result<Vec<DeviceInfo>> {
        Ok(vec![DeviceInfo {
            backend: BackendKind::Cpu,
            index: 0,
            name: format!("cpu ({}-{})", std::env::consts::ARCH, std::env::consts::OS),
            total_memory_bytes: None,
        }])
    }
}
