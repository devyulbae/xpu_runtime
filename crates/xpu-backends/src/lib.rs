//! 가속기 계열별 런타임.
//!
//! 각 모듈은 [`xpu_core::backend::Backend`]를 구현한다. CPU를 뺀 나머지는
//! 아직 빈 껍데기이며 `is_available()`이 false를 돌려준다.
//! 백엔드를 추가하는 방법은 CONTRIBUTING.md의 "새 백엔드 추가"를 본다.

use std::sync::Arc;

use xpu_core::registry::BackendRegistry;

#[cfg(feature = "ascend")]
pub mod ascend;
pub mod cpu;
#[cfg(feature = "cuda")]
pub mod cuda;
#[cfg(feature = "hip")]
pub mod hip;
#[cfg(feature = "metal")]
pub mod metal;
#[cfg(feature = "neuron")]
pub mod neuron;
#[cfg(feature = "tenstorrent")]
pub mod tenstorrent;
#[cfg(feature = "vulkan")]
pub mod vulkan;

/// 빈 백엔드를 한 줄로 정의하는 매크로. 실제 구현이 시작되면 모듈째 교체한다.
#[allow(unused_macros)]
macro_rules! stub_backend {
    ($ty:ident, $kind:expr) => {
        /// 아직 구현하지 않은 백엔드. 장치가 없는 것으로 보고한다.
        #[derive(Debug, Default)]
        pub struct $ty;

        impl xpu_core::backend::Backend for $ty {
            fn kind(&self) -> xpu_core::backend::BackendKind {
                $kind
            }
            fn is_available(&self) -> bool {
                false
            }
            fn devices(&self) -> xpu_core::Result<Vec<xpu_core::device::DeviceInfo>> {
                Err(xpu_core::Error::NotImplemented(concat!(
                    stringify!($ty),
                    "::devices"
                )))
            }
        }
    };
}
#[allow(unused_imports)]
pub(crate) use stub_backend;

/// 이 빌드에 포함된 백엔드를 모두 등록한 레지스트리.
pub fn default_registry() -> BackendRegistry {
    let mut reg = BackendRegistry::new();
    reg.register(Arc::new(cpu::CpuBackend));
    #[cfg(feature = "cuda")]
    reg.register(Arc::new(cuda::CudaBackend));
    #[cfg(feature = "hip")]
    reg.register(Arc::new(hip::HipBackend));
    #[cfg(feature = "metal")]
    reg.register(Arc::new(metal::MetalBackend));
    #[cfg(feature = "vulkan")]
    reg.register(Arc::new(vulkan::VulkanBackend));
    #[cfg(feature = "tenstorrent")]
    reg.register(Arc::new(tenstorrent::TenstorrentBackend));
    #[cfg(feature = "ascend")]
    reg.register(Arc::new(ascend::AscendBackend));
    #[cfg(feature = "neuron")]
    reg.register(Arc::new(neuron::NeuronBackend));
    reg
}

#[cfg(test)]
mod tests {
    use super::*;
    use xpu_core::backend::BackendKind;

    #[test]
    fn cpu_is_always_available() {
        let reg = default_registry();
        assert!(reg.available().contains(&BackendKind::Cpu));
        let devices = reg.get(BackendKind::Cpu).unwrap().devices().unwrap();
        assert_eq!(devices.len(), 1);
    }

    #[cfg(feature = "all")]
    #[test]
    fn stubs_register_but_are_unavailable() {
        let reg = default_registry();
        assert_eq!(reg.registered().len(), BackendKind::ALL.len());
        assert_eq!(reg.available(), vec![BackendKind::Cpu]);
    }
}
