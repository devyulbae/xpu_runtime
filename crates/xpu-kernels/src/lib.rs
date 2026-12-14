//! 직접 작성하는 커널의 등록 계층.
//!
//! 커널 소스는 저장소 루트 `kernels/<backend>/<op>/`에 둔다.
//! 이 크레이트는 소스를 빌드 산출물로 묶고, [`xpu_core::kernel::Kernel`]을 구현하는
//! 래퍼를 [`register_all`]로 레지스트리에 올린다.
//!
//! 뼈대 단계: 등록 경로만 있고 커널은 아직 하나도 없다.

use xpu_core::registry::KernelRegistry;

pub mod cpu;

/// 백엔드별 커널 모듈 자리. 기능 플래그를 켜면 해당 모듈의 `register`가 호출된다.
macro_rules! backend_kernels {
    ($($feature:literal => $module:ident),* $(,)?) => {
        $(
            #[cfg(feature = $feature)]
            pub mod $module {
                /// TODO: `kernels/` 아래 소스를 로드하는 커널 래퍼를 등록한다.
                pub fn register(_reg: &mut xpu_core::registry::KernelRegistry) {}
            }
        )*

        /// 이 빌드에 포함된 모든 커널을 등록한다.
        pub fn register_all(reg: &mut KernelRegistry) {
            cpu::register(reg);
            $(
                #[cfg(feature = $feature)]
                $module::register(reg);
            )*
        }
    };
}

backend_kernels! {
    "cuda" => cuda,
    "hip" => hip,
    "metal" => metal,
    "vulkan" => vulkan,
    "tenstorrent" => tenstorrent,
    "ascend" => ascend,
    "neuron" => neuron,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn skeleton_registers_no_kernels_yet() {
        let mut reg = KernelRegistry::new();
        register_all(&mut reg);
        assert!(reg.is_empty());
    }
}
