//! Vulkan 컴퓨트 백엔드 (빈 껍데기). Intel/AMD/NVIDIA/Qualcomm GPU 공용 경로.
//!
//! TODO: 인스턴스·물리 장치 열거, SPIR-V 모듈 로드, 컴퓨트 파이프라인.
//! OS: Linux, Windows, Android. CI에서는 Mesa lavapipe(소프트웨어 Vulkan)로 검증 예정.

crate::stub_backend!(VulkanBackend, xpu_core::backend::BackendKind::Vulkan);
