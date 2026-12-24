//! AWS Trainium 백엔드 (빈 껍데기). 커널은 NKI(Python)로 작성하므로
//! Rust 쪽은 Neuron 런타임 호출과 NKI 산출물 로드만 맡을 예정. NKI CPU 시뮬레이터로 하드웨어 없이 검증 가능.
//!
//! OS: Linux (AWS 전용).

crate::stub_backend!(NeuronBackend, xpu_core::backend::BackendKind::Neuron);
