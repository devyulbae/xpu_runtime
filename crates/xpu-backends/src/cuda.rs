//! NVIDIA CUDA 백엔드 (빈 껍데기).
//!
//! TODO: 드라이버 API 동적 로드(cuInit, cuDeviceGet), 메모리·스트림, PTX 로드.
//! OS: Linux, Windows.

crate::stub_backend!(CudaBackend, xpu_core::backend::BackendKind::Cuda);
