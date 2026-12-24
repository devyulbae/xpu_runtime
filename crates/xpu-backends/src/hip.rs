//! AMD HIP/ROCm 백엔드 (빈 껍데기).
//!
//! TODO: hipInit, 장치 열거, 코드 오브젝트(.hsaco) 로드.
//! OS: Linux. Windows HIP SDK 범위는 확인 필요.

crate::stub_backend!(HipBackend, xpu_core::backend::BackendKind::Hip);
