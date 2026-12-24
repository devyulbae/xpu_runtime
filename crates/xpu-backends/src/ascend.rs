//! Huawei Ascend 백엔드 (빈 껍데기). CANN 런타임(aclrt*)을 FFI로 감쌀 예정.
//!
//! OS: Linux.

crate::stub_backend!(AscendBackend, xpu_core::backend::BackendKind::Ascend);
