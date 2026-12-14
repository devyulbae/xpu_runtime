//! Tenstorrent 백엔드 (빈 껍데기). TT-Metalium(Apache-2.0) C++ API를 FFI로 감쌀 예정.
//!
//! OS: Linux.

crate::stub_backend!(
    TenstorrentBackend,
    xpu_core::backend::BackendKind::Tenstorrent
);
