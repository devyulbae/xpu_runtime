//! Apple Metal 백엔드 (빈 껍데기).
//!
//! TODO: MTLCreateSystemDefaultDevice, .metallib 로드, 커맨드 큐.
//! OS: macOS.

crate::stub_backend!(MetalBackend, xpu_core::backend::BackendKind::Metal);
