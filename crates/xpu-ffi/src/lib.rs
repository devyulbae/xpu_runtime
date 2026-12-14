//! xpuruntime C ABI.
//!
//! 모든 언어 바인딩(Java FFM, C#, Go, C++ ...)이 공유하는 계약이다.
//! Python만 예외로 PyO3로 코어를 직접 쓴다 (bindings/python).
//!
//! 규칙
//! - 함수 이름은 `xpu_` 접두사.
//! - 실패할 수 있는 함수는 상태 코드(`XpuStatus`, 0이 성공)를 돌려주고 결과는 out 포인터로 받는다.
//! - 반환하는 문자열은 모두 정적 수명이다. 호출자가 해제하지 않는다.
//! - 호환이 깨지는 변경은 [`XPU_ABI_VERSION`]을 올린다. `include/xpu.h`가 CI에서 검사된다.

use std::ffi::c_char;

use xpu_core::backend::BackendKind;

/// C ABI 호환 버전. 시그니처를 바꾸거나 지우면 올린다 (추가만 하면 그대로).
pub const XPU_ABI_VERSION: u32 = 1;

/// 상태 코드. 0이 성공이고 나머지는 `xpu_core::Error::code`와 같다.
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum XpuStatus {
    Ok = 0,
    BackendUnavailable = 1,
    NoKernel = 2,
    PolicyKernelNotFound = 3,
    NotImplemented = 4,
    InvalidArgument = 5,
}

fn status_of(err: &xpu_core::Error) -> XpuStatus {
    match err.code() {
        1 => XpuStatus::BackendUnavailable,
        2 => XpuStatus::NoKernel,
        3 => XpuStatus::PolicyKernelNotFound,
        4 => XpuStatus::NotImplemented,
        _ => XpuStatus::InvalidArgument,
    }
}

const VERSION_CSTR: &str = concat!(env!("CARGO_PKG_VERSION"), "\0");

/// 라이브러리 버전 문자열 (예: "0.0.20261214"). 정적 문자열이다.
#[unsafe(no_mangle)]
pub extern "C" fn xpu_version() -> *const c_char {
    VERSION_CSTR.as_ptr().cast()
}

/// C ABI 호환 버전.
#[unsafe(no_mangle)]
pub extern "C" fn xpu_abi_version() -> u32 {
    XPU_ABI_VERSION
}

/// 백엔드 이름 (예: "cuda"). 알 수 없는 값이면 NULL.
#[unsafe(no_mangle)]
pub extern "C" fn xpu_backend_name(kind: i32) -> *const c_char {
    let name: Option<&'static std::ffi::CStr> = match kind_from_i32(kind) {
        Some(BackendKind::Cpu) => Some(c"cpu"),
        Some(BackendKind::Cuda) => Some(c"cuda"),
        Some(BackendKind::Hip) => Some(c"hip"),
        Some(BackendKind::Metal) => Some(c"metal"),
        Some(BackendKind::Vulkan) => Some(c"vulkan"),
        Some(BackendKind::Tenstorrent) => Some(c"tenstorrent"),
        Some(BackendKind::Ascend) => Some(c"ascend"),
        Some(BackendKind::Neuron) => Some(c"neuron"),
        None => None,
    };
    name.map_or(std::ptr::null(), |s| s.as_ptr())
}

/// 이 빌드·이 머신에서 백엔드를 쓸 수 있으면 1, 아니면 0.
#[unsafe(no_mangle)]
pub extern "C" fn xpu_backend_is_available(kind: i32) -> i32 {
    let Some(kind) = kind_from_i32(kind) else {
        return 0;
    };
    xpu_backends::default_registry()
        .get(kind)
        .is_some_and(|b| b.is_available()) as i32
}

/// 백엔드의 장치 수를 `out_count`에 쓴다.
///
/// # Safety
/// `out_count`는 NULL이거나 쓸 수 있는 `u32` 한 개를 가리켜야 한다.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn xpu_device_count(kind: i32, out_count: *mut u32) -> XpuStatus {
    if out_count.is_null() {
        return XpuStatus::InvalidArgument;
    }
    let Some(kind) = kind_from_i32(kind) else {
        return XpuStatus::InvalidArgument;
    };
    let registry = xpu_backends::default_registry();
    let Some(backend) = registry.get(kind) else {
        return XpuStatus::BackendUnavailable;
    };
    match backend.devices() {
        Ok(devices) => {
            // SAFETY: 위에서 NULL 검사를 했고, 유효성은 호출자 계약이다.
            unsafe { *out_count = devices.len() as u32 };
            XpuStatus::Ok
        }
        Err(e) => status_of(&e),
    }
}

fn kind_from_i32(v: i32) -> Option<BackendKind> {
    BackendKind::ALL.into_iter().find(|k| *k as i32 == v)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CStr;

    #[test]
    fn version_matches_core() {
        let v = unsafe { CStr::from_ptr(xpu_version()) };
        assert_eq!(v.to_str().unwrap(), xpu_core::VERSION);
    }

    #[test]
    fn backend_names_match_core() {
        for k in BackendKind::ALL {
            let n = unsafe { CStr::from_ptr(xpu_backend_name(k as i32)) };
            assert_eq!(n.to_str().unwrap(), k.name());
        }
        assert!(xpu_backend_name(99).is_null());
    }

    #[test]
    fn cpu_device_count() {
        let mut n = 0u32;
        let st = unsafe { xpu_device_count(BackendKind::Cpu as i32, &mut n) };
        assert_eq!(st, XpuStatus::Ok);
        assert_eq!(n, 1);
        assert_eq!(xpu_backend_is_available(BackendKind::Cpu as i32), 1);
    }

    #[test]
    fn null_out_pointer_is_rejected() {
        let st = unsafe { xpu_device_count(0, std::ptr::null_mut()) };
        assert_eq!(st, XpuStatus::InvalidArgument);
    }
}
