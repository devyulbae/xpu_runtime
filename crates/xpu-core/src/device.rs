use crate::backend::BackendKind;

/// 장치 하나의 정적 정보.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceInfo {
    pub backend: BackendKind,
    /// 백엔드 안에서의 순번.
    pub index: u32,
    pub name: String,
    /// 알 수 없으면 None.
    pub total_memory_bytes: Option<u64>,
}

/// 실행 대상 장치 지정 (백엔드 + 순번).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DeviceId {
    pub backend: BackendKind,
    pub index: u32,
}
