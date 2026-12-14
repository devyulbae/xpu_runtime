use crate::Result;
use crate::device::DeviceInfo;

/// 지원 대상 가속기 계열. 공개 커널 인터페이스가 있는 계열만 둔다.
/// (Groq LPU, Cerebras 등은 커널 매핑 대상이 아니라 엔진 계층에서 다룬다.)
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(i32)]
pub enum BackendKind {
    /// 기준 구현. 모든 OS. 다른 백엔드 결과를 검증하는 기준값을 낸다.
    Cpu = 0,
    /// NVIDIA GPU. Linux, Windows.
    Cuda = 1,
    /// AMD GPU (ROCm/HIP). Linux (Windows 범위는 확인 필요).
    Hip = 2,
    /// Apple GPU. macOS.
    Metal = 3,
    /// Vulkan 계열 GPU (Intel/AMD/NVIDIA/Qualcomm). Linux, Windows, Android.
    Vulkan = 4,
    /// Tenstorrent (TT-Metalium). Linux.
    Tenstorrent = 5,
    /// Huawei Ascend (Ascend C / CANN). Linux.
    Ascend = 6,
    /// AWS Trainium (NKI). Linux, 클라우드 전용.
    Neuron = 7,
}

impl BackendKind {
    pub const ALL: [BackendKind; 8] = [
        BackendKind::Cpu,
        BackendKind::Cuda,
        BackendKind::Hip,
        BackendKind::Metal,
        BackendKind::Vulkan,
        BackendKind::Tenstorrent,
        BackendKind::Ascend,
        BackendKind::Neuron,
    ];

    /// 정책 파일과 커널 ID에서 쓰는 이름.
    pub fn name(self) -> &'static str {
        match self {
            BackendKind::Cpu => "cpu",
            BackendKind::Cuda => "cuda",
            BackendKind::Hip => "hip",
            BackendKind::Metal => "metal",
            BackendKind::Vulkan => "vulkan",
            BackendKind::Tenstorrent => "tenstorrent",
            BackendKind::Ascend => "ascend",
            BackendKind::Neuron => "neuron",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|k| k.name() == name)
    }
}

/// 가속기 계열 하나의 런타임. 메모리·스트림 관리와 장치 열거를 맡는다.
/// 커널 실행은 [`crate::kernel::Kernel`]이 맡는다.
pub trait Backend: Send + Sync {
    fn kind(&self) -> BackendKind;

    /// 이 빌드·이 머신에서 실제로 쓸 수 있는지. 드라이버가 없으면 false.
    fn is_available(&self) -> bool;

    fn devices(&self) -> Result<Vec<DeviceInfo>>;
}
