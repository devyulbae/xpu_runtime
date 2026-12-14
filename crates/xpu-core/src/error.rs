use std::fmt;

/// 코어 전체에서 쓰는 에러. C ABI에서는 [`Error::code`]로 정수 코드가 된다.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// 이 빌드에 포함되지 않았거나 아직 구현되지 않은 백엔드.
    BackendUnavailable(String),
    /// 해당 연산을 처리할 커널이 없음.
    NoKernel {
        op: String,
        backend: String,
    },
    /// 정책이 지정한 커널 ID가 레지스트리에 없음.
    PolicyKernelNotFound {
        op: String,
        kernel_id: String,
    },
    /// 뼈대 단계에서 아직 구현하지 않은 기능.
    NotImplemented(&'static str),
    InvalidArgument(String),
}

impl Error {
    /// C ABI용 안정 에러 코드. 값은 한 번 정하면 바꾸지 않는다.
    pub fn code(&self) -> i32 {
        match self {
            Error::BackendUnavailable(_) => 1,
            Error::NoKernel { .. } => 2,
            Error::PolicyKernelNotFound { .. } => 3,
            Error::NotImplemented(_) => 4,
            Error::InvalidArgument(_) => 5,
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::BackendUnavailable(b) => write!(f, "backend unavailable: {b}"),
            Error::NoKernel { op, backend } => write!(f, "no kernel for op {op} on {backend}"),
            Error::PolicyKernelNotFound { op, kernel_id } => {
                write!(
                    f,
                    "policy pins {kernel_id} for {op}, but it is not registered"
                )
            }
            Error::NotImplemented(what) => write!(f, "not implemented yet: {what}"),
            Error::InvalidArgument(msg) => write!(f, "invalid argument: {msg}"),
        }
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;
