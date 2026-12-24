use crate::Result;
use crate::backend::BackendKind;
use crate::op::OpKind;
use crate::tensor::{DType, TensorDesc};

/// 커널 구현 하나를 가리키는 ID. 규칙: `<op>.<backend>.<variant>`
/// 예: `matmul.cuda.tiled_16x16`. 정책 파일은 이 ID로 커널을 고정한다.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct KernelId(pub String);

impl KernelId {
    pub fn new(op: OpKind, backend: BackendKind, variant: &str) -> Self {
        KernelId(format!("{}.{}.{}", op.name(), backend.name(), variant))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// 커널이 처리할 수 있는 범위. 디스패처가 후보를 거를 때 쓴다.
#[derive(Debug, Clone)]
pub struct KernelSpec {
    pub id: KernelId,
    pub op: OpKind,
    pub backend: BackendKind,
    pub dtypes: Vec<DType>,
    /// 같은 연산·백엔드 안에서 정책이 없을 때 고르는 순서 (클수록 먼저).
    pub priority: i32,
}

/// 실행 요청 하나.
#[derive(Debug, Clone)]
pub struct OpRequest {
    pub op: OpKind,
    pub backend: BackendKind,
    pub inputs: Vec<TensorDesc>,
}

impl OpRequest {
    /// 첫 입력의 자료형 (입력이 없으면 None).
    pub fn dtype(&self) -> Option<DType> {
        self.inputs.first().map(|t| t.dtype)
    }
}

/// 커널 구현. 각 백엔드의 커널 소스는 `kernels/<backend>/`에 두고
/// 이 trait을 구현하는 Rust 쪽 래퍼가 소스를 로드·실행한다.
///
/// 뼈대 단계에서는 실행 경로(버퍼·스트림)가 아직 없어서
/// `launch`는 설명용 시그니처만 둔다.
pub trait Kernel: Send + Sync {
    fn spec(&self) -> &KernelSpec;

    fn supports(&self, req: &OpRequest) -> bool {
        let spec = self.spec();
        spec.op == req.op
            && spec.backend == req.backend
            && req.dtype().is_none_or(|d| spec.dtypes.contains(&d))
    }

    /// TODO(milestone-1): 버퍼·스트림 타입이 생기면 시그니처를 확정한다.
    fn launch(&self, req: &OpRequest) -> Result<()>;
}
