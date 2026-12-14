use std::collections::BTreeMap;

use crate::kernel::KernelId;
use crate::op::OpKind;

/// 연산별로 쓸 커널을 명시적으로 고정하는 정책 (Policy as Code).
///
/// 지정이 없는 연산은 디스패처가 우선순위로 고르고, 그 사실을 기록한다.
/// TODO(milestone-1): TOML 파일 로드/저장 (의존성은 정확한 버전으로 고정해 추가).
#[derive(Debug, Clone, Default)]
pub struct KernelPolicy {
    pins: BTreeMap<OpKind, KernelId>,
    /// true면 고정이 없는 연산은 자동 선택하지 않고 에러를 낸다 (재현성 우선).
    pub strict: bool,
}

impl KernelPolicy {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn pin(mut self, op: OpKind, kernel: KernelId) -> Self {
        self.pins.insert(op, kernel);
        self
    }

    pub fn strict(mut self, strict: bool) -> Self {
        self.strict = strict;
        self
    }

    pub fn pinned(&self, op: OpKind) -> Option<&KernelId> {
        self.pins.get(&op)
    }
}
