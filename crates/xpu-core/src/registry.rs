use std::collections::BTreeMap;
use std::sync::Arc;

use crate::backend::{Backend, BackendKind};
use crate::kernel::{Kernel, KernelId, OpRequest};

/// 등록된 백엔드 목록. 전역 싱글톤 대신 값으로 들고 다닌다 (테스트하기 쉽게).
#[derive(Default)]
pub struct BackendRegistry {
    backends: BTreeMap<BackendKind, Arc<dyn Backend>>,
}

impl BackendRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register(&mut self, backend: Arc<dyn Backend>) {
        self.backends.insert(backend.kind(), backend);
    }

    pub fn get(&self, kind: BackendKind) -> Option<&Arc<dyn Backend>> {
        self.backends.get(&kind)
    }

    /// 등록된 백엔드 (빌드에 포함됐지만 장치가 없을 수도 있음).
    pub fn registered(&self) -> Vec<BackendKind> {
        self.backends.keys().copied().collect()
    }

    /// 지금 이 머신에서 쓸 수 있는 백엔드.
    pub fn available(&self) -> Vec<BackendKind> {
        self.backends
            .values()
            .filter(|b| b.is_available())
            .map(|b| b.kind())
            .collect()
    }
}

/// 등록된 커널 목록.
#[derive(Default)]
pub struct KernelRegistry {
    kernels: BTreeMap<KernelId, Arc<dyn Kernel>>,
}

impl KernelRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// 같은 ID가 이미 있으면 덮어쓰지 않고 false를 돌려준다.
    pub fn register(&mut self, kernel: Arc<dyn Kernel>) -> bool {
        let id = kernel.spec().id.clone();
        if self.kernels.contains_key(&id) {
            return false;
        }
        self.kernels.insert(id, kernel);
        true
    }

    pub fn get(&self, id: &KernelId) -> Option<&Arc<dyn Kernel>> {
        self.kernels.get(id)
    }

    pub fn len(&self) -> usize {
        self.kernels.len()
    }

    pub fn is_empty(&self) -> bool {
        self.kernels.is_empty()
    }

    /// 요청을 처리할 수 있는 커널 후보. 우선순위 높은 순, 같으면 ID 순 (결정적).
    pub fn candidates(&self, req: &OpRequest) -> Vec<Arc<dyn Kernel>> {
        let mut out: Vec<_> = self
            .kernels
            .values()
            .filter(|k| k.supports(req))
            .cloned()
            .collect();
        out.sort_by(|a, b| {
            b.spec()
                .priority
                .cmp(&a.spec().priority)
                .then_with(|| a.spec().id.cmp(&b.spec().id))
        });
        out
    }
}
