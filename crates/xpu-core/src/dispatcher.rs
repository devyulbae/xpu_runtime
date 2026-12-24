use std::sync::Arc;

use crate::kernel::{Kernel, KernelId, OpRequest};
use crate::op::OpKind;
use crate::policy::KernelPolicy;
use crate::registry::KernelRegistry;
use crate::{Error, Result};

/// 커널을 고른 이유. 실행 근거 로그(explain)에 남긴다.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SelectionReason {
    /// 정책이 이 커널을 고정했다.
    PinnedByPolicy,
    /// 정책 지정이 없어 우선순위로 골랐다. 후보 수를 함께 남긴다.
    HighestPriority { candidates: usize },
}

/// 선택 기록 한 줄.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Decision {
    pub op: OpKind,
    pub kernel: KernelId,
    pub reason: SelectionReason,
}

/// 정책에 따라 커널을 고른다. 고른 결과는 모두 `log`에 남는다.
pub struct Dispatcher {
    registry: KernelRegistry,
    policy: KernelPolicy,
    log: Vec<Decision>,
}

impl Dispatcher {
    pub fn new(registry: KernelRegistry, policy: KernelPolicy) -> Self {
        Self {
            registry,
            policy,
            log: Vec::new(),
        }
    }

    pub fn select(&mut self, req: &OpRequest) -> Result<Arc<dyn Kernel>> {
        let (kernel, reason) = if let Some(id) = self.policy.pinned(req.op) {
            let kernel =
                self.registry
                    .get(id)
                    .cloned()
                    .ok_or_else(|| Error::PolicyKernelNotFound {
                        op: req.op.name().to_string(),
                        kernel_id: id.as_str().to_string(),
                    })?;
            if !kernel.supports(req) {
                return Err(Error::InvalidArgument(format!(
                    "pinned kernel {} does not support this request",
                    id.as_str()
                )));
            }
            (kernel, SelectionReason::PinnedByPolicy)
        } else {
            if self.policy.strict {
                return Err(Error::InvalidArgument(format!(
                    "strict policy has no pin for op {}",
                    req.op.name()
                )));
            }
            let candidates = self.registry.candidates(req);
            let n = candidates.len();
            let kernel = candidates
                .into_iter()
                .next()
                .ok_or_else(|| Error::NoKernel {
                    op: req.op.name().to_string(),
                    backend: req.backend.name().to_string(),
                })?;
            (kernel, SelectionReason::HighestPriority { candidates: n })
        };

        self.log.push(Decision {
            op: req.op,
            kernel: kernel.spec().id.clone(),
            reason,
        });
        Ok(kernel)
    }

    /// 지금까지 고른 기록 (실행 근거).
    pub fn decisions(&self) -> &[Decision] {
        &self.log
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::BackendKind;
    use crate::kernel::KernelSpec;
    use crate::tensor::{DType, TensorDesc};

    struct FakeKernel(KernelSpec);

    impl Kernel for FakeKernel {
        fn spec(&self) -> &KernelSpec {
            &self.0
        }
        fn launch(&self, _req: &OpRequest) -> Result<()> {
            Ok(())
        }
    }

    fn fake(variant: &str, priority: i32) -> Arc<dyn Kernel> {
        Arc::new(FakeKernel(KernelSpec {
            id: KernelId::new(OpKind::MatMul, BackendKind::Cpu, variant),
            op: OpKind::MatMul,
            backend: BackendKind::Cpu,
            dtypes: vec![DType::F32],
            priority,
        }))
    }

    fn req() -> OpRequest {
        OpRequest {
            op: OpKind::MatMul,
            backend: BackendKind::Cpu,
            inputs: vec![TensorDesc::new(DType::F32, vec![4, 4])],
        }
    }

    fn registry() -> KernelRegistry {
        let mut r = KernelRegistry::new();
        assert!(r.register(fake("naive", 0)));
        assert!(r.register(fake("tiled", 10)));
        assert!(
            !r.register(fake("tiled", 99)),
            "duplicate id must be rejected"
        );
        r
    }

    #[test]
    fn picks_highest_priority_without_policy() {
        let mut d = Dispatcher::new(registry(), KernelPolicy::new());
        let k = d.select(&req()).unwrap();
        assert_eq!(k.spec().id.as_str(), "matmul.cpu.tiled");
        assert_eq!(
            d.decisions()[0].reason,
            SelectionReason::HighestPriority { candidates: 2 }
        );
    }

    #[test]
    fn policy_pin_overrides_priority() {
        let policy = KernelPolicy::new().pin(
            OpKind::MatMul,
            KernelId::new(OpKind::MatMul, BackendKind::Cpu, "naive"),
        );
        let mut d = Dispatcher::new(registry(), policy);
        let k = d.select(&req()).unwrap();
        assert_eq!(k.spec().id.as_str(), "matmul.cpu.naive");
        assert_eq!(d.decisions()[0].reason, SelectionReason::PinnedByPolicy);
    }

    #[test]
    fn missing_pinned_kernel_is_an_error() {
        let policy = KernelPolicy::new().pin(OpKind::MatMul, KernelId("matmul.cpu.nope".into()));
        let mut d = Dispatcher::new(registry(), policy);
        assert!(matches!(
            d.select(&req()),
            Err(Error::PolicyKernelNotFound { .. })
        ));
    }

    #[test]
    fn strict_policy_refuses_auto_selection() {
        let mut d = Dispatcher::new(registry(), KernelPolicy::new().strict(true));
        assert!(matches!(d.select(&req()), Err(Error::InvalidArgument(_))));
    }

    #[test]
    fn no_kernel_for_other_backend() {
        let mut d = Dispatcher::new(registry(), KernelPolicy::new());
        let mut r = req();
        r.backend = BackendKind::Cuda;
        assert!(matches!(d.select(&r), Err(Error::NoKernel { .. })));
    }

    #[test]
    fn backend_names_round_trip() {
        for k in BackendKind::ALL {
            assert_eq!(BackendKind::from_name(k.name()), Some(k));
        }
    }
}
