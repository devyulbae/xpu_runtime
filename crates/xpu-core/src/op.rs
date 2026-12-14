/// 커널 매핑 대상 연산. 커널 ID와 정책 파일에서 [`OpKind::name`]을 쓴다.
/// 연산을 추가할 때는 이름을 바꾸지 않고 끝에 붙인다.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum OpKind {
    MatMul,
    Softmax,
    LayerNorm,
    Attention,
}

impl OpKind {
    pub fn name(self) -> &'static str {
        match self {
            OpKind::MatMul => "matmul",
            OpKind::Softmax => "softmax",
            OpKind::LayerNorm => "layernorm",
            OpKind::Attention => "attention",
        }
    }
}
