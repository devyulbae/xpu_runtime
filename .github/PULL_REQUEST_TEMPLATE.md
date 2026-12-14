## Before / After

Before:

After:

## 무엇을 바꿨나요

## 확인한 방법

- [ ] `cargo test --workspace --exclude xpuruntime-python`
- [ ] C ABI를 바꿨다면 `include/xpu.h`를 다시 생성해 커밋했습니다
- [ ] 새 커널이라면 CPU 기준 구현과의 수치 비교 테스트를 넣었습니다
- [ ] 실제 하드웨어에서 돌렸다면 장치와 드라이버 버전을 적었습니다

관련 이슈: #
