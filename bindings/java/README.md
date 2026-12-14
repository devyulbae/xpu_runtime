# Java 바인딩 (뼈대)

- 방식: JDK 22+ FFM API (`java.lang.foreign`), C ABI `crates/xpu-ffi/include/xpu.h`를 호출.
- 지금: `XpuRuntime.java`에 손으로 쓴 최소 호출(`xpu_version`, `xpu_device_count`)만 있음.
- 다음(마일스톤 2): jextract로 `xpu.h`에서 저수준 클래스를 생성하고, Gradle 빌드와 Maven 배포를 붙임.
- 확인 상태: 이 뼈대를 만든 환경의 JDK가 21이라 로컬 컴파일은 못 했고, CI의 JDK 25 잡에서 컴파일·실행을 검사합니다.

```bash
cargo build -p xpu-ffi --release
javac -d out src/main/java/io/github/devyulbae/xpuruntime/XpuRuntime.java
# 라이브러리는 OS 로더가 찾는다: Linux LD_LIBRARY_PATH, macOS DYLD_LIBRARY_PATH, Windows PATH
LD_LIBRARY_PATH=../../target/release java --enable-native-access=ALL-UNNAMED \
  -cp out io.github.devyulbae.xpuruntime.XpuRuntime
```
