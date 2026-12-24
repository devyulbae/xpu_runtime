package io.github.devyulbae.xpuruntime;

import java.lang.foreign.Arena;
import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.Linker;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.SymbolLookup;
import java.lang.foreign.ValueLayout;
import java.lang.invoke.MethodHandle;

/**
 * xpuruntime Java 바인딩 (뼈대). JDK 22 이상의 FFM API로 C ABI(xpu.h)를 호출한다.
 *
 * <p>지금은 손으로 쓴 최소 호출만 있다. 마일스톤 2에서 jextract로 xpu.h에서 생성한
 * 저수준 클래스로 바꾸고, 이 클래스는 그 위의 Java다운 API로 남긴다.
 *
 * <p>실행: {@code LD_LIBRARY_PATH=target/release java --enable-native-access=ALL-UNNAMED ...}
 * (라이브러리는 OS 로더가 찾으므로 java.library.path가 아니라 로더 경로를 쓴다.)
 */
public final class XpuRuntime {
    private static final Linker LINKER = Linker.nativeLinker();
    private static final SymbolLookup LIB =
            SymbolLookup.libraryLookup(System.mapLibraryName("xpuruntime"), Arena.global());

    private static final MethodHandle VERSION = LINKER.downcallHandle(
            LIB.find("xpu_version").orElseThrow(),
            FunctionDescriptor.of(ValueLayout.ADDRESS));

    private static final MethodHandle DEVICE_COUNT = LINKER.downcallHandle(
            LIB.find("xpu_device_count").orElseThrow(),
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.ADDRESS));

    private XpuRuntime() {}

    /** 라이브러리 버전 (예: "0.0.20261214"). */
    public static String version() {
        try {
            MemorySegment p = (MemorySegment) VERSION.invokeExact();
            return p.reinterpret(Long.MAX_VALUE).getString(0);
        } catch (Throwable t) {
            throw new IllegalStateException(t);
        }
    }

    /** 백엔드의 장치 수. {@code backend}는 xpu.h의 백엔드 번호 (0 = cpu). */
    public static int deviceCount(int backend) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ValueLayout.JAVA_INT);
            int status = (int) DEVICE_COUNT.invokeExact(backend, out);
            if (status != 0) {
                throw new IllegalStateException("xpu_device_count failed: status " + status);
            }
            return out.get(ValueLayout.JAVA_INT, 0);
        } catch (RuntimeException e) {
            throw e;
        } catch (Throwable t) {
            throw new IllegalStateException(t);
        }
    }

    public static void main(String[] args) {
        System.out.println("xpuruntime " + version() + ", cpu devices: " + deviceCount(0));
    }
}
