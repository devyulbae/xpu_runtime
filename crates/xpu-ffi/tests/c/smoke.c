/* C ABI smoke test: CI builds this against libxpuruntime and runs it. */
#include "xpu.h"
#include <stdio.h>
int main(void){ uint32_t n=0; XpuStatus s=xpu_device_count(0,&n); printf("%s abi=%u cpu=%u status=%d cuda_avail=%d\n", xpu_version(), xpu_abi_version(), n, (int)s, xpu_backend_is_available(1)); return s; }
