"""xpuruntime Rust 코어의 Python 바인딩 (전환 기간용 패키지 이름)."""

from ._core import available_backends, get_device_count, registered_backends, version

__version__ = version()

__all__ = [
    "__version__",
    "available_backends",
    "get_device_count",
    "registered_backends",
    "version",
]
