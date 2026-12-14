//! Python 바인딩. 코어를 C ABI 없이 PyO3로 직접 감싼다.
//! 기존 Python API 모양(`get_device_count`, `Device`)을 유지하는 것이 목표다.

use pyo3::exceptions::{PyNotImplementedError, PyValueError};
use pyo3::prelude::*;
use xpu_core::backend::BackendKind;

fn to_py_err(e: xpu_core::Error) -> PyErr {
    match e {
        xpu_core::Error::NotImplemented(_) | xpu_core::Error::BackendUnavailable(_) => {
            PyNotImplementedError::new_err(e.to_string())
        }
        _ => PyValueError::new_err(e.to_string()),
    }
}

fn parse_backend(name: &str) -> PyResult<BackendKind> {
    BackendKind::from_name(name)
        .ok_or_else(|| PyValueError::new_err(format!("unknown backend: {name}")))
}

#[pyfunction]
fn version() -> &'static str {
    xpu_core::VERSION
}

/// 이 빌드에 포함된 백엔드 이름 목록.
#[pyfunction]
fn registered_backends() -> Vec<&'static str> {
    xpu_backends::default_registry()
        .registered()
        .into_iter()
        .map(BackendKind::name)
        .collect()
}

/// 지금 이 머신에서 쓸 수 있는 백엔드 이름 목록.
#[pyfunction]
fn available_backends() -> Vec<&'static str> {
    xpu_backends::default_registry()
        .available()
        .into_iter()
        .map(BackendKind::name)
        .collect()
}

#[pyfunction]
#[pyo3(signature = (backend = "cpu"))]
fn get_device_count(backend: &str) -> PyResult<usize> {
    let kind = parse_backend(backend)?;
    let registry = xpu_backends::default_registry();
    let b = registry
        .get(kind)
        .ok_or_else(|| PyNotImplementedError::new_err(format!("backend not built: {backend}")))?;
    b.devices().map(|d| d.len()).map_err(to_py_err)
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(version, m)?)?;
    m.add_function(wrap_pyfunction!(registered_backends, m)?)?;
    m.add_function(wrap_pyfunction!(available_backends, m)?)?;
    m.add_function(wrap_pyfunction!(get_device_count, m)?)?;
    Ok(())
}
