// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.

use super::{capture_solver_warnings, set_solve_report, to_py_err};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

pub(super) fn response_diagnostic(py: Python<'_>, request: &str) -> PyResult<Py<PyAny>> {
    finish_diagnostic(py, || {
        crate::response::diagnostic::response_diagnostic_toml(request)
    })
}

pub(super) fn finish_diagnostic(
    py: Python<'_>,
    compute: impl FnOnce() -> crate::Result<crate::response::diagnostic::DiagnosticResult> + Send,
) -> PyResult<Py<PyAny>> {
    let (value, warnings) = py.allow_threads(|| capture_solver_warnings(compute));
    set_solve_report(py, None, None, None, &warnings)?;
    let value = value.map_err(to_py_err)?;
    let value = toml::Value::try_from(value).map_err(|e| PyValueError::new_err(e.to_string()))?;
    to_python(py, value)
}

fn to_python(py: Python<'_>, value: toml::Value) -> PyResult<Py<PyAny>> {
    use toml::Value;
    match value {
        Value::Array(values) => {
            let result = PyList::empty(py);
            for value in values {
                result.append(to_python(py, value)?)?;
            }
            Ok(result.unbind().into_any())
        }
        Value::Table(values) => {
            let result = PyDict::new(py);
            for (key, value) in values {
                result.set_item(key, to_python(py, value)?)?;
            }
            Ok(result.unbind().into_any())
        }
        Value::String(value) => Ok(value.into_pyobject(py)?.unbind().into_any()),
        Value::Integer(value) => Ok(value.into_pyobject(py)?.unbind().into_any()),
        Value::Float(value) => Ok(value.into_pyobject(py)?.unbind().into_any()),
        Value::Boolean(value) => Ok(value.into_pyobject(py)?.to_owned().unbind().into_any()),
        Value::Datetime(value) => Ok(value.to_string().into_pyobject(py)?.unbind().into_any()),
    }
}
