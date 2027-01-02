//! Hears the audit events of Python that somebody asked for, and no others.
//!
//! Python calls a hook of `sys.addaudithook` for each event, and it tells of `builtins.id` too: a host that looks at 400
//! stages asks for 700,000 of these numbers, and each took three times as long with such a hook. A hook in C sees the name
//! of the event first, and only for one that was asked for does it call into Python.

use pyo3::ffi;
use pyo3::prelude::*;
use std::collections::HashSet;
use std::ffi::{CStr, c_char, c_int, c_void};

/// Whom to call, for which events. Python takes no hook away, so none of these is ever dropped.
struct Hook {
    events: HashSet<Vec<u8>>,
    hears: Py<PyAny>,
    /// Python calls a hook in C for each interpreter of the process, and what one of them has is not for another one.
    of: *mut ffi::PyInterpreterState,
}

// Neither is among those of `pyo3`, as neither belongs to the functions that stay the same in each version of Python. They are
// there since 3.8 and 3.11, and this crate asks for 3.13.
unsafe extern "C" {
    fn PySys_AddAuditHook(
        hook: unsafe extern "C" fn(*const c_char, *mut ffi::PyObject, *mut c_void) -> c_int,
        of: *mut c_void,
    ) -> c_int;
    fn PyThreadState_EnterTracing(thread: *mut ffi::PyThreadState);
    fn PyThreadState_LeaveTracing(thread: *mut ffi::PyThreadState);
}

/// Calls `hears` with the name and the arguments of each audit event that `events` names, from now on and for good, as
/// `sys.addaudithook` does for all events: what it raises, the call raises that the event is of, and a trace function hears
/// nothing of it. Other than there, an attribute `__cantrace__` says nothing.
#[pyfunction]
pub fn hear_events(py: Python, hears: Py<PyAny>, events: HashSet<String>) -> PyResult<()> {
    let hook = Box::new(Hook {
        events: events.into_iter().map(String::into_bytes).collect(),
        hears,
        // SAFETY: this thread is attached to its interpreter, as `py` shows.
        of: unsafe { ffi::PyInterpreterState_Get() },
    });
    // SAFETY: `called` has the type that Python asks for, and what it gets lives as long as the process.
    if unsafe { PySys_AddAuditHook(called, Box::into_raw(hook).cast()) } == 0 {
        Ok(())
    } else {
        Err(PyErr::fetch(py))
    }
}

/// # Safety
///
/// Python calls it, with the name of the event, a tuple, and the [`Hook`] that it was given.
unsafe extern "C" fn called(
    event: *const c_char,
    given: *mut ffi::PyObject,
    hook: *mut c_void,
) -> c_int {
    // SAFETY: the name is a text of C, and `hear_events` gave the hook, which nobody drops or changes.
    let (name, hook) = unsafe { (CStr::from_ptr(event), &*hook.cast::<Hook>()) };
    if !hook.events.contains(name.to_bytes()) {
        return 0;
    }
    // SAFETY: Python tells of an event in a thread that is attached, and `given` lives until this returns.
    unsafe {
        if ffi::PyInterpreterState_Get() != hook.of {
            return 0;
        }
        let py = Python::assume_attached();
        let thread = ffi::PyThreadState_Get();
        PyThreadState_EnterTracing(thread);
        let heard = hook
            .hears
            .bind(py)
            .call1((name.to_string_lossy(), Borrowed::from_ptr(py, given)));
        PyThreadState_LeaveTracing(thread);
        match heard {
            Ok(_) => 0,
            Err(error) => {
                error.restore(py);
                -1
            }
        }
    }
}
