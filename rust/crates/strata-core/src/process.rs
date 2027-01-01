//! Cross-platform process identity, liveness, parent-PID, and termination helpers.
//!
//! Provides native Win32 (`kernel32`) implementations on Windows so `--die-with-pid`,
//! `STRATA_EXIT_WITH_PARENT=1`, and `runtime stop`/`cleanup` work without external crates
//! or Unix-only assumptions.

#[cfg(windows)]
pub mod win {
    use std::ffi::c_void;
    use std::os::windows::process::CommandExt;
    use std::process::{Command, Stdio};

    /// Win32 creation flag to spawn console helpers (`taskkill`, engine subprocesses)
    /// without flashing a console window.
    pub const CREATE_NO_WINDOW: u32 = 0x0800_0000;

    const PROCESS_TERMINATE: u32 = 0x0001;
    const PROCESS_QUERY_LIMITED_INFORMATION: u32 = 0x1000;
    const STILL_ACTIVE: u32 = 259;
    const ERROR_ACCESS_DENIED: u32 = 5;
    const TH32CS_SNAPPROCESS: u32 = 0x0000_0002;
    const INVALID_HANDLE_VALUE: *mut c_void = (-1isize) as *mut c_void;

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct FileTime {
        dw_low_date_time: u32,
        dw_high_date_time: u32,
    }

    #[repr(C)]
    struct ProcessEntry32W {
        dw_size: u32,
        cnt_usage: u32,
        th32_process_id: u32,
        th32_default_heap_id: usize,
        th32_module_id: u32,
        cnt_threads: u32,
        th32_parent_process_id: u32,
        pc_pri_class_base: i32,
        dw_flags: u32,
        sz_exe_file: [u16; 260],
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn OpenProcess(
            dw_desired_access: u32,
            b_inherit_handle: i32,
            dw_process_id: u32,
        ) -> *mut c_void;
        fn GetExitCodeProcess(h_process: *mut c_void, lp_exit_code: *mut u32) -> i32;
        fn GetProcessTimes(
            h_process: *mut c_void,
            lp_creation_time: *mut FileTime,
            lp_exit_time: *mut FileTime,
            lp_kernel_time: *mut FileTime,
            lp_user_time: *mut FileTime,
        ) -> i32;
        fn TerminateProcess(h_process: *mut c_void, u_exit_code: u32) -> i32;
        fn CloseHandle(h_object: *mut c_void) -> i32;
        fn GetLastError() -> u32;
        fn GetCurrentProcessId() -> u32;
        fn CreateToolhelp32Snapshot(dw_flags: u32, th32_process_id: u32) -> *mut c_void;
        fn Process32FirstW(h_snapshot: *mut c_void, lppe: *mut ProcessEntry32W) -> i32;
        fn Process32NextW(h_snapshot: *mut c_void, lppe: *mut ProcessEntry32W) -> i32;
    }

    /// Return a creation-time identity token (`win:<hi>:<lo>`) if `pid` is currently running,
    /// or `None` if it does not exist or has already exited.
    pub fn proc_start_token(pid: u32) -> Option<String> {
        if pid == 0 {
            return None;
        }
        unsafe {
            let handle = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
            if handle.is_null() {
                if GetLastError() == ERROR_ACCESS_DENIED {
                    return Some(format!("win-pid:{pid}"));
                }
                return None;
            }
            let mut exit_code: u32 = 0;
            let got_code = GetExitCodeProcess(handle, &mut exit_code) != 0;
            if got_code && exit_code != STILL_ACTIVE {
                CloseHandle(handle);
                return None;
            }
            let mut creation = FileTime::default();
            let mut exit = FileTime::default();
            let mut kernel = FileTime::default();
            let mut user = FileTime::default();
            let tok = if GetProcessTimes(
                handle,
                &mut creation,
                &mut exit,
                &mut kernel,
                &mut user,
            ) != 0
            {
                format!("win:{}:{}", creation.dw_high_date_time, creation.dw_low_date_time)
            } else {
                format!("win-pid:{pid}")
            };
            CloseHandle(handle);
            Some(tok)
        }
    }

    /// Return `true` iff `pid` is currently alive on Windows.
    pub fn pid_is_alive(pid: u32) -> bool {
        proc_start_token(pid).is_some()
    }

    /// Look up the current process's parent PID via Toolhelp32 snapshot.
    pub fn parent_pid() -> Option<u32> {
        unsafe {
            let me = GetCurrentProcessId();
            let snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
            if snap.is_null() || snap == INVALID_HANDLE_VALUE {
                return None;
            }
            let mut entry = ProcessEntry32W {
                dw_size: std::mem::size_of::<ProcessEntry32W>() as u32,
                cnt_usage: 0,
                th32_process_id: 0,
                th32_default_heap_id: 0,
                th32_module_id: 0,
                cnt_threads: 0,
                th32_parent_process_id: 0,
                pc_pri_class_base: 0,
                dw_flags: 0,
                sz_exe_file: [0u16; 260],
            };
            let mut found = None;
            if Process32FirstW(snap, &mut entry) != 0 {
                loop {
                    if entry.th32_process_id == me {
                        if entry.th32_parent_process_id != 0 && entry.th32_parent_process_id != me {
                            found = Some(entry.th32_parent_process_id);
                        }
                        break;
                    }
                    if Process32NextW(snap, &mut entry) == 0 {
                        break;
                    }
                }
            }
            CloseHandle(snap);
            found
        }
    }

    /// Terminate `pid` and all of its child processes on Windows (e.g., `polystrata.exe serve`
    /// together with its `strata-poly.exe` engine child), with direct `TerminateProcess` fallback.
    pub fn terminate_pid_tree(pid: u32) {
        if pid == 0 {
            return;
        }
        let _ = Command::new("taskkill")
            .args(["/F", "/T", "/PID", &pid.to_string()])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .creation_flags(CREATE_NO_WINDOW)
            .status();

        if pid_is_alive(pid) {
            unsafe {
                let handle = OpenProcess(PROCESS_TERMINATE, 0, pid);
                if !handle.is_null() {
                    let _ = TerminateProcess(handle, 1);
                    CloseHandle(handle);
                }
            }
        }
    }
}
