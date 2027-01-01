//! Cross-platform private paths, component/install directories, and advisory file locks.

use std::env;
use std::fs::{self, File, OpenOptions};
use std::io;
use std::path::{Path, PathBuf};

pub fn strip_verbatim_path(p: PathBuf) -> PathBuf {
    let s = p.to_string_lossy();
    if let Some(rest) = s.strip_prefix(r"\\?\UNC\") {
        return PathBuf::from(format!(r"\\{rest}"));
    }
    if let Some(rest) = s.strip_prefix(r"\\?\") {
        return PathBuf::from(rest);
    }
    p
}

pub fn canonicalize_plain<P: AsRef<Path>>(p: P) -> io::Result<PathBuf> {
    fs::canonicalize(p.as_ref()).map(strip_verbatim_path)
}

pub fn home_dir() -> PathBuf {
    if let Some(h) = env::var_os("HOME") {
        return PathBuf::from(h);
    }
    if let Some(up) = env::var_os("USERPROFILE") {
        return PathBuf::from(up);
    }
    env::temp_dir()
}

pub fn xdg_data_home() -> PathBuf {
    if let Some(x) = env::var_os("XDG_DATA_HOME") {
        let p = PathBuf::from(x);
        if !p.as_os_str().is_empty() {
            return p;
        }
    }
    if cfg!(windows) {
        if let Some(la) = env::var_os("LOCALAPPDATA") {
            return PathBuf::from(la);
        }
        return home_dir().join("AppData").join("Local");
    }
    home_dir().join(".local").join("share")
}

pub fn xdg_config_home() -> PathBuf {
    if let Some(x) = env::var_os("XDG_CONFIG_HOME") {
        let p = PathBuf::from(x);
        if !p.as_os_str().is_empty() {
            return p;
        }
    }
    if cfg!(windows) {
        if let Some(ad) = env::var_os("APPDATA") {
            return PathBuf::from(ad);
        }
        return home_dir().join("AppData").join("Roaming");
    }
    home_dir().join(".config")
}

pub fn components_dir() -> PathBuf {
    if let Some(c) = env::var_os("STRATA_COMPONENTS_DIR") {
        return PathBuf::from(c);
    }
    if cfg!(windows) {
        return xdg_data_home().join("PolyStrata").join("components");
    }
    xdg_data_home().join("strata").join("components")
}

pub fn install_dir() -> PathBuf {
    if let Some(d) = env::var_os("STRATA_INSTALL_DIR") {
        return PathBuf::from(d);
    }
    if cfg!(windows) {
        return xdg_data_home().join("PolyStrata").join("install");
    }
    xdg_data_home().join("strata").join("install")
}

pub fn state_base() -> PathBuf {
    if let Some(s) = env::var_os("STRATA_STATE_DIR") {
        return PathBuf::from(s);
    }
    if cfg!(windows) {
        return xdg_data_home().join("PolyStrata");
    }
    xdg_data_home().join("polystrata")
}

pub fn runtime_dir() -> io::Result<PathBuf> {
    let dir = if let Some(r) = env::var_os("STRATA_RUNTIME_DIR") {
        PathBuf::from(r)
    } else {
        state_base().join("runtime")
    };
    private_mkdir(&dir)?;
    Ok(dir)
}

pub fn profiles_dir() -> io::Result<PathBuf> {
    let dir = if let Some(p) = env::var_os("STRATA_PROFILE_DIR") {
        PathBuf::from(p)
    } else {
        state_base().join("profiles")
    };
    private_mkdir(&dir)?;
    Ok(dir)
}

pub fn package_root() -> PathBuf {
    if let Some(p) = env::var_os("POLYSTRATA_PACKAGE_ROOT") {
        let pb = strip_verbatim_path(PathBuf::from(p));
        if !pb.as_os_str().is_empty() {
            return pb;
        }
    }
    if let Ok(exe) = env::current_exe() {
        let exe = strip_verbatim_path(exe);
        if let Some(dir) = exe.parent() {
            if dir.join("engines").is_dir() || dir.join("app").join("host").is_dir() {
                return dir.to_path_buf();
            }
            if let Some(up) = dir.parent() {
                if up.join("engines").is_dir() || up.join("app").join("host").is_dir() {
                    return up.to_path_buf();
                }
            }
            if cfg!(windows) {
                return dir.to_path_buf();
            }
        }
    }
    if cfg!(windows) {
        return state_base();
    }
    PathBuf::from("/usr/lib/polystrata")
}

pub fn resource_home(package: &Path) -> io::Result<PathBuf> {
    if let Some(d) = env::var_os("POLYSTRATA_QWEN4_DFLASH2_DIR") {
        let p = PathBuf::from(d);
        fs::create_dir_all(&p)?;
        link_bundled_engines(package, &p);
        return Ok(p);
    }
    let data = xdg_data_home();
    let root = data.join("polystrata").join("model-resources");
    fs::create_dir_all(&root)?;
    let legacy = data.join("polystrata/app/terminal/engine-poly/rocm");
    if legacy.is_dir() && !legacy.is_symlink() && !root.join("rocm").exists() {
        let _ = fs::rename(&legacy, root.join("rocm"));
    }
    link_bundled_engines(package, &root);
    Ok(root)
}

fn link_bundled_engines(package: &Path, root: &Path) {
    let engines = package.join("engines/qwen4-dflash2");
    let Ok(entries) = fs::read_dir(&engines) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let s = name.to_string_lossy();
        if s.starts_with("strata") || s.ends_with(".json") {
            let src = entry.path();
            let dest = root.join(&name);
            if dest.is_symlink() {
                if let (Ok(a), Ok(b)) = (canonicalize_plain(&dest), canonicalize_plain(&src)) {
                    if a == b {
                        continue;
                    }
                }
                let _ = fs::remove_file(&dest);
            }
            if !dest.exists() {
                #[cfg(unix)]
                {
                    let _ = std::os::unix::fs::symlink(&src, &dest);
                }
                #[cfg(not(unix))]
                {
                    let _ = fs::copy(&src, &dest);
                }
            }
        }
    }
}

pub fn private_mkdir(dir: &Path) -> io::Result<()> {
    fs::create_dir_all(dir)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(dir, fs::Permissions::from_mode(0o700));
    }
    Ok(())
}

pub fn atomic_write_private(path: &Path, bytes: &[u8]) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension(format!("tmp.{}", std::process::id()));
    {
        let mut opts = OpenOptions::new();
        opts.write(true).create(true).truncate(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut f = opts.open(&tmp)?;
        use io::Write;
        f.write_all(bytes)?;
        f.sync_all()?;
    }
    fs::rename(&tmp, path)
}

pub struct FileLock {
    _file: File,
}

impl FileLock {
    pub fn acquire_exclusive(lock_path: &Path) -> io::Result<Self> {
        if let Some(parent) = lock_path.parent() {
            fs::create_dir_all(parent)?;
        }
        let file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .open(lock_path)?;
        #[cfg(unix)]
        {
            use std::os::unix::io::AsRawFd;
            let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX) };
            if rc != 0 {
                return Err(io::Error::last_os_error());
            }
        }
        Ok(Self { _file: file })
    }

    pub fn try_exclusive(lock_path: &Path) -> io::Result<Option<Self>> {
        if let Some(parent) = lock_path.parent() {
            fs::create_dir_all(parent)?;
        }
        let file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .open(lock_path)?;
        #[cfg(unix)]
        {
            use std::os::unix::io::AsRawFd;
            let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
            if rc != 0 {
                let err = io::Error::last_os_error();
                if err.kind() == io::ErrorKind::WouldBlock {
                    return Ok(None);
                }
                return Err(err);
            }
        }
        Ok(Some(Self { _file: file }))
    }
}
