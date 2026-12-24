use std::sync::OnceLock;

static VERSION: OnceLock<&'static str> = OnceLock::new();
static TRIPLE: OnceLock<&'static str> = OnceLock::new();

pub fn assign_version_info(version: &'static str, triple: &'static str) {
    if VERSION.set(version).is_err() {
        log::debug!("VERSION already initialized");
    }
    if TRIPLE.set(triple).is_err() {
        log::debug!("TRIPLE already initialized");
    }
}

/// Whether this build may replace itself with the official Kaku release. Off
/// here: this is a modified Kaku, and an update would silently drop its
/// changes. `KAKU_UPDATE_PROVIDER=direct kaku update` still does it on purpose.
pub const FOLLOWS_OFFICIAL_RELEASES: bool = false;

pub fn wezterm_version() -> &'static str {
    VERSION
        .get()
        .unwrap_or(&"someone forgot to call assign_version_info")
}

pub fn wezterm_target_triple() -> &'static str {
    TRIPLE
        .get()
        .unwrap_or(&"someone forgot to call assign_version_info")
}

pub fn running_under_wsl() -> bool {
    #[cfg(unix)]
    unsafe {
        let mut name: libc::utsname = std::mem::zeroed();
        if libc::uname(&mut name) == 0 {
            let version = std::ffi::CStr::from_ptr(name.version.as_ptr())
                .to_string_lossy()
                .into_owned();
            return version.contains("Microsoft");
        }
    };

    false
}
