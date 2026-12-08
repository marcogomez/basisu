//! Compiles the vendored Basis Universal transcoder + the oracle wrapper into a
//! static lib. `oracle.cpp` `#include`s `basisu_transcoder.cpp` into its own
//! translation unit (to reach the transcoder's file-static tables), so that
//! .cpp must not be compiled separately.
//!
//! `-ffp-contract=off` is mandatory: it disables FMA contraction so the C++
//! float math (e.g. the BC7 pbit / EAC error searches `a - b*c`) matches
//! portable non-contracted IEEE f32, exactly what the Rust port computes. The
//! Rust transcoder is the deterministic source of truth; the oracle is built to
//! match it.

/// The vcpkg triplet whose zstd the oracle links on Windows/MSVC: a static
/// library built against the dynamic CRT (`/MD`), which is what Rust and the
/// `cc` crate use by default. A static lib also means no `zstd.dll` has to be
/// on `PATH` when the tests run. `None` for non-MSVC targets.
fn vcpkg_triplet() -> Option<String> {
    if std::env::var("CARGO_CFG_TARGET_ENV").ok()? != "msvc" {
        return None;
    }
    let arch = match std::env::var("CARGO_CFG_TARGET_ARCH").ok()?.as_str() {
        "x86_64" => "x64",
        "aarch64" => "arm64",
        "x86" => "x86",
        _ => return None,
    };
    Some(format!("{arch}-windows-static-md"))
}

/// Locate a system zstd (header dir + lib dir) so the oracle can be built with
/// `BASISD_SUPPORT_KTX2_ZSTD=1` and produce ground truth for zstd-supercompressed
/// levels. Honors `ZSTD_INCLUDE_DIR` / `ZSTD_LIB_DIR`; on Windows/MSVC then
/// looks for a vcpkg install (this crate's `vcpkg.json` manifest, installed
/// into `conformance/vcpkg_installed/`, or a classic-mode `$VCPKG_ROOT`); else
/// asks `pkg-config` (which knows distro-specific layouts such as Debian/Ubuntu
/// multiarch `lib/x86_64-linux-gnu`), else probes Homebrew and common system
/// prefixes, including their `lib64` and multiarch subdirectories. Returns
/// `None` if not found (the oracle then keeps zstd off and the harness counts
/// zstd files as `zstd-no-oracle` skips; they stay gated by the committed
/// goldens).
fn find_zstd() -> Option<(std::path::PathBuf, std::path::PathBuf)> {
    use std::path::PathBuf;
    let has_header = |dir: &PathBuf| dir.join("zstd.h").exists();
    let has_lib = |dir: &PathBuf| {
        // `zstd.lib` is the MSVC name (vcpkg); the rest are Unix names.
        ["libzstd.a", "libzstd.dylib", "libzstd.so", "zstd.lib"]
            .iter()
            .any(|name| dir.join(name).exists())
    };

    if let (Ok(inc), Ok(lib)) = (
        std::env::var("ZSTD_INCLUDE_DIR"),
        std::env::var("ZSTD_LIB_DIR"),
    ) {
        return Some((PathBuf::from(inc), PathBuf::from(lib)));
    }

    // Windows/MSVC: vcpkg, manifest mode first (`vcpkg install` run in this
    // crate's directory), then a classic-mode install under `$VCPKG_ROOT`.
    if let Some(triplet) = vcpkg_triplet() {
        let mut roots = Vec::new();
        if let Ok(dir) = std::env::var("CARGO_MANIFEST_DIR") {
            roots.push(PathBuf::from(dir).join("vcpkg_installed"));
        }
        if let Ok(dir) = std::env::var("VCPKG_ROOT") {
            roots.push(PathBuf::from(dir).join("installed"));
        }
        for root in roots {
            let prefix = root.join(&triplet);
            let (inc, lib) = (prefix.join("include"), prefix.join("lib"));
            if has_header(&inc) && has_lib(&lib) {
                return Some((inc, lib));
            }
        }
    }

    // pkg-config reports the actual install layout, so try it first.
    let pkg_config_var = |var: &str| -> Option<PathBuf> {
        let out = std::process::Command::new("pkg-config")
            .args(["--variable", var, "libzstd"])
            .output()
            .ok()?;
        if !out.status.success() {
            return None;
        }
        let dir = String::from_utf8_lossy(&out.stdout).trim().to_string();
        (!dir.is_empty()).then(|| PathBuf::from(dir))
    };
    if let (Some(inc), Some(lib)) = (pkg_config_var("includedir"), pkg_config_var("libdir")) {
        if has_header(&inc) && has_lib(&lib) {
            return Some((inc, lib));
        }
    }

    // Homebrew (Apple Silicon + Intel) and common system prefixes. For each,
    // consider `lib`, `lib64` (Fedora/RHEL), and every immediate subdirectory
    // of `lib` (Debian/Ubuntu multiarch, e.g. `lib/x86_64-linux-gnu`).
    for prefix in [
        "/opt/homebrew/opt/zstd",
        "/usr/local/opt/zstd",
        "/opt/homebrew",
        "/usr/local",
        "/usr",
    ] {
        let prefix = PathBuf::from(prefix);
        let inc = prefix.join("include");
        if !has_header(&inc) {
            continue;
        }
        let mut lib_dirs = vec![prefix.join("lib"), prefix.join("lib64")];
        if let Ok(entries) = std::fs::read_dir(prefix.join("lib")) {
            lib_dirs.extend(entries.flatten().map(|e| e.path()).filter(|p| p.is_dir()));
        }
        if let Some(lib) = lib_dirs.into_iter().find(|dir| has_lib(dir)) {
            return Some((inc, lib));
        }
    }
    None
}

/// Compile the oracle static library, probing for a system zstd first and
/// emitting the cargo link/cfg directives that go with it.
fn main() {
    let zstd = find_zstd();
    if zstd.is_none() {
        // Not fatal (zstd corpus files then stay gated by the committed
        // goldens), but say so loudly: a silently zstd-less oracle hides a
        // coverage gap. Install the zstd dev package (Debian/Ubuntu:
        // libzstd-dev, Fedora: libzstd-devel, macOS: brew install zstd,
        // Windows: `vcpkg install --triplet x64-windows-static-md` in
        // conformance/) or set ZSTD_INCLUDE_DIR / ZSTD_LIB_DIR.
        println!(
            "cargo:warning=conformance oracle built WITHOUT zstd \
             (no system libzstd found): zstd-supercompressed corpus files will \
             be skipped as `zstd-no-oracle` instead of oracle-gated \
             (run `cargo xtask doctor` for the install command)"
        );
    }

    let mut build = cc::Build::new();
    build
        .cpp(true)
        .std("c++17")
        // Release-semantics oracle: C asserts abort the whole test process
        // (uncatchable), and the reference's shipped behavior on malformed
        // streams is the error return after the assert (e.g. arith
        // decode_gamma's runaway-prefix guard). Parity targets the release
        // behavior.
        .define("NDEBUG", None)
        .define("BASISD_SUPPORT_KTX2", "1")
        .define(
            "BASISD_SUPPORT_KTX2_ZSTD",
            if zstd.is_some() { "1" } else { "0" },
        )
        .flag_if_supported("-fno-strict-aliasing")
        .flag_if_supported("-fvisibility=hidden")
        .flag_if_supported("-ffp-contract=off")
        .flag_if_supported("-Wno-unused-parameter")
        .flag_if_supported("-Wno-unused-variable")
        .flag_if_supported("-Wno-unused-function")
        .flag_if_supported("-Wno-unused-but-set-variable")
        .flag_if_supported("-Wno-sign-compare")
        .flag_if_supported("-Wno-deprecated-copy")
        .flag_if_supported("-Wno-deprecated-builtins")
        .flag_if_supported("-Wno-deprecated-declarations")
        .flag_if_supported("-Wno-class-memaccess")
        .include("csrc")
        .include("csrc/basisu_transcoder")
        .file("csrc/oracle.cpp");

    // When a system zstd is available, add its include dir (so our shim's
    // `#include <zstd.h>` resolves) and link the library. This lets the oracle
    // decompress KTX2 zstd-supercompressed levels as ground truth. `csrc/zstd`
    // is deliberately kept off the include path: the vendored transcoder finds
    // our shim via the relative `"../zstd/zstd.h"` include, and the shim's
    // angle-bracket include must resolve to the system header, not itself.
    if let Some((inc, _lib)) = &zstd {
        build.include(inc);
    }

    build.compile("basisu_oracle");

    if let Some((_inc, lib)) = &zstd {
        println!("cargo:rustc-link-search=native={}", lib.display());
        println!("cargo:rustc-link-lib=zstd");
        println!("cargo:rustc-cfg=oracle_zstd");
    }

    println!("cargo:rustc-check-cfg=cfg(oracle_zstd)");
    println!("cargo:rerun-if-changed=csrc/oracle.cpp");
    println!("cargo:rerun-if-changed=csrc/zstd/zstd.h");
    println!("cargo:rerun-if-env-changed=ZSTD_INCLUDE_DIR");
    println!("cargo:rerun-if-env-changed=ZSTD_LIB_DIR");
    println!("cargo:rerun-if-env-changed=VCPKG_ROOT");
    // Re-probe when the vcpkg manifest install changes. Watched only when it
    // exists: Cargo treats a missing watched path as always stale and would
    // rebuild the oracle on every build. (After a first `vcpkg install`, run
    // `cargo clean -p conformance` once so the probe runs again.)
    if vcpkg_triplet().is_some() {
        let dir = std::path::Path::new(&std::env::var("CARGO_MANIFEST_DIR").unwrap_or_default())
            .join("vcpkg_installed");
        if dir.is_dir() {
            println!("cargo:rerun-if-changed=vcpkg_installed");
        }
    }
    println!("cargo:rerun-if-changed=csrc/basisu_transcoder/basisu_transcoder.cpp");
    println!("cargo:rerun-if-changed=csrc/basisu_transcoder/basisu_transcoder.h");
}
