//! Compiles `watch/watch.c` to a shared object for `watch_library()`. Where the target is not Linux with glibc on x86-64,
//! or the C compiler fails, the module is built without it.
//!
//! Takes the revision of the package `incremental_watch` that lies beside this crate, so that the module can refuse a
//! package of another build ([`watch_revision`], `incremental_watch/_revision.py`).

use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

use sha2::{Digest, Sha256};

fn main() {
    println!("cargo::rustc-check-cfg=cfg(watch_library)");
    println!("cargo::rerun-if-changed=incremental_watch");
    println!("cargo::rerun-if-env-changed=INCREMENTAL_COMMIT");
    println!(
        "cargo::rustc-env=INCREMENTAL_WATCH_REVISION={}",
        watch_revision(Path::new("incremental_watch"))
    );
    println!(
        "cargo::rustc-env=INCREMENTAL_COMMIT={}",
        env::var("INCREMENTAL_COMMIT").unwrap_or_default()
    );
    println!("cargo::rerun-if-changed=watch/watch.c");
    println!("cargo::rerun-if-changed=watch/cflags");
    println!("cargo::rerun-if-changed=watch/versions");
    println!("cargo::rerun-if-env-changed=CC");
    let target = |key: &str| env::var(format!("CARGO_CFG_TARGET_{key}")).unwrap_or_default();
    if target("OS") != "linux" || target("ARCH") != "x86_64" || target("ENV") != "gnu" {
        return;
    }
    let out = PathBuf::from(env::var_os("OUT_DIR").expect("cargo sets OUT_DIR")).join("watch.so");
    let flags = std::fs::read_to_string("watch/cflags").expect("watch/cflags is beside build.rs");
    let compiler = env::var("CC").unwrap_or_else(|_| "cc".to_owned());
    let built = Command::new(&compiler)
        .args(flags.split_whitespace())
        .arg("-o")
        .arg(&out)
        .arg("watch/watch.c")
        // `dlsym` and `dlvsym` lie in libdl before glibc 2.34, and the library does not load where nothing gives them.
        // After its source, as `--as-needed` keeps a library only for what comes before it; a newer glibc has them in
        // libc and an empty libdl, so there it changes nothing.
        .arg("-ldl")
        .status();
    match built {
        Ok(status) if status.success() => println!("cargo::rustc-cfg=watch_library"),
        Ok(status) => println!(
            "cargo::warning=watch/watch.c was not compiled ({compiler}: {status}): started programs are not watched"
        ),
        Err(error) => println!(
            "cargo::warning=watch/watch.c was not compiled ({compiler}: {error}): started programs are not watched"
        ),
    }
}

/// The revision of the package of Python beside this crate: the digest of its source files, which is what the package
/// gives of itself (`incremental_watch/_revision.py`, whose text says the rule). A file under a directory `__pycache__`,
/// and a file whose name ends in `.pyc`, counts for nothing: a run of the tests writes those beside the sources.
fn watch_revision(package: &Path) -> String {
    let mut files = Vec::new();
    collect(package, &mut String::new(), &mut files);
    files.sort();
    let mut whole = Sha256::new();
    for (name, path) in files {
        let content =
            std::fs::read(&path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
        whole.update((name.len() as u64).to_le_bytes());
        whole.update(name.as_bytes());
        whole.update((content.len() as u64).to_le_bytes());
        whole.update(&content);
    }
    format!("{:x}", whole.finalize())
}

/// Every file below `at`, as its name under the package and its path, with the directory `below` already walked.
fn collect(at: &Path, below: &mut String, files: &mut Vec<(String, PathBuf)>) {
    let mut entries: Vec<_> = std::fs::read_dir(at)
        .unwrap_or_else(|error| panic!("{}: {error}", at.display()))
        .map(|entry| entry.expect("the directory is read").path())
        .collect();
    entries.sort();
    for path in entries {
        let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
            panic!("{}: a name that is no UTF-8", path.display());
        };
        let kind = path.symlink_metadata().expect("the entry is there");
        let whole = if below.is_empty() {
            name.to_owned()
        } else {
            format!("{below}/{name}")
        };
        if kind.is_dir() {
            if name != "__pycache__" {
                let was = std::mem::replace(below, whole);
                collect(&path, below, files);
                *below = was;
            }
        } else if kind.is_file() && !name.ends_with(".pyc") {
            files.push((whole, path));
        }
    }
}
