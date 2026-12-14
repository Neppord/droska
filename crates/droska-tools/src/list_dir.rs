use std::fs;

use droska_protocol::{
    DirEntryInfo, EntryKind, ListDirArgs, ListDirOutput, ToolError, ToolErrorCode,
};

use crate::{map_io_error, resolve_non_empty_path};

pub fn list_dir(args: &ListDirArgs) -> Result<ListDirOutput, ToolError> {
    let raw_path = resolve_non_empty_path(&args.path)?;

    let meta = fs::metadata(&raw_path).map_err(|err| map_io_error(err, &raw_path))?;
    if !meta.is_dir() {
        return Err(ToolError {
            code: ToolErrorCode::NotADirectory,
            message: format!("not a directory: {}", raw_path.display()),
        });
    }

    let canonical = fs::canonicalize(&raw_path).map_err(|err| map_io_error(err, &raw_path))?;
    let parent = canonical
        .parent()
        .map(|p| p.to_string_lossy().into_owned());

    let read_dir = fs::read_dir(&canonical).map_err(|err| map_io_error(err, &canonical))?;
    let mut entries = Vec::new();

    for entry_res in read_dir {
        let entry = entry_res.map_err(|err| map_io_error(err, &canonical))?;
        let name = entry.file_name().to_string_lossy().into_owned();
        if !args.show_hidden && name.starts_with('.') {
            continue;
        }

        let entry_path = entry.path();
        let sym_meta =
            fs::symlink_metadata(&entry_path).map_err(|err| map_io_error(err, &entry_path))?;

        let (kind, is_dir, size) = if sym_meta.file_type().is_symlink() {
            let target = fs::metadata(&entry_path).ok();
            let is_dir = target.as_ref().is_some_and(|m| m.is_dir());
            let size = target.as_ref().filter(|m| m.is_file()).map(|m| m.len());
            (EntryKind::Symlink, is_dir, size)
        } else if sym_meta.is_dir() {
            (EntryKind::Directory, true, None)
        } else if sym_meta.is_file() {
            (EntryKind::File, false, Some(sym_meta.len()))
        } else {
            (EntryKind::Other, false, None)
        };

        entries.push(DirEntryInfo {
            name,
            path: entry_path.to_string_lossy().into_owned(),
            kind,
            is_dir,
            size,
        });
    }

    entries.sort_by(|a, b| {
        (!a.is_dir, a.name.to_lowercase(), &a.name).cmp(&(!b.is_dir, b.name.to_lowercase(), &b.name))
    });

    Ok(ListDirOutput {
        path: canonical.to_string_lossy().into_owned(),
        parent,
        entries,
    })
}

#[cfg(test)]
mod tests {
    use std::os::unix::fs::symlink;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;

    static NEXT_ID: AtomicU64 = AtomicU64::new(0);

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(prefix: &str) -> Self {
            let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "droska-list-dir-{prefix}-{}-{id}",
                std::process::id()
            ));
            fs::create_dir_all(&path).unwrap();
            Self { path }
        }

        fn path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    #[test]
    fn sorts_dirs_first_and_respects_show_hidden() {
        let dir = TempDir::new("sort-hidden");
        fs::create_dir(dir.path().join("zeta")).unwrap();
        fs::create_dir(dir.path().join("Alpha")).unwrap();
        fs::create_dir(dir.path().join(".hidden_dir")).unwrap();
        fs::write(dir.path().join("beta.txt"), b"hello").unwrap();
        fs::write(dir.path().join("aardvark.rs"), b"fn main() {}").unwrap();
        fs::write(dir.path().join(".gitignore"), b"/target\n").unwrap();

        let visible = list_dir(&ListDirArgs {
            path: dir.path().to_string_lossy().into_owned(),
            show_hidden: false,
        })
        .unwrap();

        let names: Vec<_> = visible.entries.iter().map(|e| e.name.as_str()).collect();
        assert_eq!(names, vec!["Alpha", "zeta", "aardvark.rs", "beta.txt"]);
        assert!(visible.entries[0].is_dir);
        assert_eq!(visible.entries[0].size, None);
        assert!(!visible.entries[2].is_dir);
        assert_eq!(visible.entries[2].size, Some(12));

        let with_hidden = list_dir(&ListDirArgs {
            path: dir.path().to_string_lossy().into_owned(),
            show_hidden: true,
        })
        .unwrap();
        let hidden_names: Vec<_> = with_hidden.entries.iter().map(|e| e.name.as_str()).collect();
        assert_eq!(
            hidden_names,
            vec![".hidden_dir", "Alpha", "zeta", ".gitignore", "aardvark.rs", "beta.txt"]
        );
    }

    #[test]
    fn handles_dir_file_and_broken_symlinks() {
        let dir = TempDir::new("symlinks");
        let target_dir = dir.path().join("real_dir");
        let target_file = dir.path().join("real_file.txt");
        fs::create_dir(&target_dir).unwrap();
        fs::write(&target_file, b"12345").unwrap();

        symlink(&target_dir, dir.path().join("link_dir")).unwrap();
        symlink(&target_file, dir.path().join("link_file")).unwrap();
        symlink(dir.path().join("does_not_exist"), dir.path().join("broken_link")).unwrap();

        let output = list_dir(&ListDirArgs {
            path: dir.path().to_string_lossy().into_owned(),
            show_hidden: false,
        })
        .unwrap();

        let link_dir = output.entries.iter().find(|e| e.name == "link_dir").unwrap();
        assert_eq!(link_dir.kind, EntryKind::Symlink);
        assert!(link_dir.is_dir);
        assert_eq!(link_dir.size, None);

        let link_file = output.entries.iter().find(|e| e.name == "link_file").unwrap();
        assert_eq!(link_file.kind, EntryKind::Symlink);
        assert!(!link_file.is_dir);
        assert_eq!(link_file.size, Some(5));

        let broken = output
            .entries
            .iter()
            .find(|e| e.name == "broken_link")
            .unwrap();
        assert_eq!(broken.kind, EntryKind::Symlink);
        assert!(!broken.is_dir);
        assert_eq!(broken.size, None);
    }

    #[test]
    fn root_has_no_parent_and_errors_are_typed() {
        let root = list_dir(&ListDirArgs {
            path: "/".to_owned(),
            show_hidden: false,
        })
        .unwrap();
        assert_eq!(root.path, "/");
        assert_eq!(root.parent, None);

        let dir = TempDir::new("errors");
        let file = dir.path().join("file.txt");
        fs::write(&file, b"hi").unwrap();

        let not_dir = list_dir(&ListDirArgs {
            path: file.to_string_lossy().into_owned(),
            show_hidden: false,
        })
        .unwrap_err();
        assert_eq!(not_dir.code, ToolErrorCode::NotADirectory);

        let missing = list_dir(&ListDirArgs {
            path: dir.path().join("missing").to_string_lossy().into_owned(),
            show_hidden: false,
        })
        .unwrap_err();
        assert_eq!(missing.code, ToolErrorCode::NotFound);

        let empty = list_dir(&ListDirArgs {
            path: "   ".to_owned(),
            show_hidden: false,
        })
        .unwrap_err();
        assert_eq!(empty.code, ToolErrorCode::InvalidInput);
    }
}
