use std::fs;
use std::path::Path;

use droska_protocol::{
    EditFileArgs, EditFileOutput, Role, ToolError, ToolErrorCode, WriteFileArgs, WriteFileOutput,
};

use crate::{map_io_error, resolve_path_in_cwd, validate_write_target, write_bytes_atomic};

const MAX_EDIT_FILE_BYTES: u64 = 16 * 1024 * 1024;

/// Deterministic exact-text replacement resolving relative paths in `cwd` and enforcing write boundaries.
pub fn edit_file_in(
    args: &EditFileArgs,
    role: Role,
    cwd: Option<&Path>,
) -> Result<EditFileOutput, ToolError> {
    if args.old_text.is_empty() {
        return Err(ToolError {
            code: ToolErrorCode::InvalidInput,
            message: "old_text must not be empty".to_owned(),
        });
    }
    let resolved = resolve_path_in_cwd(&args.path, cwd)?;
    let path = validate_write_target(&resolved, role, cwd)?;
    let meta = fs::metadata(&path).map_err(|err| map_io_error(err, &path))?;
    if !meta.is_file() {
        return Err(ToolError {
            code: ToolErrorCode::NotAFile,
            message: format!("{} is not a regular file", path.display()),
        });
    }
    if meta.len() > MAX_EDIT_FILE_BYTES {
        return Err(ToolError {
            code: ToolErrorCode::InvalidInput,
            message: format!(
                "{} exceeds maximum editable size ({} bytes > {MAX_EDIT_FILE_BYTES})",
                path.display(),
                meta.len()
            ),
        });
    }
    let original = fs::read_to_string(&path).map_err(|err| map_io_error(err, &path))?;

    let matches = original.matches(&args.old_text).count();
    if matches == 0 {
        return Err(ToolError {
            code: ToolErrorCode::NotFound,
            message: format!("old_text not found in {}", path.display()),
        });
    }
    if matches > 1 && !args.replace_all {
        return Err(ToolError {
            code: ToolErrorCode::Conflict,
            message: format!(
                "old_text matched {matches} times in {} (pass replace_all=true or provide more context)",
                path.display()
            ),
        });
    }

    let updated = if args.replace_all {
        original.replace(&args.old_text, &args.new_text)
    } else {
        original.replacen(&args.old_text, &args.new_text, 1)
    };
    let bytes_written = updated.len();
    write_bytes_atomic(&path, updated.as_bytes())?;

    Ok(EditFileOutput {
        path: path.to_string_lossy().into_owned(),
        replacements: if args.replace_all { matches } else { 1 },
        bytes_written,
    })
}

/// Create or overwrite a UTF-8 text file resolving relative paths in `cwd` and enforcing write boundaries.
pub fn write_file_in(
    args: &WriteFileArgs,
    role: Role,
    cwd: Option<&Path>,
) -> Result<WriteFileOutput, ToolError> {
    let resolved = resolve_path_in_cwd(&args.path, cwd)?;
    let path = validate_write_target(&resolved, role, cwd)?;
    let bytes_written = args.content.len();
    write_bytes_atomic(&path, args.content.as_bytes())?;

    Ok(WriteFileOutput {
        path: path.to_string_lossy().into_owned(),
        bytes_written,
    })
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;

    static NEXT_ID: AtomicU64 = AtomicU64::new(0);

    #[test]
    fn enforces_cwd_and_write_confinement() {
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "droska-file-edit-{}-{id}",
            std::process::id()
        ));
        let outside = std::env::temp_dir().join(format!(
            "droska-file-edit-out-{}-{id}",
            std::process::id()
        ));
        fs::create_dir_all(root.join(".git")).unwrap();
        fs::create_dir_all(root.join(".droska/tickets")).unwrap();
        fs::create_dir_all(&outside).unwrap();

        // Relative write resolves inside cwd.
        write_file_in(
            &WriteFileArgs {
                path: "notes.txt".to_owned(),
                content: "hello world".to_owned(),
            },
            Role::ToolExecutor,
            Some(&root),
        )
        .unwrap();
        assert_eq!(fs::read_to_string(root.join("notes.txt")).unwrap(), "hello world");

        edit_file_in(
            &EditFileArgs {
                path: "notes.txt".to_owned(),
                old_text: "world".to_owned(),
                new_text: "droska".to_owned(),
                replace_all: false,
            },
            Role::ToolExecutor,
            Some(&root),
        )
        .unwrap();
        assert_eq!(fs::read_to_string(root.join("notes.txt")).unwrap(), "hello droska");

        // .git writes rejected for all roles including Human.
        let git_err = write_file_in(
            &WriteFileArgs {
                path: ".git/config".to_owned(),
                content: "bad".to_owned(),
            },
            Role::Human,
            Some(&root),
        )
        .unwrap_err();
        assert_eq!(git_err.code, ToolErrorCode::PermissionDenied);

        // Protected .droska/ metadata writes (e.g. .droska/tickets/) rejected for non-Human roles.
        let ticket_err = write_file_in(
            &WriteFileArgs {
                path: ".droska/tickets/ticket.md".to_owned(),
                content: "bad".to_owned(),
            },
            Role::ToolExecutor,
            Some(&root),
        )
        .unwrap_err();
        assert_eq!(ticket_err.code, ToolErrorCode::PermissionDenied);

        let mikado_err = write_file_in(
            &WriteFileArgs {
                path: ".droska/mikado/goal.md".to_owned(),
                content: "bad".to_owned(),
            },
            Role::ToolExecutor,
            Some(&root),
        )
        .unwrap_err();
        assert_eq!(mikado_err.code, ToolErrorCode::PermissionDenied);

        // .droska/wizards/ is workspace-editable for ToolExecutor.
        write_file_in(
            &WriteFileArgs {
                path: ".droska/wizards/custom.md".to_owned(),
                content: "wizard def".to_owned(),
            },
            Role::ToolExecutor,
            Some(&root),
        )
        .unwrap();
        assert_eq!(
            fs::read_to_string(root.join(".droska/wizards/custom.md")).unwrap(),
            "wizard def"
        );

        let traversal_err = write_file_in(
            &WriteFileArgs {
                path: ".droska/wizards/../tickets/escape.md".to_owned(),
                content: "bad".to_owned(),
            },
            Role::ToolExecutor,
            Some(&root),
        )
        .unwrap_err();
        assert_eq!(traversal_err.code, ToolErrorCode::PermissionDenied);

        // Escape outside cwd rejected for non-Human roles.
        let esc_err = write_file_in(
            &WriteFileArgs {
                path: outside.join("escape.txt").to_string_lossy().into_owned(),
                content: "bad".to_owned(),
            },
            Role::ToolExecutor,
            Some(&root),
        )
        .unwrap_err();
        assert_eq!(esc_err.code, ToolErrorCode::PermissionDenied);

        let _ = fs::remove_dir_all(&root);
        let _ = fs::remove_dir_all(&outside);
    }
}
