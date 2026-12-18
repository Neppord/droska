use std::fs;

use droska_protocol::{
    EditFileArgs, EditFileOutput, ToolError, ToolErrorCode, WriteFileArgs, WriteFileOutput,
};

use crate::{map_io_error, resolve_non_empty_path};

/// Deterministic exact-text replacement in an existing UTF-8 file.
pub fn edit_file(args: &EditFileArgs) -> Result<EditFileOutput, ToolError> {
    if args.old_text.is_empty() {
        return Err(ToolError {
            code: ToolErrorCode::InvalidInput,
            message: "old_text must not be empty".to_owned(),
        });
    }
    let path = resolve_non_empty_path(&args.path)?;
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
    fs::write(&path, updated).map_err(|err| map_io_error(err, &path))?;

    Ok(EditFileOutput {
        path: path.to_string_lossy().into_owned(),
        replacements: if args.replace_all { matches } else { 1 },
        bytes_written,
    })
}

/// Create or overwrite a UTF-8 text file, creating parent directories if needed.
pub fn write_file(args: &WriteFileArgs) -> Result<WriteFileOutput, ToolError> {
    let path = resolve_non_empty_path(&args.path)?;
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|err| map_io_error(err, parent))?;
    }
    let bytes_written = args.content.len();
    fs::write(&path, &args.content).map_err(|err| map_io_error(err, &path))?;

    Ok(WriteFileOutput {
        path: path.to_string_lossy().into_owned(),
        bytes_written,
    })
}
