use droska_protocol::{FindFilesArgs, FindFilesOutput, ToolError, ToolErrorCode};
use ignore::WalkBuilder;

use crate::resolve_non_empty_path;

pub const DEFAULT_MAX_FILES: usize = 200;
pub const MAX_FIND_FILES: usize = 5_000;
const MAX_FIND_SCAN: usize = 20_000;

/// Recursively discover files under `args.path` (respecting `.gitignore`, skipping `.git` and `target/`).
pub fn find_files(args: &FindFilesArgs) -> Result<FindFilesOutput, ToolError> {
    let base = resolve_non_empty_path(&args.path)?;
    if !base.exists() {
        return Err(ToolError {
            code: ToolErrorCode::NotFound,
            message: format!("{}: path not found", base.display()),
        });
    }
    if !base.is_dir() {
        return Err(ToolError {
            code: ToolErrorCode::NotADirectory,
            message: format!("{}: not a directory", base.display()),
        });
    }

    let max_results = args
        .max_results
        .unwrap_or(DEFAULT_MAX_FILES)
        .clamp(1, MAX_FIND_FILES);
    let needle = args
        .pattern
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_lowercase);

    let mut walker = WalkBuilder::new(&base);
    walker
        .hidden(false)
        .git_ignore(true)
        .git_global(true)
        .git_exclude(true)
        .filter_entry(|entry| {
            let name = entry.file_name().to_string_lossy();
            name != ".git" && name != "target"
        });

    let mut all_matches = Vec::new();
    let mut scan_truncated = false;
    for entry in walker.build().flatten() {
        if !entry.file_type().is_some_and(|ft| ft.is_file()) {
            continue;
        }
        let rel = entry
            .path()
            .strip_prefix(&base)
            .unwrap_or(entry.path())
            .to_string_lossy()
            .replace('\\', "/");
        if let Some(ref pat) = needle
            && !rel.to_lowercase().contains(pat)
        {
            continue;
        }
        if all_matches.len() >= MAX_FIND_SCAN {
            scan_truncated = true;
            break;
        }
        all_matches.push(rel);
    }

    all_matches.sort();
    let total_matches = all_matches.len();
    let truncated = scan_truncated || total_matches > max_results;
    all_matches.truncate(max_results);

    Ok(FindFilesOutput {
        path: base.to_string_lossy().into_owned(),
        total_matches,
        truncated,
        files: all_matches,
    })
}
