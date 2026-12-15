use std::fs::{self, File};
use std::io::{BufRead, BufReader, Cursor, Read};
use std::path::{Path, PathBuf};

use droska_protocol::{GrepArgs, GrepMatch, GrepOutput, ToolError, ToolErrorCode};
use regex::{Regex, RegexBuilder};

use crate::{map_io_error, resolve_non_empty_path};

pub const DEFAULT_MAX_MATCHES: usize = 200;
pub const MAX_GREP_MATCHES: usize = 2000;
pub const MAX_GREP_LINE_BYTES: usize = 4096;
pub const MAX_GREP_OUTPUT_BYTES: usize = 256 * 1024;
const BINARY_PROBE_BYTES: usize = 8192;

struct SearchState {
    max_matches: usize,
    files_searched: usize,
    output_bytes: usize,
    matches: Vec<GrepMatch>,
    truncated: bool,
}

/// Search lines in a file or immediate directory entries (`recursive = false`).
pub fn grep(args: &GrepArgs) -> Result<GrepOutput, ToolError> {
    run_grep(args, false)
}

/// Search lines recursively across directories (`recursive = true`).
pub fn recursive_grep(args: &GrepArgs) -> Result<GrepOutput, ToolError> {
    run_grep(args, true)
}

fn run_grep(args: &GrepArgs, recursive: bool) -> Result<GrepOutput, ToolError> {
    if args.pattern.is_empty() {
        return Err(ToolError {
            code: ToolErrorCode::InvalidInput,
            message: "pattern must not be empty".to_owned(),
        });
    }
    if args.max_matches == Some(0) {
        return Err(ToolError {
            code: ToolErrorCode::InvalidInput,
            message: "max_matches must be >= 1".to_owned(),
        });
    }

    let expr = if args.fixed_strings {
        regex::escape(&args.pattern)
    } else {
        args.pattern.clone()
    };
    let re = RegexBuilder::new(&expr)
        .case_insensitive(args.case_insensitive)
        .build()
        .map_err(|err| ToolError {
            code: ToolErrorCode::InvalidInput,
            message: format!("invalid grep pattern: {err}"),
        })?;

    let raw_path = resolve_non_empty_path(&args.path)?;
    let meta = fs::metadata(&raw_path).map_err(|err| map_io_error(err, &raw_path))?;
    let canonical = fs::canonicalize(&raw_path).map_err(|err| map_io_error(err, &raw_path))?;
    let canonical_str = canonical.to_string_lossy().into_owned();

    let max_matches = args
        .max_matches
        .unwrap_or(DEFAULT_MAX_MATCHES)
        .min(MAX_GREP_MATCHES);
    let mut state = SearchState {
        max_matches,
        files_searched: 0,
        output_bytes: 0,
        matches: Vec::new(),
        truncated: false,
    };

    if meta.is_file() {
        search_file(&canonical, &re, &mut state, true)?;
    } else if meta.is_dir() {
        if recursive {
            search_dir_recursive(&canonical, &re, args.show_hidden, &mut state, true)?;
        } else {
            search_dir_flat(&canonical, &re, args.show_hidden, &mut state)?;
        }
    } else {
        return Err(ToolError {
            code: ToolErrorCode::NotAFile,
            message: format!(
                "not a regular file or directory: {}",
                raw_path.display()
            ),
        });
    }

    Ok(GrepOutput {
        path: canonical_str,
        pattern: args.pattern.clone(),
        recursive,
        files_searched: state.files_searched,
        matches: state.matches,
        truncated: state.truncated,
    })
}

fn sorted_dir_entries(
    dir: &Path,
    show_hidden: bool,
    strict: bool,
) -> Result<Vec<(String, PathBuf)>, ToolError> {
    let read_dir = match fs::read_dir(dir) {
        Ok(rd) => rd,
        Err(err) if strict => return Err(map_io_error(err, dir)),
        Err(_) => return Ok(Vec::new()),
    };

    let mut entries = Vec::new();
    for entry_res in read_dir {
        let entry = match entry_res {
            Ok(e) => e,
            Err(err) if strict => return Err(map_io_error(err, dir)),
            Err(_) => continue,
        };
        let name = entry.file_name().to_string_lossy().into_owned();
        if !show_hidden && name.starts_with('.') {
            continue;
        }
        entries.push((name, entry.path()));
    }
    entries.sort_by(|a, b| (a.0.to_lowercase(), &a.0).cmp(&(b.0.to_lowercase(), &b.0)));
    Ok(entries)
}

fn search_dir_flat(
    dir: &Path,
    re: &Regex,
    show_hidden: bool,
    state: &mut SearchState,
) -> Result<(), ToolError> {
    let entries = sorted_dir_entries(dir, show_hidden, true)?;
    for (_, entry_path) in entries {
        if state.truncated {
            break;
        }
        if let Ok(meta) = fs::metadata(&entry_path)
            && meta.is_file()
        {
            search_file(&entry_path, re, state, false)?;
        }
    }
    Ok(())
}

fn search_dir_recursive(
    dir: &Path,
    re: &Regex,
    show_hidden: bool,
    state: &mut SearchState,
    is_root: bool,
) -> Result<(), ToolError> {
    let entries = sorted_dir_entries(dir, show_hidden, is_root)?;
    for (name, entry_path) in entries {
        if state.truncated {
            break;
        }
        let Ok(sym_meta) = fs::symlink_metadata(&entry_path) else {
            continue;
        };

        if sym_meta.file_type().is_symlink() {
            if let Ok(target) = fs::metadata(&entry_path)
                && target.is_file()
            {
                search_file(&entry_path, re, state, false)?;
            }
        } else if sym_meta.is_dir() {
            if name == ".git" {
                continue;
            }
            search_dir_recursive(&entry_path, re, show_hidden, state, false)?;
        } else if sym_meta.is_file() {
            search_file(&entry_path, re, state, false)?;
        }
    }
    Ok(())
}

fn search_file(
    path: &Path,
    re: &Regex,
    state: &mut SearchState,
    strict_open: bool,
) -> Result<(), ToolError> {
    let mut file = match File::open(path) {
        Ok(f) => f,
        Err(err) if strict_open => return Err(map_io_error(err, path)),
        Err(_) => return Ok(()),
    };

    let mut probe = Vec::with_capacity(BINARY_PROBE_BYTES);
    let mut buf = [0u8; BINARY_PROBE_BYTES];
    while probe.len() < BINARY_PROBE_BYTES {
        let n = match file.read(&mut buf[..BINARY_PROBE_BYTES - probe.len()]) {
            Ok(n) => n,
            Err(err) if strict_open => return Err(map_io_error(err, path)),
            Err(_) => return Ok(()),
        };
        if n == 0 {
            break;
        }
        probe.extend_from_slice(&buf[..n]);
    }

    if probe.is_empty() {
        state.files_searched += 1;
        return Ok(());
    }

    let is_binary = probe.contains(&0)
        || matches!(std::str::from_utf8(&probe), Err(err) if err.error_len().is_some());
    if is_binary {
        return Ok(());
    }

    state.files_searched += 1;
    let path_str = path.to_string_lossy().into_owned();
    let mut reader = BufReader::new(Cursor::new(probe).chain(file));
    let mut line_buf = Vec::new();
    let mut line_number = 0usize;

    loop {
        line_buf.clear();
        let n = match reader.read_until(b'\n', &mut line_buf) {
            Ok(n) => n,
            Err(err) if strict_open => return Err(map_io_error(err, path)),
            Err(_) => break,
        };
        if n == 0 {
            break;
        }
        line_number += 1;
        if line_buf.ends_with(b"\n") {
            line_buf.pop();
        }
        if line_buf.ends_with(b"\r") {
            line_buf.pop();
        }

        let decoded = String::from_utf8_lossy(&line_buf);
        if let Some(m) = re.find(&decoded) {
            if state.matches.len() >= state.max_matches
                || state.output_bytes >= MAX_GREP_OUTPUT_BYTES
            {
                state.truncated = true;
                break;
            }
            let column = decoded[..m.start()].chars().count() + 1;
            let line = truncate_line(&decoded, MAX_GREP_LINE_BYTES);
            state.output_bytes += path_str.len() + line.len() + 16;
            state.matches.push(GrepMatch {
                path: path_str.clone(),
                line_number,
                column,
                line,
            });
        }
    }

    Ok(())
}

fn truncate_line(line: &str, max_bytes: usize) -> String {
    if line.len() <= max_bytes {
        return line.to_owned();
    }
    let mut end = max_bytes;
    while end > 0 && !line.is_char_boundary(end) {
        end -= 1;
    }
    let mut out = line[..end].to_owned();
    out.push('…');
    out
}

#[cfg(test)]
mod tests {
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
                "droska-grep-{prefix}-{}-{id}",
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
    fn single_file_regex_case_fixed_and_utf8_column() {
        let dir = TempDir::new("single");
        let file = dir.path().join("sample.rs");
        fs::write(
            &file,
            "åäö fn alpha(x: i32)\r\nFn BETA\nliteral .* needle\n",
        )
        .unwrap();

        let regex_out = grep(&GrepArgs {
            pattern: r"fn\s+\w+".to_owned(),
            path: file.to_string_lossy().into_owned(),
            case_insensitive: true,
            fixed_strings: false,
            show_hidden: false,
            max_matches: None,
        })
        .unwrap();
        assert!(!regex_out.recursive);
        assert_eq!(regex_out.files_searched, 1);
        assert!(!regex_out.truncated);
        assert_eq!(regex_out.matches.len(), 2);
        assert_eq!(regex_out.matches[0].line_number, 1);
        assert_eq!(regex_out.matches[0].column, 5);
        assert_eq!(regex_out.matches[0].line, "åäö fn alpha(x: i32)");
        assert_eq!(regex_out.matches[1].line_number, 2);
        assert_eq!(regex_out.matches[1].column, 1);

        let fixed_out = grep(&GrepArgs {
            pattern: ".*".to_owned(),
            path: file.to_string_lossy().into_owned(),
            case_insensitive: false,
            fixed_strings: true,
            show_hidden: false,
            max_matches: None,
        })
        .unwrap();
        assert_eq!(fixed_out.matches.len(), 1);
        assert_eq!(fixed_out.matches[0].line_number, 3);
        assert_eq!(fixed_out.matches[0].column, 9);
    }

    #[test]
    fn flat_and_recursive_grep_respect_hidden_git_binary_and_symlinks() {
        let dir = TempDir::new("tree");
        let sub = dir.path().join("sub");
        let hidden_dir = dir.path().join(".hidden");
        let git_dir = dir.path().join(".git");
        fs::create_dir(&sub).unwrap();
        fs::create_dir(&hidden_dir).unwrap();
        fs::create_dir(&git_dir).unwrap();

        fs::write(dir.path().join("top.txt"), "needle top\n").unwrap();
        fs::write(dir.path().join(".env"), "needle hidden root\n").unwrap();
        fs::write(sub.join("nested.txt"), "needle nested\n").unwrap();
        fs::write(hidden_dir.join("secret.txt"), "needle hidden dir\n").unwrap();
        fs::write(git_dir.join("HEAD"), "needle inside git\n").unwrap();
        fs::write(dir.path().join("bin.dat"), b"\x00needle binary\x00").unwrap();

        #[cfg(unix)]
        std::os::unix::fs::symlink(dir.path(), sub.join("loop_link")).unwrap();

        let flat = grep(&GrepArgs {
            pattern: "needle".to_owned(),
            path: dir.path().to_string_lossy().into_owned(),
            case_insensitive: false,
            fixed_strings: true,
            show_hidden: false,
            max_matches: None,
        })
        .unwrap();
        assert!(!flat.recursive);
        assert_eq!(flat.files_searched, 1);
        assert_eq!(flat.matches.len(), 1);
        assert!(flat.matches[0].path.ends_with("top.txt"));

        let rec_visible = recursive_grep(&GrepArgs {
            pattern: "needle".to_owned(),
            path: dir.path().to_string_lossy().into_owned(),
            case_insensitive: false,
            fixed_strings: true,
            show_hidden: false,
            max_matches: None,
        })
        .unwrap();
        assert!(rec_visible.recursive);
        assert_eq!(rec_visible.files_searched, 2);
        assert_eq!(rec_visible.matches.len(), 2);

        let rec_hidden = recursive_grep(&GrepArgs {
            pattern: "needle".to_owned(),
            path: dir.path().to_string_lossy().into_owned(),
            case_insensitive: false,
            fixed_strings: true,
            show_hidden: true,
            max_matches: None,
        })
        .unwrap();
        // Includes .env and .hidden/secret.txt, skips .git and bin.dat
        assert_eq!(rec_hidden.files_searched, 4);
        assert_eq!(rec_hidden.matches.len(), 4);
        assert!(rec_hidden.matches.iter().all(|m| !m.path.contains(".git")));
    }

    #[test]
    fn truncates_at_max_matches_and_validates_inputs() {
        let dir = TempDir::new("limits");
        let file = dir.path().join("many.txt");
        fs::write(&file, "hit 1\nhit 2\nhit 3\n").unwrap();

        let exact = grep(&GrepArgs {
            pattern: "hit".to_owned(),
            path: file.to_string_lossy().into_owned(),
            case_insensitive: false,
            fixed_strings: true,
            show_hidden: false,
            max_matches: Some(3),
        })
        .unwrap();
        assert_eq!(exact.matches.len(), 3);
        assert!(!exact.truncated);

        let capped = grep(&GrepArgs {
            pattern: "hit".to_owned(),
            path: file.to_string_lossy().into_owned(),
            case_insensitive: false,
            fixed_strings: true,
            show_hidden: false,
            max_matches: Some(2),
        })
        .unwrap();
        assert_eq!(capped.matches.len(), 2);
        assert!(capped.truncated);

        assert_eq!(
            grep(&GrepArgs {
                pattern: String::new(),
                path: file.to_string_lossy().into_owned(),
                case_insensitive: false,
                fixed_strings: false,
                show_hidden: false,
                max_matches: None,
            })
            .unwrap_err()
            .code,
            ToolErrorCode::InvalidInput
        );

        assert_eq!(
            grep(&GrepArgs {
                pattern: "hit".to_owned(),
                path: file.to_string_lossy().into_owned(),
                case_insensitive: false,
                fixed_strings: false,
                show_hidden: false,
                max_matches: Some(0),
            })
            .unwrap_err()
            .code,
            ToolErrorCode::InvalidInput
        );

        assert_eq!(
            grep(&GrepArgs {
                pattern: "[unclosed".to_owned(),
                path: file.to_string_lossy().into_owned(),
                case_insensitive: false,
                fixed_strings: false,
                show_hidden: false,
                max_matches: None,
            })
            .unwrap_err()
            .code,
            ToolErrorCode::InvalidInput
        );

        assert_eq!(
            grep(&GrepArgs {
                pattern: "hit".to_owned(),
                path: dir.path().join("missing.txt").to_string_lossy().into_owned(),
                case_insensitive: false,
                fixed_strings: true,
                show_hidden: false,
                max_matches: None,
            })
            .unwrap_err()
            .code,
            ToolErrorCode::NotFound
        );
    }
}
