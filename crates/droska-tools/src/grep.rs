use std::fs::{self, File};
use std::io::{BufRead, BufReader, Cursor, Read};
use std::path::{Path, PathBuf};

use droska_protocol::{GrepArgs, GrepMatch, GrepOutput, ToolError, ToolErrorCode};
use ignore::gitignore::{Gitignore, GitignoreBuilder};
use regex::{Regex, RegexBuilder};

use crate::{map_io_error, resolve_non_empty_path};

pub const DEFAULT_MAX_MATCHES: usize = 50;
pub const MAX_GREP_MATCHES: usize = 500;
pub const MAX_GREP_LINE_BYTES: usize = 512;
pub const DEFAULT_MAX_OUTPUT_BYTES: usize = 16 * 1024;
pub const MAX_GREP_OUTPUT_BYTES: usize = 64 * 1024;
const MAX_GREP_READ_LINE_BYTES: usize = 1_048_576;
const BINARY_PROBE_BYTES: usize = 8192;

struct SearchState {
    max_matches: usize,
    max_output_bytes: usize,
    offset: usize,
    seen_matches: usize,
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
    if args.max_output_bytes == Some(0) {
        return Err(ToolError {
            code: ToolErrorCode::InvalidInput,
            message: "max_output_bytes must be >= 1".to_owned(),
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
    let max_output_bytes = args
        .max_output_bytes
        .unwrap_or(DEFAULT_MAX_OUTPUT_BYTES)
        .min(MAX_GREP_OUTPUT_BYTES);
    let mut state = SearchState {
        max_matches,
        max_output_bytes,
        offset: args.offset,
        seen_matches: 0,
        files_searched: 0,
        output_bytes: 0,
        matches: Vec::new(),
        truncated: false,
    };

    if meta.is_file() {
        search_file(&canonical, &re, &mut state, true)?;
    } else if meta.is_dir() {
        let mut ignores = build_initial_ignores(&canonical);
        if recursive {
            search_dir_recursive(&canonical, &re, args.show_hidden, &mut ignores, &mut state, true)?;
        } else {
            search_dir_flat(&canonical, &re, args.show_hidden, &ignores, &mut state)?;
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

    let next_offset = state
        .truncated
        .then_some(state.offset + state.matches.len());

    Ok(GrepOutput {
        path: canonical_str,
        pattern: args.pattern.clone(),
        recursive,
        files_searched: state.files_searched,
        offset: state.offset,
        next_offset,
        matches: state.matches,
        truncated: state.truncated,
    })
}

fn load_gitignore_file(root: &Path, ignore_file: &Path) -> Option<Gitignore> {
    if !ignore_file.is_file() {
        return None;
    }
    let mut builder = GitignoreBuilder::new(root);
    let _ = builder.add(ignore_file);
    builder.build().ok()
}

fn build_initial_ignores(start_dir: &Path) -> Vec<Gitignore> {
    let mut dirs: Vec<&Path> = Vec::new();
    let mut repo_root: Option<&Path> = None;
    for ancestor in start_dir.ancestors() {
        dirs.push(ancestor);
        if ancestor.join(".git").exists() {
            repo_root = Some(ancestor);
            break;
        }
    }

    let mut ignores = Vec::new();
    if let Some(root) = repo_root {
        if let Some(exclude) = load_gitignore_file(root, &root.join(".git/info/exclude")) {
            ignores.push(exclude);
        }
        for dir in dirs.into_iter().rev() {
            if let Some(gi) = load_gitignore_file(dir, &dir.join(".gitignore")) {
                ignores.push(gi);
            }
        }
    } else if let Some(gi) = load_gitignore_file(start_dir, &start_dir.join(".gitignore")) {
        ignores.push(gi);
    }
    ignores
}

fn is_skipped_dir_name(name: &str) -> bool {
    name == ".git" || name == "target"
}

fn is_gitignored(ignores: &[Gitignore], path: &Path, is_dir: bool) -> bool {
    for matcher in ignores.iter().rev() {
        match matcher.matched(path, is_dir) {
            ignore::Match::Ignore(_) => return true,
            ignore::Match::Whitelist(_) => return false,
            ignore::Match::None => {}
        }
    }
    false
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
    ignores: &[Gitignore],
    state: &mut SearchState,
) -> Result<(), ToolError> {
    let entries = sorted_dir_entries(dir, show_hidden, true)?;
    for (name, entry_path) in entries {
        if state.truncated {
            break;
        }
        if is_skipped_dir_name(&name) {
            continue;
        }
        if let Ok(meta) = fs::metadata(&entry_path)
            && meta.is_file()
            && !is_gitignored(ignores, &entry_path, false)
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
    ignores: &mut Vec<Gitignore>,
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
                && !is_gitignored(ignores, &entry_path, false)
            {
                search_file(&entry_path, re, state, false)?;
            }
        } else if sym_meta.is_dir() {
            if is_skipped_dir_name(&name) || is_gitignored(ignores, &entry_path, true) {
                continue;
            }
            let pushed = if let Some(gi) = load_gitignore_file(&entry_path, &entry_path.join(".gitignore")) {
                ignores.push(gi);
                true
            } else {
                false
            };
            search_dir_recursive(&entry_path, re, show_hidden, ignores, state, false)?;
            if pushed {
                ignores.pop();
            }
        } else if sym_meta.is_file() && !is_gitignored(ignores, &entry_path, false) {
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
        let mut saw_bytes = false;
        let mut hit_newline = false;
        let mut read_err = None;
        loop {
            let avail = match reader.fill_buf() {
                Ok(b) => b,
                Err(err) => {
                    read_err = Some(err);
                    break;
                }
            };
            if avail.is_empty() {
                break;
            }
            saw_bytes = true;
            let (take, found_nl) = match avail.iter().position(|&b| b == b'\n') {
                Some(pos) => (pos + 1, true),
                None => (avail.len(), false),
            };
            if line_buf.len() < MAX_GREP_READ_LINE_BYTES {
                let keep = take.min(MAX_GREP_READ_LINE_BYTES - line_buf.len());
                line_buf.extend_from_slice(&avail[..keep]);
            }
            reader.consume(take);
            if found_nl {
                hit_newline = true;
                break;
            }
        }
        if let Some(err) = read_err {
            if strict_open {
                return Err(map_io_error(err, path));
            }
            break;
        }
        if !saw_bytes {
            break;
        }
        let _ = hit_newline;
        line_number += 1;
        if line_buf.ends_with(b"\n") {
            line_buf.pop();
        }
        if line_buf.ends_with(b"\r") {
            line_buf.pop();
        }

        let decoded = String::from_utf8_lossy(&line_buf);
        if let Some(m) = re.find(&decoded) {
            if state.seen_matches < state.offset {
                state.seen_matches += 1;
                continue;
            }
            let column = decoded[..m.start()].chars().count() + 1;
            let line = truncate_line(&decoded, MAX_GREP_LINE_BYTES);
            let entry_bytes = path_str.len() + line.len() + 32;
            if state.matches.len() >= state.max_matches
                || (!state.matches.is_empty()
                    && state.output_bytes + entry_bytes > state.max_output_bytes)
            {
                state.truncated = true;
                break;
            }
            state.seen_matches += 1;
            state.output_bytes += entry_bytes;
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
            offset: 0,
            max_output_bytes: None,
        })
        .unwrap();
        assert!(!regex_out.recursive);
        assert_eq!(regex_out.files_searched, 1);
        assert!(!regex_out.truncated);
        assert_eq!(regex_out.offset, 0);
        assert_eq!(regex_out.next_offset, None);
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
            offset: 0,
            max_output_bytes: None,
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
            offset: 0,
            max_output_bytes: None,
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
            offset: 0,
            max_output_bytes: None,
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
            offset: 0,
            max_output_bytes: None,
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
            offset: 0,
            max_output_bytes: None,
        })
        .unwrap();
        assert_eq!(exact.matches.len(), 3);
        assert!(!exact.truncated);
        assert_eq!(exact.next_offset, None);

        let capped = grep(&GrepArgs {
            pattern: "hit".to_owned(),
            path: file.to_string_lossy().into_owned(),
            case_insensitive: false,
            fixed_strings: true,
            show_hidden: false,
            max_matches: Some(2),
            offset: 0,
            max_output_bytes: None,
        })
        .unwrap();
        assert_eq!(capped.matches.len(), 2);
        assert!(capped.truncated);
        assert_eq!(capped.next_offset, Some(2));

        assert_eq!(
            grep(&GrepArgs {
                pattern: String::new(),
                path: file.to_string_lossy().into_owned(),
                case_insensitive: false,
                fixed_strings: false,
                show_hidden: false,
                max_matches: None,
                offset: 0,
                max_output_bytes: None,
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
                offset: 0,
                max_output_bytes: None,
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
                max_matches: None,
                offset: 0,
                max_output_bytes: Some(0),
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
                offset: 0,
                max_output_bytes: None,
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
                offset: 0,
                max_output_bytes: None,
            })
            .unwrap_err()
            .code,
            ToolErrorCode::NotFound
        );
    }

    #[test]
    fn recursive_grep_skips_target_and_gitignored_paths() {
        let dir = TempDir::new("gitignore");
        let root = dir.path();
        fs::create_dir(root.join(".git")).unwrap();
        fs::create_dir_all(root.join("target/debug")).unwrap();
        fs::create_dir_all(root.join("ignored_dir")).unwrap();
        fs::create_dir_all(root.join("src")).unwrap();

        fs::write(
            root.join(".gitignore"),
            "*.log\n/ignored_dir/\n!important.log\n",
        )
        .unwrap();
        fs::write(root.join("src/.gitignore"), "*.tmp\n").unwrap();

        fs::write(root.join("target/debug/out.txt"), "needle in target\n").unwrap();
        fs::write(root.join("ignored_dir/skip.txt"), "needle in ignored dir\n").unwrap();
        fs::write(root.join("debug.log"), "needle in ignored log\n").unwrap();
        fs::write(root.join("important.log"), "needle negated keep\n").unwrap();
        fs::write(root.join("src/scratch.tmp"), "needle in nested gitignore\n").unwrap();
        fs::write(root.join("src/main.rs"), "needle keep src\n").unwrap();

        let out = recursive_grep(&GrepArgs {
            pattern: "needle".to_owned(),
            path: root.to_string_lossy().into_owned(),
            case_insensitive: false,
            fixed_strings: true,
            show_hidden: false,
            max_matches: None,
            offset: 0,
            max_output_bytes: None,
        })
        .unwrap();

        let matched_paths: Vec<&str> = out.matches.iter().map(|m| m.path.as_str()).collect();
        assert_eq!(out.matches.len(), 2, "got {matched_paths:?}");
        assert!(matched_paths.iter().any(|p| p.ends_with("important.log")));
        assert!(matched_paths.iter().any(|p| p.ends_with("src/main.rs")));

        // Subtree invocation also honors parent repo `.gitignore`.
        let sub_out = recursive_grep(&GrepArgs {
            pattern: "needle".to_owned(),
            path: root.join("src").to_string_lossy().into_owned(),
            case_insensitive: false,
            fixed_strings: true,
            show_hidden: false,
            max_matches: None,
            offset: 0,
            max_output_bytes: None,
        })
        .unwrap();
        assert_eq!(sub_out.matches.len(), 1);
        assert!(sub_out.matches[0].path.ends_with("src/main.rs"));
    }

    #[test]
    fn grep_paginates_by_max_matches_and_max_output_bytes() {
        let dir = TempDir::new("paginate");
        let file = dir.path().join("items.txt");
        fs::write(
            &file,
            "needle 0 line\nneedle 1 line\nneedle 2 line\nneedle 3 line\nneedle 4 line\n",
        )
        .unwrap();
        let file_str = file.to_string_lossy().into_owned();

        // Page through with max_matches = 2.
        let mut collected = Vec::new();
        let mut offset = 0usize;
        loop {
            let page = grep(&GrepArgs {
                pattern: "needle".to_owned(),
                path: file_str.clone(),
                case_insensitive: false,
                fixed_strings: true,
                show_hidden: false,
                max_matches: Some(2),
                offset,
                max_output_bytes: None,
            })
            .unwrap();
            assert_eq!(page.offset, offset);
            collected.extend(page.matches.iter().map(|m| m.line.clone()));
            match page.next_offset {
                Some(next) => {
                    assert!(page.truncated);
                    assert!(next > offset);
                    offset = next;
                }
                None => {
                    assert!(!page.truncated);
                    break;
                }
            }
        }
        assert_eq!(
            collected,
            vec![
                "needle 0 line",
                "needle 1 line",
                "needle 2 line",
                "needle 3 line",
                "needle 4 line",
            ]
        );

        // Even with max_output_bytes = 1, every page yields 1 match so pagination makes progress.
        let mut byte_collected = Vec::new();
        let mut byte_offset = 0usize;
        loop {
            let page = grep(&GrepArgs {
                pattern: "needle".to_owned(),
                path: file_str.clone(),
                case_insensitive: false,
                fixed_strings: true,
                show_hidden: false,
                max_matches: None,
                offset: byte_offset,
                max_output_bytes: Some(1),
            })
            .unwrap();
            assert_eq!(page.matches.len(), 1);
            byte_collected.push(page.matches[0].line.clone());
            match page.next_offset {
                Some(next) => byte_offset = next,
                None => break,
            }
        }
        assert_eq!(byte_collected, collected);
    }
}
