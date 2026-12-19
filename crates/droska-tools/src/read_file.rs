use std::fs::{self, File};
use std::io::{BufRead, BufReader, Cursor, Read};

use droska_protocol::{ReadFileArgs, ReadFileOutput, ToolError, ToolErrorCode};

use crate::{map_io_error, resolve_non_empty_path};

pub const DEFAULT_MAX_LINES: usize = 1000;
pub const MAX_OUTPUT_BYTES: usize = 256 * 1024;
const BINARY_PROBE_BYTES: usize = 8192;
const TOTAL_LINE_COUNT_MAX_BYTES: u64 = 4 * 1024 * 1024;

pub fn read_file(args: &ReadFileArgs) -> Result<ReadFileOutput, ToolError> {
    let raw_path = resolve_non_empty_path(&args.path)?;

    if args.start_line == Some(0) || args.end_line == Some(0) {
        return Err(ToolError {
            code: ToolErrorCode::InvalidInput,
            message: "start_line and end_line must be >= 1".to_owned(),
        });
    }
    if let (Some(start), Some(end)) = (args.start_line, args.end_line)
        && start > end
    {
        return Err(ToolError {
            code: ToolErrorCode::InvalidInput,
            message: format!("start_line ({start}) must be <= end_line ({end})"),
        });
    }

    let meta = fs::metadata(&raw_path).map_err(|err| map_io_error(err, &raw_path))?;
    if !meta.file_type().is_file() {
        return Err(ToolError {
            code: ToolErrorCode::NotAFile,
            message: format!("not a regular file: {}", raw_path.display()),
        });
    }

    let total_bytes = meta.len();
    let canonical = fs::canonicalize(&raw_path).map_err(|err| map_io_error(err, &raw_path))?;
    let canonical_str = canonical.to_string_lossy().into_owned();

    let mut file = File::open(&canonical).map_err(|err| map_io_error(err, &canonical))?;
    let mut probe = Vec::with_capacity(BINARY_PROBE_BYTES);
    let mut buf = [0u8; BINARY_PROBE_BYTES];
    while probe.len() < BINARY_PROBE_BYTES {
        let n = file
            .read(&mut buf[..BINARY_PROBE_BYTES - probe.len()])
            .map_err(|err| map_io_error(err, &canonical))?;
        if n == 0 {
            break;
        }
        probe.extend_from_slice(&buf[..n]);
    }

    if probe.is_empty() {
        return Ok(ReadFileOutput {
            path: canonical_str,
            total_bytes: 0,
            total_lines: Some(0),
            start_line: 0,
            end_line: 0,
            truncated: false,
            is_binary: false,
            content: String::new(),
        });
    }

    let is_binary = probe.contains(&0)
        || matches!(std::str::from_utf8(&probe), Err(err) if err.error_len().is_some());
    if is_binary {
        return Ok(ReadFileOutput {
            path: canonical_str,
            total_bytes,
            total_lines: None,
            start_line: 0,
            end_line: 0,
            truncated: false,
            is_binary: true,
            content: String::new(),
        });
    }

    let start = args.start_line.unwrap_or(1);
    let requested_end = args
        .end_line
        .unwrap_or_else(|| start.saturating_add(DEFAULT_MAX_LINES - 1));

    let mut reader = BufReader::new(Cursor::new(probe).chain(file));
    let mut line_num: usize = 1;
    let mut completed_lines: usize = 0;
    let mut at_line_start = true;
    let mut captured_end_line: usize = 0;
    let mut truncated = false;
    let mut hit_eof = false;
    let mut output_bytes = Vec::new();

    loop {
        let chunk = reader
            .fill_buf()
            .map_err(|err| map_io_error(err, &canonical))?;
        if chunk.is_empty() {
            hit_eof = true;
            break;
        }

        let mut consumed = 0usize;
        while consumed < chunk.len() {
            if line_num > requested_end {
                truncated = true;
                break;
            }

            if line_num < start {
                if let Some(rel_nl) = chunk[consumed..].iter().position(|&b| b == b'\n') {
                    consumed += rel_nl + 1;
                    completed_lines = line_num;
                    line_num += 1;
                    at_line_start = true;
                } else {
                    consumed = chunk.len();
                    at_line_start = false;
                }
                continue;
            }

            let remaining_cap = MAX_OUTPUT_BYTES - output_bytes.len();
            if remaining_cap == 0 {
                truncated = true;
                break;
            }

            let avail = &chunk[consumed..];
            let take_max = avail.len().min(remaining_cap);
            if let Some(rel_nl) = avail[..take_max].iter().position(|&b| b == b'\n') {
                let take = rel_nl + 1;
                output_bytes.extend_from_slice(&avail[..take]);
                consumed += take;
                captured_end_line = line_num;
                completed_lines = line_num;
                line_num += 1;
                at_line_start = true;
            } else {
                output_bytes.extend_from_slice(&avail[..take_max]);
                consumed += take_max;
                captured_end_line = line_num;
                at_line_start = false;
            }
        }

        reader.consume(consumed);
        if truncated {
            break;
        }
    }
    let truncated_at_line_start = at_line_start;

    let total_lines = if hit_eof {
        Some(if at_line_start {
            completed_lines
        } else {
            line_num
        })
    } else if total_bytes <= TOTAL_LINE_COUNT_MAX_BYTES {
        loop {
            let chunk = reader
                .fill_buf()
                .map_err(|err| map_io_error(err, &canonical))?;
            if chunk.is_empty() {
                break;
            }
            for &b in chunk {
                if b == b'\n' {
                    completed_lines = line_num;
                    line_num += 1;
                    at_line_start = true;
                } else {
                    at_line_start = false;
                }
            }
            let len = chunk.len();
            reader.consume(len);
        }
        Some(if at_line_start {
            completed_lines
        } else {
            line_num
        })
    } else {
        None
    };

    if truncated && output_bytes.len() == MAX_OUTPUT_BYTES && !truncated_at_line_start {
        trim_incomplete_utf8_tail(&mut output_bytes);
    } else if output_bytes.ends_with(b"\n") {
        output_bytes.pop();
        if output_bytes.ends_with(b"\r") {
            output_bytes.pop();
        }
    }

    let content = String::from_utf8_lossy(&output_bytes).into_owned();

    Ok(ReadFileOutput {
        path: canonical_str,
        total_bytes,
        total_lines,
        start_line: start,
        end_line: captured_end_line,
        truncated,
        is_binary: false,
        content,
    })
}

fn trim_incomplete_utf8_tail(bytes: &mut Vec<u8>) {
    if bytes.is_empty() {
        return;
    }
    let min_idx = bytes.len().saturating_sub(4);
    let mut lead = bytes.len() - 1;
    while lead > min_idx && (bytes[lead] & 0xC0) == 0x80 {
        lead -= 1;
    }
    if (bytes[lead] & 0xC0) != 0x80
        && let Err(err) = std::str::from_utf8(&bytes[lead..])
        && err.error_len().is_none()
    {
        bytes.truncate(lead);
    }
}

#[cfg(test)]
mod tests {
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
                "droska-read-file-{prefix}-{}-{id}",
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
    fn reads_text_trailing_newline_and_empty_line_cases() {
        let dir = TempDir::new("basic");

        let no_nl = dir.path().join("no_nl.txt");
        fs::write(&no_nl, "alpha\nbeta").unwrap();
        let out = read_file(&ReadFileArgs {
            path: no_nl.to_string_lossy().into_owned(),
            start_line: None,
            end_line: None,
        })
        .unwrap();
        assert_eq!(out.total_lines, Some(2));
        assert_eq!(out.start_line, 1);
        assert_eq!(out.end_line, 2);
        assert!(!out.truncated);
        assert_eq!(out.content, "alpha\nbeta");

        let with_nl = dir.path().join("with_nl.txt");
        fs::write(&with_nl, "alpha\nbeta\n").unwrap();
        let out = read_file(&ReadFileArgs {
            path: with_nl.to_string_lossy().into_owned(),
            start_line: None,
            end_line: None,
        })
        .unwrap();
        assert_eq!(out.total_lines, Some(2));
        assert_eq!(out.end_line, 2);
        assert_eq!(out.content, "alpha\nbeta");

        let trailing_blank = dir.path().join("trailing_blank.txt");
        fs::write(&trailing_blank, "alpha\n\n").unwrap();
        let out = read_file(&ReadFileArgs {
            path: trailing_blank.to_string_lossy().into_owned(),
            start_line: None,
            end_line: None,
        })
        .unwrap();
        assert_eq!(out.total_lines, Some(2));
        assert_eq!(out.end_line, 2);
        assert_eq!(out.content, "alpha\n");
        assert_eq!(out.content.split('\n').collect::<Vec<_>>(), vec!["alpha", ""]);

        let single_nl = dir.path().join("single_nl.txt");
        fs::write(&single_nl, "\n").unwrap();
        let out = read_file(&ReadFileArgs {
            path: single_nl.to_string_lossy().into_owned(),
            start_line: None,
            end_line: None,
        })
        .unwrap();
        assert_eq!(out.total_lines, Some(1));
        assert_eq!(out.start_line, 1);
        assert_eq!(out.end_line, 1);
        assert_eq!(out.content, "");

        let empty = dir.path().join("empty.txt");
        fs::write(&empty, "").unwrap();
        let out = read_file(&ReadFileArgs {
            path: empty.to_string_lossy().into_owned(),
            start_line: None,
            end_line: None,
        })
        .unwrap();
        assert_eq!(out.total_bytes, 0);
        assert_eq!(out.total_lines, Some(0));
        assert_eq!(out.start_line, 0);
        assert_eq!(out.end_line, 0);
        assert!(!out.truncated);
    }

    #[test]
    fn line_slices_and_eof_behavior() {
        let dir = TempDir::new("slices");
        let file = dir.path().join("lines.txt");
        fs::write(&file, "l1\nl2\nl3\nl4\n").unwrap();

        let mid = read_file(&ReadFileArgs {
            path: file.to_string_lossy().into_owned(),
            start_line: Some(2),
            end_line: Some(3),
        })
        .unwrap();
        assert_eq!(mid.start_line, 2);
        assert_eq!(mid.end_line, 3);
        assert_eq!(mid.total_lines, Some(4));
        assert!(mid.truncated);
        assert_eq!(mid.content, "l2\nl3");

        let exact_end = read_file(&ReadFileArgs {
            path: file.to_string_lossy().into_owned(),
            start_line: Some(3),
            end_line: Some(4),
        })
        .unwrap();
        assert_eq!(exact_end.start_line, 3);
        assert_eq!(exact_end.end_line, 4);
        assert!(!exact_end.truncated);
        assert_eq!(exact_end.content, "l3\nl4");

        let past_eof = read_file(&ReadFileArgs {
            path: file.to_string_lossy().into_owned(),
            start_line: Some(10),
            end_line: Some(20),
        })
        .unwrap();
        assert_eq!(past_eof.start_line, 10);
        assert_eq!(past_eof.end_line, 0);
        assert_eq!(past_eof.total_lines, Some(4));
        assert!(!past_eof.truncated);
        assert_eq!(past_eof.content, "");
    }

    #[test]
    fn truncates_above_default_lines_and_max_bytes() {
        let dir = TempDir::new("limits");

        let many_lines = dir.path().join("many.txt");
        let body: String = (1..=1205).map(|i| format!("line {i}\n")).collect();
        fs::write(&many_lines, &body).unwrap();
        let out = read_file(&ReadFileArgs {
            path: many_lines.to_string_lossy().into_owned(),
            start_line: None,
            end_line: None,
        })
        .unwrap();
        assert_eq!(out.start_line, 1);
        assert_eq!(out.end_line, DEFAULT_MAX_LINES);
        assert_eq!(out.total_lines, Some(1205));
        assert!(out.truncated);

        let huge_line = dir.path().join("huge_single.txt");
        let mut line = "x".repeat(MAX_OUTPUT_BYTES - 2);
        line.push_str("😀rest_of_line");
        fs::write(&huge_line, line.as_bytes()).unwrap();
        let out = read_file(&ReadFileArgs {
            path: huge_line.to_string_lossy().into_owned(),
            start_line: None,
            end_line: None,
        })
        .unwrap();
        assert_eq!(out.start_line, 1);
        assert_eq!(out.end_line, 1);
        assert_eq!(out.total_lines, Some(1));
        assert!(out.truncated);
        assert_eq!(out.content.len(), MAX_OUTPUT_BYTES - 2);
        assert!(!out.content.contains('\u{FFFD}'));

        // Same boundary check when the file ends with a trailing newline (<= 4 MB counting loop).
        let huge_line_nl = dir.path.join("huge_nl.txt");
        let mut content_nl = line;
        content_nl.push('\n');
        fs::write(&huge_line_nl, content_nl.as_bytes()).unwrap();
        let out_nl = read_file(&ReadFileArgs {
            path: huge_line_nl.to_string_lossy().into_owned(),
            start_line: None,
            end_line: None,
        })
        .unwrap();
        assert_eq!(out_nl.total_lines, Some(1));
        assert!(out_nl.truncated);
        assert_eq!(out_nl.content.len(), MAX_OUTPUT_BYTES - 2);
        assert!(!out_nl.content.contains('\u{FFFD}'));
    }

    #[test]
    fn binary_detection_and_utf8_probe_boundary() {
        let dir = TempDir::new("binary");

        let nul = dir.path().join("nul.bin");
        fs::write(&nul, b"hello\0world").unwrap();
        let out = read_file(&ReadFileArgs {
            path: nul.to_string_lossy().into_owned(),
            start_line: None,
            end_line: None,
        })
        .unwrap();
        assert!(out.is_binary);
        assert_eq!(out.total_lines, None);
        assert!(out.content.is_empty());

        let invalid_utf8 = dir.path().join("bad.bin");
        fs::write(&invalid_utf8, [0x61, 0xFF, 0xFE, 0x62]).unwrap();
        let out = read_file(&ReadFileArgs {
            path: invalid_utf8.to_string_lossy().into_owned(),
            start_line: None,
            end_line: None,
        })
        .unwrap();
        assert!(out.is_binary);

        let boundary = dir.path().join("utf8_boundary.txt");
        let mut text = "a".repeat(BINARY_PROBE_BYTES - 2);
        text.push('😀');
        text.push_str("tail");
        fs::write(&boundary, text.as_bytes()).unwrap();
        let out = read_file(&ReadFileArgs {
            path: boundary.to_string_lossy().into_owned(),
            start_line: None,
            end_line: None,
        })
        .unwrap();
        assert!(!out.is_binary);
        assert_eq!(out.content, text);
    }

    #[test]
    fn errors_on_dir_missing_and_invalid_ranges() {
        let dir = TempDir::new("errors");
        let file = dir.path().join("f.txt");
        fs::write(&file, "abc").unwrap();

        let err = read_file(&ReadFileArgs {
            path: dir.path().to_string_lossy().into_owned(),
            start_line: None,
            end_line: None,
        })
        .unwrap_err();
        assert_eq!(err.code, ToolErrorCode::NotAFile);

        let err = read_file(&ReadFileArgs {
            path: dir.path().join("nope.txt").to_string_lossy().into_owned(),
            start_line: None,
            end_line: None,
        })
        .unwrap_err();
        assert_eq!(err.code, ToolErrorCode::NotFound);

        for (start, end) in [(Some(0), None), (None, Some(0)), (Some(5), Some(3))] {
            let err = read_file(&ReadFileArgs {
                path: file.to_string_lossy().into_owned(),
                start_line: start,
                end_line: end,
            })
            .unwrap_err();
            assert_eq!(err.code, ToolErrorCode::InvalidInput);
        }
    }
}
