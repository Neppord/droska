pub const LINE_PAGE_SIZE: usize = 1000;

pub fn format_bytes(bytes: u64) -> String {
    const KB: f64 = 1024.0;
    const MB: f64 = KB * 1024.0;
    const GB: f64 = MB * 1024.0;

    if bytes < 1024 {
        format!("{bytes} B")
    } else if (bytes as f64) < MB {
        format!("{:.1} KB", bytes as f64 / KB)
    } else if (bytes as f64) < GB {
        format!("{:.1} MB", bytes as f64 / MB)
    } else {
        format!("{:.2} GB", bytes as f64 / GB)
    }
}

pub fn is_within_root(path: &str, root: &str) -> bool {
    let trimmed_root = root.trim_end_matches('/');
    let trimmed_path = path.trim_end_matches('/');
    if trimmed_root.is_empty() {
        return path.starts_with('/');
    }
    trimmed_path == trimmed_root
        || trimmed_path
            .strip_prefix(trimmed_root)
            .is_some_and(|rest| rest.starts_with('/'))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn root_scoping() {
        assert!(is_within_root("/repo", "/repo"));
        assert!(is_within_root("/repo/crates/web", "/repo"));
        assert!(!is_within_root("/repo2", "/repo"));
        assert!(!is_within_root("/", "/repo"));
    }
}
