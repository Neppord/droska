pub const LINE_PAGE_SIZE: usize = 1000;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Breadcrumb {
    pub label: String,
    pub path: String,
}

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

pub fn breadcrumbs(path: &str) -> Vec<Breadcrumb> {
    if path.is_empty() {
        return Vec::new();
    }

    let mut crumbs = Vec::new();
    let mut acc = String::new();

    if path.starts_with('/') {
        crumbs.push(Breadcrumb {
            label: "/".to_owned(),
            path: "/".to_owned(),
        });
    }

    for part in path.split('/').filter(|part| !part.is_empty()) {
        if (acc.is_empty() && path.starts_with('/')) || (!acc.is_empty() && !acc.ends_with('/')) {
            acc.push('/');
        }
        acc.push_str(part);
        crumbs.push(Breadcrumb {
            label: part.to_owned(),
            path: acc.clone(),
        });
    }

    crumbs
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

pub fn scoped_breadcrumbs(path: &str, root: &str) -> Vec<Breadcrumb> {
    if path.is_empty() {
        return Vec::new();
    }
    if root.is_empty() || !is_within_root(path, root) {
        return breadcrumbs(path);
    }

    let trimmed_root = root.trim_end_matches('/');
    let root_label = trimmed_root
        .rsplit('/')
        .next()
        .filter(|s| !s.is_empty())
        .unwrap_or("/");
    let mut crumbs = vec![Breadcrumb {
        label: root_label.to_owned(),
        path: root.to_owned(),
    }];

    let rel = path
        .trim_end_matches('/')
        .strip_prefix(trimmed_root)
        .unwrap_or("");
    let mut acc = root.trim_end_matches('/').to_owned();
    for part in rel.split('/').filter(|part| !part.is_empty()) {
        acc.push('/');
        acc.push_str(part);
        crumbs.push(Breadcrumb {
            label: part.to_owned(),
            path: acc.clone(),
        });
    }
    crumbs
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn root_scoping_and_breadcrumbs() {
        assert!(is_within_root("/repo", "/repo"));
        assert!(is_within_root("/repo/crates/web", "/repo"));
        assert!(!is_within_root("/repo2", "/repo"));
        assert!(!is_within_root("/", "/repo"));

        let crumbs = scoped_breadcrumbs("/repo/crates/web", "/repo");
        assert_eq!(
            crumbs,
            vec![
                Breadcrumb {
                    label: "repo".to_owned(),
                    path: "/repo".to_owned(),
                },
                Breadcrumb {
                    label: "crates".to_owned(),
                    path: "/repo/crates".to_owned(),
                },
                Breadcrumb {
                    label: "web".to_owned(),
                    path: "/repo/crates/web".to_owned(),
                },
            ]
        );
    }
}
