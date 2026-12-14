pub const LINE_PAGE_SIZE: usize = 1000;

#[derive(Clone, PartialEq, Eq)]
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
