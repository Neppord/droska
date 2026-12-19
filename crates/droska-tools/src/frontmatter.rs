use std::path::Path;

use droska_protocol::{ToolError, ToolErrorCode};

pub(crate) fn serialize_yaml_frontmatter<T: serde::Serialize>(
    value: &T,
    label: &str,
) -> Result<String, ToolError> {
    let raw_yaml = serde_saphyr::to_string(value).map_err(|err| ToolError {
        code: ToolErrorCode::IoError,
        message: format!("failed to serialize {label} frontmatter: {err}"),
    })?;

    let mut yaml = raw_yaml.trim_end_matches(['\r', '\n']);
    if let Some(rest) = yaml
        .strip_prefix("---\r\n")
        .or_else(|| yaml.strip_prefix("---\n"))
    {
        yaml = rest;
    }
    if let Some(rest) = yaml
        .strip_suffix("\r\n...")
        .or_else(|| yaml.strip_suffix("\n..."))
    {
        yaml = rest;
    }
    Ok(yaml.trim_end_matches(['\r', '\n']).to_owned())
}

pub(crate) fn split_frontmatter<'a>(
    file_path: &Path,
    raw: &'a str,
) -> Result<(String, Vec<&'a str>), ToolError> {
    let lines: Vec<&str> = raw
        .lines()
        .map(|l| l.strip_suffix('\r').unwrap_or(l))
        .collect();

    if lines.first().copied() != Some("---") {
        return Err(ToolError {
            code: ToolErrorCode::InvalidData,
            message: format!(
                "{}: missing opening YAML frontmatter '---'",
                file_path.display()
            ),
        });
    }

    let Some(end_rel) = lines[1..].iter().position(|&line| line == "---") else {
        return Err(ToolError {
            code: ToolErrorCode::InvalidData,
            message: format!(
                "{}: missing closing YAML frontmatter '---'",
                file_path.display()
            ),
        });
    };
    let close_idx = 1 + end_rel;
    Ok((lines[1..close_idx].join("\n"), lines[close_idx + 1..].to_vec()))
}

pub(crate) fn generate_timestamp_hex_id(ts_prefix: &str, label: &str) -> Result<String, ToolError> {
    let mut rnd = [0u8; 3];
    getrandom::fill(&mut rnd).map_err(|err| ToolError {
        code: ToolErrorCode::IoError,
        message: format!("failed to generate random {label} suffix: {err}"),
    })?;
    Ok(format!("{ts_prefix}-{:02x}{:02x}{:02x}", rnd[0], rnd[1], rnd[2]))
}

pub(crate) fn validate_slug_id(id: &str, label: &str) -> Result<(), ToolError> {
    if id.is_empty()
        || !id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
    {
        return Err(ToolError {
            code: ToolErrorCode::InvalidInput,
            message: format!("invalid {label} id: {id:?}"),
        });
    }
    Ok(())
}
