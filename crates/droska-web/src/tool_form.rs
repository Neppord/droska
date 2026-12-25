use std::collections::{BTreeMap, HashSet};

use leptos::prelude::*;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParamKind {
    String,
    Enum(Vec<String>),
    Integer { minimum: Option<i64> },
    Number,
    Boolean,
    Json,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParamField {
    pub name: String,
    pub description: Option<String>,
    pub kind: ParamKind,
    pub required: bool,
    pub nullable: bool,
    pub default_bool: Option<bool>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FieldValue {
    Text(String),
    Bool(bool),
}

fn parse_param_kind(prop: &serde_json::Value) -> (ParamKind, bool) {
    let (primary_type, type_nullable) = match prop.get("type") {
        Some(serde_json::Value::String(s)) => (Some(s.as_str()), s == "null"),
        Some(serde_json::Value::Array(arr)) => {
            let mut non_null = Vec::new();
            let mut has_null = false;
            for item in arr {
                if let Some(s) = item.as_str() {
                    if s == "null" {
                        has_null = true;
                    } else {
                        non_null.push(s);
                    }
                }
            }
            let primary = if non_null.len() == 1 {
                Some(non_null[0])
            } else {
                None
            };
            (primary, has_null)
        }
        _ => (None, false),
    };

    if let Some(opts) = prop.get("enum").and_then(|v| v.as_array()) {
        let enum_has_null = opts.iter().any(|v| v.is_null());
        let strings: Vec<String> = opts
            .iter()
            .filter_map(|v| v.as_str().map(str::to_owned))
            .collect();
        if !strings.is_empty() {
            return (ParamKind::Enum(strings), type_nullable || enum_has_null);
        }
    }

    let kind = match primary_type {
        Some("string") => ParamKind::String,
        Some("integer") => ParamKind::Integer {
            minimum: prop.get("minimum").and_then(|v| v.as_i64()),
        },
        Some("number") => ParamKind::Number,
        Some("boolean") => ParamKind::Boolean,
        _ => ParamKind::Json,
    };

    (kind, type_nullable)
}

fn build_param_field(name: &str, prop: &serde_json::Value, required: bool) -> ParamField {
    let (kind, nullable) = parse_param_kind(prop);
    let default_bool = prop.get("default").and_then(|v| v.as_bool());
    let description = prop
        .get("description")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);

    ParamField {
        name: name.to_owned(),
        description,
        kind,
        required,
        nullable,
        default_bool,
    }
}

pub fn parse_tool_params(schema: &serde_json::Value) -> Vec<ParamField> {
    let Some(props) = schema.get("properties").and_then(|v| v.as_object()) else {
        return Vec::new();
    };

    let required_order: Vec<String> = schema
        .get("required")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().map(str::to_owned))
                .collect()
        })
        .unwrap_or_default();

    let mut seen_required = HashSet::new();
    let mut fields = Vec::with_capacity(props.len());

    for req_name in &required_order {
        if let Some(prop) = props.get(req_name)
            && seen_required.insert(req_name.clone())
        {
            fields.push(build_param_field(req_name, prop, true));
        }
    }

    let mut optional_names: Vec<&String> = props
        .keys()
        .filter(|name| !seen_required.contains(name.as_str()))
        .collect();
    optional_names.sort();

    for opt_name in optional_names {
        let prop = &props[opt_name];
        fields.push(build_param_field(opt_name, prop, false));
    }

    fields
}

pub fn initial_values(
    tool_name: &str,
    fields: &[ParamField],
    repo_root: &str,
) -> BTreeMap<String, FieldValue> {
    let mut values = BTreeMap::new();
    for field in fields {
        let val = match &field.kind {
            ParamKind::Boolean => FieldValue::Bool(field.default_bool.unwrap_or(false)),
            ParamKind::Enum(opts) => {
                let initial = if field.required {
                    opts.first().cloned().unwrap_or_default()
                } else {
                    String::new()
                };
                FieldValue::Text(initial)
            }
            _ => {
                let default_text = match (tool_name, field.name.as_str()) {
                    ("bash", "cwd")
                    | (
                        "python__rename_identifier"
                        | "rust__rename_symbol"
                        | "rust__diagnostics"
                        | "rust__find_references"
                        | "droska__list_wizard_examples"
                        | "droska__get_wizard_example",
                        "root",
                    )
                    | ("droska__promote_wizard_to_native", "repo_root") => repo_root.to_owned(),
                    ("bash", "timeout_ms") => "30000".to_owned(),
                    ("droska__create_single_shot_wizard_tool", "allowed_tools") => "[\"bash\"]".to_owned(),
                    ("droska__create_multi_shot_wizard_tool", "allowed_tools") => {
                        "[\"list_dir\", \"read_file\", \"grep\", \"recursive_grep\", \"bash\"]"
                            .to_owned()
                    }
                    ("droska__create_single_shot_wizard_tool" | "droska__create_multi_shot_wizard_tool", "parameters") => {
                        "{\n  \"type\": \"object\",\n  \"properties\": {},\n  \"required\": []\n}"
                            .to_owned()
                    }
                    _ => String::new(),
                };
                FieldValue::Text(default_text)
            }
        };
        values.insert(field.name.clone(), val);
    }
    values
}

pub fn build_args_json(
    fields: &[ParamField],
    values: &BTreeMap<String, FieldValue>,
) -> Result<serde_json::Value, String> {
    let mut obj = serde_json::Map::new();

    for field in fields {
        if let ParamKind::Boolean = &field.kind {
            let checked = matches!(values.get(&field.name), Some(FieldValue::Bool(true)));
            obj.insert(field.name.clone(), serde_json::Value::Bool(checked));
            continue;
        }

        let raw = match values.get(&field.name) {
            Some(FieldValue::Text(s)) => s.as_str(),
            _ => "",
        };
        let trimmed = raw.trim();

        if trimmed.is_empty() {
            if matches!(field.kind, ParamKind::String)
                && matches!(field.name.as_str(), "new_text" | "content")
            {
                obj.insert(field.name.clone(), serde_json::Value::String(raw.to_owned()));
                continue;
            }
            if field.required {
                return Err(format!("Argument '{}' is required.", field.name));
            }
            continue;
        }

        let value = match &field.kind {
            ParamKind::String | ParamKind::Enum(_) => serde_json::Value::String(raw.to_owned()),
            ParamKind::Integer { minimum } => {
                let parsed: i64 = trimmed.parse().map_err(|_| {
                    format!("Argument '{}' must be a valid integer.", field.name)
                })?;
                if let Some(min) = minimum
                    && parsed < *min
                {
                    return Err(format!(
                        "Argument '{}' must be at least {min}.",
                        field.name
                    ));
                }
                serde_json::json!(parsed)
            }
            ParamKind::Number => {
                let parsed: f64 = trimmed.parse().map_err(|_| {
                    format!("Argument '{}' must be a valid number.", field.name)
                })?;
                let num = serde_json::Number::from_f64(parsed).ok_or_else(|| {
                    format!("Argument '{}' must be a finite number.", field.name)
                })?;
                serde_json::Value::Number(num)
            }
            ParamKind::Json => serde_json::from_str(trimmed).map_err(|err| {
                format!("Argument '{}' must be valid JSON: {err}", field.name)
            })?,
            ParamKind::Boolean => unreachable!("boolean handled above"),
        };

        obj.insert(field.name.clone(), value);
    }

    Ok(serde_json::Value::Object(obj))
}

pub fn render_param_field(
    field: ParamField,
    tool_values: RwSignal<BTreeMap<String, FieldValue>>,
) -> impl IntoView {
    let type_label = match (&field.kind, field.nullable) {
        (ParamKind::String, true) => "string | null",
        (ParamKind::String, false) => "string",
        (ParamKind::Enum(_), true) => "enum | null",
        (ParamKind::Enum(_), false) => "enum",
        (ParamKind::Integer { .. }, true) => "integer | null",
        (ParamKind::Integer { .. }, false) => "integer",
        (ParamKind::Number, true) => "number | null",
        (ParamKind::Number, false) => "number",
        (ParamKind::Boolean, true) => "boolean | null",
        (ParamKind::Boolean, false) => "boolean",
        (ParamKind::Json, true) => "json | null",
        (ParamKind::Json, false) => "json",
    };
    let read_name = field.name.clone();
    let write_name = field.name.clone();
    let help_text = field.description.clone();
    let is_req = field.required;
    let field_title = field.name.clone();
    let is_multiline = matches!(
        field.name.as_str(),
        "old_text" | "new_text" | "content" | "instructions"
    );

    let control = match field.kind {
        ParamKind::Boolean => view! {
            <label class="grep-checkbox">
                <input
                    type="checkbox"
                    prop:checked=move || {
                        tool_values.with(|map| matches!(map.get(&read_name), Some(FieldValue::Bool(true))))
                    }
                    on:change=move |ev| {
                        let checked = event_target_checked(&ev);
                        tool_values.update(|map| {
                            map.insert(write_name.clone(), FieldValue::Bool(checked));
                        });
                    }
                />
                <span>{field_title.clone()}</span>
            </label>
        }
        .into_any(),
        ParamKind::Enum(opts) => view! {
            <select
                class="path-input ticket-select"
                prop:value=move || {
                    tool_values.with(|map| match map.get(&read_name) {
                        Some(FieldValue::Text(s)) => s.clone(),
                        _ => String::new(),
                    })
                }
                on:change=move |ev| {
                    let val = event_target_value(&ev);
                    tool_values.update(|map| {
                        map.insert(write_name.clone(), FieldValue::Text(val));
                    });
                }
            >
                {(!is_req).then(|| view! { <option value="">"-- optional --"</option> })}
                {opts
                    .into_iter()
                    .map(|opt| {
                        let label = opt.clone();
                        view! { <option value=opt>{label}</option> }
                    })
                    .collect_view()}
            </select>
        }
        .into_any(),
        ParamKind::Integer { minimum } => view! {
            <input
                type="number"
                step="1"
                min=minimum.map(|m| m.to_string())
                class="path-input"
                prop:value=move || {
                    tool_values.with(|map| match map.get(&read_name) {
                        Some(FieldValue::Text(s)) => s.clone(),
                        _ => String::new(),
                    })
                }
                on:input=move |ev| {
                    let val = event_target_value(&ev);
                    tool_values.update(|map| {
                        map.insert(write_name.clone(), FieldValue::Text(val));
                    });
                }
            />
        }
        .into_any(),
        ParamKind::Number => view! {
            <input
                type="number"
                step="any"
                class="path-input"
                prop:value=move || {
                    tool_values.with(|map| match map.get(&read_name) {
                        Some(FieldValue::Text(s)) => s.clone(),
                        _ => String::new(),
                    })
                }
                on:input=move |ev| {
                    let val = event_target_value(&ev);
                    tool_values.update(|map| {
                        map.insert(write_name.clone(), FieldValue::Text(val));
                    });
                }
            />
        }
        .into_any(),
        ParamKind::Json => view! {
            <textarea
                class="ticket-textarea"
                rows="3"
                spellcheck="false"
                placeholder="{}"
                prop:value=move || {
                    tool_values.with(|map| match map.get(&read_name) {
                        Some(FieldValue::Text(s)) => s.clone(),
                        _ => String::new(),
                    })
                }
                on:input=move |ev| {
                    let val = event_target_value(&ev);
                    tool_values.update(|map| {
                        map.insert(write_name.clone(), FieldValue::Text(val));
                    });
                }
            ></textarea>
        }
        .into_any(),
        ParamKind::String if is_multiline => view! {
            <textarea
                class="ticket-textarea"
                rows="4"
                spellcheck="false"
                prop:value=move || {
                    tool_values.with(|map| match map.get(&read_name) {
                        Some(FieldValue::Text(s)) => s.clone(),
                        _ => String::new(),
                    })
                }
                on:input=move |ev| {
                    let val = event_target_value(&ev);
                    tool_values.update(|map| {
                        map.insert(write_name.clone(), FieldValue::Text(val));
                    });
                }
            ></textarea>
        }
        .into_any(),
        ParamKind::String => view! {
            <input
                type="text"
                class="path-input"
                spellcheck="false"
                prop:value=move || {
                    tool_values.with(|map| match map.get(&read_name) {
                        Some(FieldValue::Text(s)) => s.clone(),
                        _ => String::new(),
                    })
                }
                on:input=move |ev| {
                    let val = event_target_value(&ev);
                    tool_values.update(|map| {
                        map.insert(write_name.clone(), FieldValue::Text(val));
                    });
                }
            />
        }
        .into_any(),
    };

    view! {
        <div class="ticket-field">
            <div class="ticket-arg-header">
                <span class="ticket-field-label">{field.name}</span>
                <span class="ticket-arg-type">{type_label}</span>
                {is_req.then(|| view! { <span class="ticket-arg-required">"required"</span> })}
            </div>
            {help_text.map(|help| view! { <div class="ticket-arg-help">{help}</div> })}
            {control}
        </div>
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_and_builds_touch_file_schema() {
        let schema = serde_json::json!({
            "type": "object",
            "properties": {
                "path": { "type": "string", "description": "Path to the file to create." }
            },
            "required": ["path"]
        });

        let fields = parse_tool_params(&schema);
        assert_eq!(
            fields,
            vec![ParamField {
                name: "path".to_owned(),
                description: Some("Path to the file to create.".to_owned()),
                kind: ParamKind::String,
                required: true,
                nullable: false,
                default_bool: None,
            }]
        );

        let mut values = initial_values("touch_file", &fields, "/repo");
        assert!(build_args_json(&fields, &values).is_err());

        values.insert("path".to_owned(), FieldValue::Text("AGENTS.md".to_owned()));
        assert_eq!(
            build_args_json(&fields, &values).unwrap(),
            serde_json::json!({ "path": "AGENTS.md" })
        );
    }

    #[test]
    fn parses_bash_schema_in_required_order_with_defaults_and_integer_checks() {
        let schema = serde_json::json!({
            "type": "object",
            "properties": {
                "timeout_ms": { "type": "integer", "minimum": 1, "description": "Execution timeout in milliseconds." },
                "command": { "type": "string", "description": "Shell command to execute." },
                "cwd": { "type": "string", "description": "Working directory for the command." }
            },
            "required": ["command", "cwd", "timeout_ms"]
        });

        let fields = parse_tool_params(&schema);
        let names: Vec<&str> = fields.iter().map(|f| f.name.as_str()).collect();
        assert_eq!(names, vec!["command", "cwd", "timeout_ms"]);
        assert_eq!(fields[2].kind, ParamKind::Integer { minimum: Some(1) });

        let mut values = initial_values("bash", &fields, "/home/neppord/droska");
        assert_eq!(
            values.get("cwd"),
            Some(&FieldValue::Text("/home/neppord/droska".to_owned()))
        );
        assert_eq!(
            values.get("timeout_ms"),
            Some(&FieldValue::Text("30000".to_owned()))
        );

        values.insert("command".to_owned(), FieldValue::Text("cargo test".to_owned()));
        values.insert("timeout_ms".to_owned(), FieldValue::Text("0".to_owned()));
        assert!(build_args_json(&fields, &values).is_err());

        values.insert("timeout_ms".to_owned(), FieldValue::Text("5000".to_owned()));
        assert_eq!(
            build_args_json(&fields, &values).unwrap(),
            serde_json::json!({
                "command": "cargo test",
                "cwd": "/home/neppord/droska",
                "timeout_ms": 5000
            })
        );
    }

    #[test]
    fn handles_nullable_optional_enum_boolean_and_json_fields() {
        let schema = serde_json::json!({
            "type": "object",
            "properties": {
                "mode": { "type": "string", "enum": ["fast", "thorough"] },
                "verbose": { "type": "boolean" },
                "limit": { "type": ["integer", "null"], "minimum": 1 },
                "ratio": { "type": "number" },
                "env": { "type": "object" }
            },
            "required": ["mode"]
        });

        let fields = parse_tool_params(&schema);
        assert_eq!(fields[0].name, "mode");
        assert_eq!(
            fields[0].kind,
            ParamKind::Enum(vec!["fast".to_owned(), "thorough".to_owned()])
        );
        assert_eq!(fields[1].name, "env");
        assert_eq!(fields[1].kind, ParamKind::Json);
        assert_eq!(fields[2].name, "limit");
        assert!(fields[2].nullable);
        assert_eq!(fields[2].kind, ParamKind::Integer { minimum: Some(1) });
        assert_eq!(fields[3].name, "ratio");
        assert_eq!(fields[3].kind, ParamKind::Number);
        assert_eq!(fields[4].name, "verbose");
        assert_eq!(fields[4].kind, ParamKind::Boolean);

        let mut values = initial_values("custom", &fields, "/repo");
        assert_eq!(values.get("mode"), Some(&FieldValue::Text("fast".to_owned())));
        assert_eq!(values.get("verbose"), Some(&FieldValue::Bool(false)));

        // Optional text/json omitted when empty
        assert_eq!(
            build_args_json(&fields, &values).unwrap(),
            serde_json::json!({
                "mode": "fast",
                "verbose": false
            })
        );

        values.insert("verbose".to_owned(), FieldValue::Bool(true));
        values.insert("limit".to_owned(), FieldValue::Text("10".to_owned()));
        values.insert("ratio".to_owned(), FieldValue::Text("0.5".to_owned()));
        values.insert("env".to_owned(), FieldValue::Text(r#"{"FOO":"bar"}"#.to_owned()));
        assert_eq!(
            build_args_json(&fields, &values).unwrap(),
            serde_json::json!({
                "mode": "fast",
                "verbose": true,
                "limit": 10,
                "ratio": 0.5,
                "env": { "FOO": "bar" }
            })
        );
    }

    #[test]
    fn parses_and_builds_delete_lines_schema() {
        let schema = serde_json::json!({
            "type": "object",
            "properties": {
                "end_line": { "type": "integer", "minimum": 1, "description": "1-based last line number to delete (inclusive)." },
                "path": { "type": "string", "description": "Path to the existing file." },
                "start_line": { "type": "integer", "minimum": 1, "description": "1-based first line number to delete (inclusive)." }
            },
            "required": ["path", "start_line", "end_line"]
        });

        let fields = parse_tool_params(&schema);
        let names: Vec<&str> = fields.iter().map(|f| f.name.as_str()).collect();
        assert_eq!(names, vec!["path", "start_line", "end_line"]);
        assert_eq!(fields[1].kind, ParamKind::Integer { minimum: Some(1) });
        assert_eq!(fields[2].kind, ParamKind::Integer { minimum: Some(1) });

        let mut values = initial_values("delete_lines", &fields, "/repo");
        values.insert("path".to_owned(), FieldValue::Text("src/ticket_view.rs".to_owned()));
        values.insert("start_line".to_owned(), FieldValue::Text("10".to_owned()));
        values.insert("end_line".to_owned(), FieldValue::Text("20".to_owned()));
        assert_eq!(
            build_args_json(&fields, &values).unwrap(),
            serde_json::json!({
                "path": "src/ticket_view.rs",
                "start_line": 10,
                "end_line": 20
            })
        );

        values.insert("start_line".to_owned(), FieldValue::Text("0".to_owned()));
        assert!(build_args_json(&fields, &values).is_err());
    }

    #[test]
    fn parses_and_builds_create_wizard_tool_schema() {
        let schema = serde_json::json!({
            "type": "object",
            "properties": {
                "name": { "type": "string", "description": "ASCII snake_case identifier for the new Wizard tool." },
                "description": { "type": "string", "description": "Description of what the tool does." },
                "parameters": { "type": "object", "description": "JSON Schema object defining the tool's input arguments." },
                "allowed_tools": {
                    "type": "array",
                    "items": { "type": "string" },
                    "description": "Existing registered tools (e.g. [\"bash\"]) that the Wizard is allowed to invoke."
                },
                "instructions": { "type": "string", "description": "Prompt instructions telling the Wizard how to carry out the tool." }
            },
            "required": ["name", "description", "parameters", "allowed_tools", "instructions"]
        });

        let fields = parse_tool_params(&schema);
        let names: Vec<&str> = fields.iter().map(|f| f.name.as_str()).collect();
        assert_eq!(
            names,
            vec![
                "name",
                "description",
                "parameters",
                "allowed_tools",
                "instructions",
            ]
        );
        assert_eq!(fields[2].kind, ParamKind::Json);
        assert_eq!(fields[3].kind, ParamKind::Json);

        let mut values = initial_values("droska__create_single_shot_wizard_tool", &fields, "/repo");
        assert_eq!(
            values.get("allowed_tools"),
            Some(&FieldValue::Text("[\"bash\"]".to_owned()))
        );
        assert_eq!(
            values.get("parameters"),
            Some(&FieldValue::Text(
                "{\n  \"type\": \"object\",\n  \"properties\": {},\n  \"required\": []\n}"
                    .to_owned()
            ))
        );

        values.insert("name".to_owned(), FieldValue::Text("rename_file".to_owned()));
        values.insert(
            "description".to_owned(),
            FieldValue::Text("Rename or move a file.".to_owned()),
        );
        values.insert(
            "instructions".to_owned(),
            FieldValue::Text("Run mv on the requested files.".to_owned()),
        );

        let payload = build_args_json(&fields, &values).unwrap();
        assert_eq!(
            payload,
            serde_json::json!({
                "name": "rename_file",
                "description": "Rename or move a file.",
                "parameters": {
                    "type": "object",
                    "properties": {},
                    "required": []
                },
                "allowed_tools": ["bash"],
                "instructions": "Run mv on the requested files."
            })
        );

        let multi_values = initial_values("droska__create_multi_shot_wizard_tool", &fields, "/repo");
        assert_eq!(
            multi_values.get("allowed_tools"),
            Some(&FieldValue::Text(
                "[\"list_dir\", \"read_file\", \"grep\", \"recursive_grep\", \"bash\"]".to_owned()
            ))
        );
        assert_eq!(
            multi_values.get("parameters"),
            Some(&FieldValue::Text(
                "{\n  \"type\": \"object\",\n  \"properties\": {},\n  \"required\": []\n}"
                    .to_owned()
            ))
        );
    }

    #[test]
    fn allows_empty_content_and_parses_nullable_enum_and_bool_default() {
        let schema = serde_json::json!({
            "type": "object",
            "properties": {
                "new_text": { "type": "string" },
                "role": { "type": ["string", "null"], "enum": ["human", "requester", null] },
                "include_declaration": { "type": "boolean", "default": true }
            },
            "required": ["new_text"]
        });
        let fields = parse_tool_params(&schema);
        let role_field = fields.iter().find(|f| f.name == "role").unwrap();
        assert!(role_field.nullable);
        assert_eq!(
            role_field.kind,
            ParamKind::Enum(vec!["human".to_owned(), "requester".to_owned()])
        );
        let inc_field = fields
            .iter()
            .find(|f| f.name == "include_declaration")
            .unwrap();
        assert_eq!(inc_field.default_bool, Some(true));

        let values = initial_values("rust__find_references", &fields, "/repo");
        assert_eq!(values.get("include_declaration"), Some(&FieldValue::Bool(true)));
        let built = build_args_json(&fields, &values).unwrap();
        assert_eq!(built["new_text"], "");
        assert_eq!(built["include_declaration"], true);
        assert!(built.get("role").is_none());

        let rename_schema = serde_json::json!({
            "type": "object",
            "properties": {
                "root": { "type": "string" },
                "file": { "type": "string" },
                "line": { "type": "integer", "minimum": 1 },
                "col": { "type": "integer", "minimum": 1 },
                "new_name": { "type": "string" }
            },
            "required": ["root", "file", "line", "col", "new_name"]
        });
        let rename_fields = parse_tool_params(&rename_schema);
        let py_rename_values = initial_values("python__rename_identifier", &rename_fields, "/repo");
        assert_eq!(
            py_rename_values.get("root"),
            Some(&FieldValue::Text("/repo".to_owned()))
        );
    }
}
