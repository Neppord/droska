use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};

use droska_protocol::{
    BashArgs, CreateWizardToolArgs, EditFileArgs, FindFilesArgs, GetTranscriptArgs,
    GetWizardExampleArgs, GitDiffArgs, GitLogArgs, GrepArgs, ListDirArgs, ListWizardExamplesArgs,
    PythonRunDoctestsArgs, ReadFileArgs, Role, RustDiagnosticsArgs, RustFindReferencesArgs,
    RustRenameSymbolArgs, SearchTranscriptsArgs, ToolBackendKind, ToolCall, ToolDescriptor,
    ToolError, ToolErrorCode, ToolOutput, ToolTag, WriteFileArgs,
};
use serde::Serialize;
use serde::de::DeserializeOwned;

use droska_store::{repo_config, resolve_repo_root, transcript, wizard_examples};

use crate::create_wizard_tool::{
    LoadedWizardTool, WIZARDS_DIR_NAME, load_wizard_tools_from_dir,
};
use crate::{
    bash, create_wizard_tool, file_edit, find_files, git_read, grep, list_dir, python_doctest,
    read_file, resolve_path_in_cwd, rust_lsp,
};

fn resolve_arg_in_cwd(raw: &str, cwd: Option<&Path>) -> Result<String, ToolError> {
    let resolved = resolve_path_in_cwd(raw, cwd)?;
    Ok(resolved.to_string_lossy().into_owned())
}

/// Invocation request delivered to a configured [`WizardExecutor`] for SingleShotWizard or MultiShotWizard tools.
#[derive(Clone, Copy)]
pub struct WizardToolRequest<'a> {
    pub descriptor: &'a ToolDescriptor,
    pub instructions: &'a str,
    pub args: &'a serde_json::Value,
    pub role: Role,
    pub cwd: Option<&'a Path>,
    pub registry: &'a ToolRegistry,
}

/// Incremental progress event emitted while executing a Wizard-backed tool.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WizardProgressEvent {
    Phase(String),
    TurnStart { starts_in_thinking: bool },
    Chunk(String),
    Log(String),
}

/// Runtime backend capable of executing a Wizard-backed tool.
pub trait WizardExecutor: Send + Sync {
    fn execute_wizard_tool(&self, req: &WizardToolRequest<'_>) -> Result<serde_json::Value, ToolError>;

    fn execute_wizard_tool_with_progress(
        &self,
        req: &WizardToolRequest<'_>,
        _on_event: &mut dyn FnMut(WizardProgressEvent),
    ) -> Result<serde_json::Value, ToolError> {
        self.execute_wizard_tool(req)
    }
}

/// Invocation context delivered to a native Rust tool handler.
#[derive(Clone, Copy)]
pub struct RustToolContext<'a> {
    pub role: Role,
    pub cwd: Option<&'a Path>,
    pub registry: &'a ToolRegistry,
}

/// Native Rust tool handler operating on typed JSON arguments and results.
pub type RustToolHandler = Arc<
    dyn Fn(RustToolContext<'_>, serde_json::Value) -> Result<serde_json::Value, ToolError>
        + Send
        + Sync,
>;

/// Specification stored for a Wizard-backed tool.
#[derive(Debug, Clone)]
pub struct WizardToolSpec {
    pub instructions: String,
}

/// Concrete backend implementation backing a registered tool.
#[derive(Clone)]
pub enum ToolImplementation {
    Rust(RustToolHandler),
    SingleShotWizard(WizardToolSpec),
    MultiShotWizard(WizardToolSpec),
}

#[derive(Clone)]
struct RegisteredTool {
    descriptor: ToolDescriptor,
    implementation: ToolImplementation,
}

struct RegistryState {
    tools: BTreeMap<String, RegisteredTool>,
    dynamic_wizards: BTreeSet<String>,
    visible_tools: Option<BTreeSet<String>>,
    repo_root: Option<PathBuf>,
}

impl RegistryState {
    fn is_visible(&self, name: &str, desc: &ToolDescriptor) -> bool {
        let Some(allow) = &self.visible_tools else {
            return true;
        };
        if self.dynamic_wizards.contains(name) {
            return true;
        }
        allow.contains(name)
            || desc
                .namespace
                .as_deref()
                .is_some_and(|ns| allow.contains(ns))
    }
}

/// Central catalog and policy-enforcing dispatcher for both Rust and Wizard-backed tools.
pub struct ToolRegistry {
    state: RwLock<RegistryState>,
    wizard: Option<Arc<dyn WizardExecutor>>,
}

fn is_allowed_descriptor(role: Role, desc: &ToolDescriptor) -> bool {
    if role == Role::Human || (role == Role::Verifier && desc.name == "bash") {
        return true;
    }
    if desc.is_write() {
        return matches!(role, Role::ToolExecutor);
    }
    if desc.is_read_only() {
        return matches!(role, Role::Requester | Role::Verifier);
    }
    false
}

fn resolve_allowed_tools_and_tags_in(
    tools: &BTreeMap<String, RegisteredTool>,
    allowed_tools: Vec<String>,
) -> Result<(Vec<String>, Vec<ToolTag>), ToolError> {
    let mut unique_allowed = Vec::with_capacity(allowed_tools.len());
    let mut inherited_tags = Vec::new();
    for raw in allowed_tools {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(ToolError {
                code: ToolErrorCode::InvalidInput,
                message: "allowed_tools entries must not be empty".to_owned(),
            });
        }
        if !unique_allowed.iter().any(|existing: &String| existing == trimmed) {
            let target = tools.get(trimmed).ok_or_else(|| ToolError {
                code: ToolErrorCode::NotFound,
                message: format!("unknown tool in allowed_tools: {trimmed}"),
            })?;
            for &tag in &target.descriptor.tags {
                if !inherited_tags.contains(&tag) {
                    inherited_tags.push(tag);
                }
            }
            unique_allowed.push(trimmed.to_owned());
        }
    }
    if unique_allowed.is_empty() {
        return Err(ToolError {
            code: ToolErrorCode::InvalidInput,
            message: "wizard tool must specify at least one allowed tool".to_owned(),
        });
    }
    Ok((unique_allowed, inherited_tags))
}

fn insert_registered_tool(
    tools: &mut BTreeMap<String, RegisteredTool>,
    name: String,
    description: String,
    parameters: serde_json::Value,
    tags: Vec<ToolTag>,
    allowed_tools: Vec<String>,
    implementation: ToolImplementation,
) -> Result<(), ToolError> {
    let name = name.trim().to_owned();
    if name.is_empty() {
        return Err(ToolError {
            code: ToolErrorCode::InvalidInput,
            message: "tool name must not be empty".to_owned(),
        });
    }
    if tools.contains_key(&name) {
        return Err(ToolError {
            code: ToolErrorCode::Conflict,
            message: format!("duplicate tool registration: {name}"),
        });
    }
    if tags.is_empty() {
        return Err(ToolError {
            code: ToolErrorCode::InvalidInput,
            message: format!("tool '{name}' must specify at least one capability tag"),
        });
    }

    let canonical_tags: Vec<ToolTag> = [ToolTag::Read, ToolTag::Write]
        .into_iter()
        .filter(|tag| tags.contains(tag))
        .collect();

    let backend = match &implementation {
        ToolImplementation::Rust(_) => ToolBackendKind::Rust,
        ToolImplementation::SingleShotWizard(_) => ToolBackendKind::SingleShotWizard,
        ToolImplementation::MultiShotWizard(_) => ToolBackendKind::MultiShotWizard,
    };
    let requires_ticket = canonical_tags.contains(&ToolTag::Write);

    let namespace = name
        .split_once("__")
        .map(|(ns, _)| ns.to_owned())
        .filter(|ns| !ns.is_empty());
    let descriptor = ToolDescriptor {
        name: name.clone(),
        namespace,
        description,
        parameters,
        tags: canonical_tags,
        backend,
        allowed_tools,
        requires_ticket,
    };

    tools.insert(
        name,
        RegisteredTool {
            descriptor,
            implementation,
        },
    );
    Ok(())
}

fn register_wizard_in_map(
    tools: &mut BTreeMap<String, RegisteredTool>,
    kind: ToolBackendKind,
    name: String,
    description: String,
    parameters: serde_json::Value,
    allowed_tools: Vec<String>,
    instructions: String,
) -> Result<(), ToolError> {
    let (unique_allowed, inherited_tags) = resolve_allowed_tools_and_tags_in(tools, allowed_tools)?;
    let spec = WizardToolSpec { instructions };
    let implementation = match kind {
        ToolBackendKind::SingleShotWizard => ToolImplementation::SingleShotWizard(spec),
        ToolBackendKind::MultiShotWizard => ToolImplementation::MultiShotWizard(spec),
        ToolBackendKind::Rust => {
            unreachable!("register_wizard_in_map only supports SingleShotWizard and MultiShotWizard")
        }
    };
    insert_registered_tool(
        tools,
        name,
        description,
        parameters,
        inherited_tags,
        unique_allowed,
        implementation,
    )
}

impl ToolRegistry {
    /// Create an empty registry with an optional [`WizardExecutor`].
    pub fn new(wizard: Option<Arc<dyn WizardExecutor>>) -> Self {
        Self {
            state: RwLock::new(RegistryState {
                tools: BTreeMap::new(),
                dynamic_wizards: BTreeSet::new(),
                visible_tools: None,
                repo_root: None,
            }),
            wizard,
        }
    }

    /// Create a registry pre-populated with fixed built-in Rust and Wizard tools (isolated from `.droska/wizards/`).
    pub fn with_builtin_tools(wizard: Option<Arc<dyn WizardExecutor>>) -> Self {
        let mut reg = Self::new(wizard);
        reg.register_builtins()
            .expect("built-in tool definitions must always be valid");
        reg
    }

    /// Create a built-in registry and load repository `.droska/wizards/*.md` tool definitions and `.droska.yml` from `root`.
    pub fn with_builtin_tools_for_repo(
        root: &Path,
        wizard: Option<Arc<dyn WizardExecutor>>,
    ) -> Result<Self, ToolError> {
        let reg = Self::with_builtin_tools(wizard);
        reg.reload_wizards(root)?;
        reg.reload_repo_config(root)?;
        Ok(reg)
    }

    /// Register a single-shot Wizard-backed tool under `name`, inheriting capability tags from `allowed_tools`.
    pub fn register_single_shot_wizard(
        &mut self,
        name: impl Into<String>,
        description: impl Into<String>,
        parameters: serde_json::Value,
        allowed_tools: Vec<String>,
        instructions: impl Into<String>,
    ) -> Result<(), ToolError> {
        let mut guard = self.state.write().unwrap_or_else(|e| e.into_inner());
        register_wizard_in_map(
            &mut guard.tools,
            ToolBackendKind::SingleShotWizard,
            name.into(),
            description.into(),
            parameters,
            allowed_tools,
            instructions.into(),
        )
    }

    /// Register a multi-shot Wizard-backed tool under `name`, inheriting capability tags from `allowed_tools`.
    pub fn register_multi_shot_wizard(
        &mut self,
        name: impl Into<String>,
        description: impl Into<String>,
        parameters: serde_json::Value,
        allowed_tools: Vec<String>,
        instructions: impl Into<String>,
    ) -> Result<(), ToolError> {
        let mut guard = self.state.write().unwrap_or_else(|e| e.into_inner());
        register_wizard_in_map(
            &mut guard.tools,
            ToolBackendKind::MultiShotWizard,
            name.into(),
            description.into(),
            parameters,
            allowed_tools,
            instructions.into(),
        )
    }

    pub fn register_rust(
        &mut self,
        name: impl Into<String>,
        description: impl Into<String>,
        parameters: serde_json::Value,
        tags: Vec<ToolTag>,
        handler: RustToolHandler,
    ) -> Result<(), ToolError> {
        let mut guard = self.state.write().unwrap_or_else(|e| e.into_inner());
        insert_registered_tool(
            &mut guard.tools,
            name.into(),
            description.into(),
            parameters,
            tags,
            Vec::new(),
            ToolImplementation::Rust(handler),
        )
    }

    fn repo_root(&self) -> Option<PathBuf> {
        let guard = self.state.read().unwrap_or_else(|e| e.into_inner());
        guard.repo_root.clone()
    }

    /// Atomically reload `.droska/wizards/*.md` definitions under `root`, replacing previously reloaded wizard tools.
    pub fn reload_wizards(&self, root: &Path) -> Result<usize, ToolError> {
        let repo_root = resolve_repo_root(root);
        let wizards_dir = repo_root.join(WIZARDS_DIR_NAME);
        let loaded = load_wizard_tools_from_dir(&wizards_dir)?;
        let loaded_count = loaded.len();

        let mut guard = self.state.write().unwrap_or_else(|e| e.into_inner());
        let mut next_tools: BTreeMap<String, RegisteredTool> = guard
            .tools
            .iter()
            .filter(|(name, _)| !guard.dynamic_wizards.contains(*name))
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();

        for wizard in &loaded {
            if next_tools.contains_key(&wizard.name) {
                return Err(ToolError {
                    code: ToolErrorCode::Conflict,
                    message: format!(
                        "dynamic wizard tool '{}' conflicts with existing built-in tool",
                        wizard.name
                    ),
                });
            }
        }

        let mut next_dynamic = BTreeSet::new();
        let mut pending: Vec<LoadedWizardTool> = loaded;
        while !pending.is_empty() {
            let mut remaining = Vec::new();
            let mut progressed = false;

            for wizard in pending {
                if wizard
                    .allowed_tools
                    .iter()
                    .all(|tool| next_tools.contains_key(tool))
                {
                    let name = wizard.name;
                    register_wizard_in_map(
                        &mut next_tools,
                        wizard.backend,
                        name.clone(),
                        wizard.description,
                        wizard.parameters,
                        wizard.allowed_tools,
                        wizard.instructions,
                    )?;
                    next_dynamic.insert(name);
                    progressed = true;
                } else {
                    remaining.push(wizard);
                }
            }

            if !progressed {
                let first = &remaining[0];
                let missing = first
                    .allowed_tools
                    .iter()
                    .find(|tool| !next_tools.contains_key(*tool))
                    .map(String::as_str)
                    .unwrap_or("unknown");
                return Err(ToolError {
                    code: ToolErrorCode::NotFound,
                    message: format!(
                        "unknown tool '{}' in allowed_tools for wizard '{}'",
                        missing, first.name
                    ),
                });
            }

            pending = remaining;
        }

        guard.tools = next_tools;
        guard.dynamic_wizards = next_dynamic;
        guard.repo_root = Some(repo_root);
        Ok(loaded_count)
    }

    /// Load and validate `<repo_root>/.droska.yml` tool visibility allowlist and optional `review_gate`.
    pub fn reload_repo_config(&self, root: &Path) -> Result<(), ToolError> {
        let cfg = repo_config::load_repo_config(root)?;
        let mut guard = self.state.write().unwrap_or_else(|e| e.into_inner());
        let Some(cfg) = cfg else {
            guard.visible_tools = None;
            return Ok(());
        };
        if let Some(gate) = &cfg.review_gate {
            let Some(reg_tool) = guard.tools.get(&gate.tool) else {
                return Err(ToolError {
                    code: ToolErrorCode::InvalidInput,
                    message: format!(
                        "unknown tool '{}' in `review_gate` of {}",
                        gate.tool,
                        repo_config::DROSKA_CONFIG_FILE_NAME
                    ),
                });
            };
            if reg_tool.descriptor.name == "bash"
                || reg_tool.descriptor.backend != ToolBackendKind::Rust
                || !reg_tool.descriptor.is_read_only()
            {
                return Err(ToolError {
                    code: ToolErrorCode::InvalidInput,
                    message: format!(
                        "`review_gate.tool` '{}' must be a read-only native Rust tool (not bash, write, or wizard)",
                        gate.tool
                    ),
                });
            }
        }
        let Some(entries) = cfg.tools else {
            guard.visible_tools = None;
            return Ok(());
        };
        let mut allow = BTreeSet::new();
        for entry in entries {
            let known_tool = guard.tools.contains_key(&entry);
            let known_builtin_ns = repo_config::BUILTIN_NAMESPACES.contains(&entry.as_str());
            let known_tool_ns = guard
                .tools
                .values()
                .any(|t| t.descriptor.namespace.as_deref() == Some(entry.as_str()));
            if !known_tool && !known_builtin_ns && !known_tool_ns {
                return Err(ToolError {
                    code: ToolErrorCode::InvalidInput,
                    message: format!(
                        "unknown tool or namespace '{entry}' in {}",
                        repo_config::DROSKA_CONFIG_FILE_NAME
                    ),
                });
            }
            allow.insert(entry);
        }
        guard.visible_tools = Some(allow);
        Ok(())
    }

    pub fn wizard_spec(&self, name: &str) -> Option<WizardToolSpec> {
        let guard = self.state.read().unwrap_or_else(|e| e.into_inner());
        guard.tools.get(name).and_then(|t| match &t.implementation {
            ToolImplementation::SingleShotWizard(spec)
            | ToolImplementation::MultiShotWizard(spec) => Some(spec.clone()),
            ToolImplementation::Rust(_) => None,
        })
    }

    pub fn descriptor(&self, name: &str) -> Option<ToolDescriptor> {
        let guard = self.state.read().unwrap_or_else(|e| e.into_inner());
        guard.tools.get(name).map(|t| t.descriptor.clone())
    }

    pub fn all_descriptors(&self) -> Vec<ToolDescriptor> {
        let guard = self.state.read().unwrap_or_else(|e| e.into_inner());
        guard.tools.values().map(|t| t.descriptor.clone()).collect()
    }

    pub fn descriptors(&self) -> Vec<ToolDescriptor> {
        let guard = self.state.read().unwrap_or_else(|e| e.into_inner());
        guard
            .tools
            .iter()
            .filter(|(name, t)| guard.is_visible(name, &t.descriptor))
            .map(|(_, t)| t.descriptor.clone())
            .collect()
    }

    pub fn descriptors_for_role(&self, role: Role) -> Vec<ToolDescriptor> {
        let guard = self.state.read().unwrap_or_else(|e| e.into_inner());
        guard
            .tools
            .iter()
            .filter(|(name, t)| {
                guard.is_visible(name, &t.descriptor)
                    && is_allowed_descriptor(role, &t.descriptor)
            })
            .map(|(_, t)| t.descriptor.clone())
            .collect()
    }

    pub fn read_only_descriptors(&self) -> Vec<ToolDescriptor> {
        let guard = self.state.read().unwrap_or_else(|e| e.into_inner());
        guard
            .tools
            .iter()
            .filter(|(name, t)| {
                guard.is_visible(name, &t.descriptor) && t.descriptor.is_read_only()
            })
            .map(|(_, t)| t.descriptor.clone())
            .collect()
    }

    /// Enforce tag-driven capability gating for `role` and `tool_name`.
    pub fn is_allowed(&self, role: Role, tool_name: &str) -> bool {
        let guard = self.state.read().unwrap_or_else(|e| e.into_inner());
        let Some(registered) = guard.tools.get(tool_name) else {
            return false;
        };
        is_allowed_descriptor(role, &registered.descriptor)
    }

    /// Invoke a registered tool by name using a JSON argument payload.
    pub fn invoke_json(
        &self,
        role: Role,
        tool_name: &str,
        args: serde_json::Value,
    ) -> Result<serde_json::Value, ToolError> {
        self.invoke_json_in(role, tool_name, args, None)
    }

    /// Invoke a registered tool by name using a JSON payload and optional working directory override.
    pub fn invoke_json_in(
        &self,
        role: Role,
        tool_name: &str,
        args: serde_json::Value,
        cwd: Option<&Path>,
    ) -> Result<serde_json::Value, ToolError> {
        self.invoke_json_with_effective_role(role, false, tool_name, args, cwd, None)
    }

    /// Invoke a registered tool by name while streaming wizard progress events to `on_event`.
    pub fn invoke_json_in_with_progress(
        &self,
        role: Role,
        tool_name: &str,
        args: serde_json::Value,
        cwd: Option<&Path>,
        on_event: &mut dyn FnMut(WizardProgressEvent),
    ) -> Result<serde_json::Value, ToolError> {
        self.invoke_json_with_effective_role(role, false, tool_name, args, cwd, Some(on_event))
    }

    fn invoke_json_with_effective_role(
        &self,
        effective_role: Role,
        bypass_role_gate: bool,
        tool_name: &str,
        args: serde_json::Value,
        cwd: Option<&Path>,
        on_event: Option<&mut dyn FnMut(WizardProgressEvent)>,
    ) -> Result<serde_json::Value, ToolError> {
        let registered = {
            let guard = self.state.read().unwrap_or_else(|e| e.into_inner());
            guard
                .tools
                .get(tool_name)
                .cloned()
                .ok_or_else(|| ToolError {
                    code: ToolErrorCode::NotFound,
                    message: format!("unknown tool: {tool_name}"),
                })?
        };

        if !bypass_role_gate && !is_allowed_descriptor(effective_role, &registered.descriptor) {
            let message = if registered.descriptor.is_write() {
                format!(
                    "role {effective_role:?} is not permitted to invoke write tool '{tool_name}' (requires write mode / ticket)"
                )
            } else {
                format!("role {effective_role:?} is not permitted to invoke tool '{tool_name}'")
            };
            return Err(ToolError {
                code: ToolErrorCode::PermissionDenied,
                message,
            });
        }

        match &registered.implementation {
            ToolImplementation::Rust(handler) => handler(
                RustToolContext {
                    role: effective_role,
                    cwd,
                    registry: self,
                },
                args,
            ),
            ToolImplementation::SingleShotWizard(spec)
            | ToolImplementation::MultiShotWizard(spec) => {
                let executor = self.wizard.as_ref().ok_or_else(|| ToolError {
                    code: ToolErrorCode::InvalidData,
                    message: format!(
                        "tool '{tool_name}' is wizard-backed, but no WizardExecutor is configured"
                    ),
                })?;
                let storage_root = cwd.map(resolve_repo_root).or_else(|| self.repo_root());
                let capture = storage_root.as_deref().map(|root| {
                    (
                        wizard_examples::now_timestamp(),
                        std::time::Instant::now(),
                        wizard_examples::capture_pre_invocation(
                            root,
                            registered.descriptor.is_write(),
                        ),
                    )
                });
                let req = WizardToolRequest {
                    descriptor: &registered.descriptor,
                    instructions: &spec.instructions,
                    args: &args,
                    role: effective_role,
                    cwd,
                    registry: self,
                };
                let result = match on_event {
                    Some(cb) => executor.execute_wizard_tool_with_progress(&req, cb),
                    None => executor.execute_wizard_tool(&req),
                };
                if let (Some(root), Some((started_at, started_instant, pre_snapshot))) =
                    (storage_root.as_deref(), capture)
                {
                    let duration_ms = started_instant.elapsed().as_millis() as u64;
                    let finished_at = wizard_examples::now_timestamp();
                    let workspace_diff =
                        wizard_examples::compute_workspace_diff(root, &pre_snapshot);
                    if let Err(err) = wizard_examples::record_wizard_example(
                        wizard_examples::RecordWizardExampleInput {
                            repo_root: root,
                            descriptor: &registered.descriptor,
                            instructions: &spec.instructions,
                            role: effective_role,
                            cwd,
                            git_head: pre_snapshot.git_head,
                            started_at,
                            finished_at,
                            duration_ms,
                            args: &args,
                            result: result.as_ref(),
                            workspace_diff,
                        },
                    ) {
                        eprintln!(
                            "[wizard_examples] failed to record '{}' in {}: {}",
                            registered.descriptor.name,
                            root.display(),
                            err.message
                        );
                    }
                }
                result
            }
        }
    }

    /// Invoke an explicitly allowed subtool on behalf of a MultiShotWizard tool execution.
    pub fn invoke_allowed_subtool(
        &self,
        parent_tool_name: &str,
        subtool_name: &str,
        args: serde_json::Value,
        cwd: Option<&Path>,
    ) -> Result<serde_json::Value, ToolError> {
        {
            let guard = self.state.read().unwrap_or_else(|e| e.into_inner());
            let parent = guard.tools.get(parent_tool_name).ok_or_else(|| ToolError {
                code: ToolErrorCode::NotFound,
                message: format!("unknown tool: {parent_tool_name}"),
            })?;
            if subtool_name == parent_tool_name {
                return Err(ToolError {
                    code: ToolErrorCode::PermissionDenied,
                    message: format!(
                        "tool '{parent_tool_name}' cannot recursively invoke itself"
                    ),
                });
            }
            if !parent
                .descriptor
                .allowed_tools
                .iter()
                .any(|t| t == subtool_name)
            {
                return Err(ToolError {
                    code: ToolErrorCode::PermissionDenied,
                    message: format!(
                        "tool '{subtool_name}' is not in allowed_tools for '{parent_tool_name}'"
                    ),
                });
            }
        }
        self.invoke_json_with_effective_role(
            Role::ToolExecutor,
            true,
            subtool_name,
            args,
            cwd,
            None,
        )
    }

    /// Invoke a strongly-typed [`ToolCall`] through the canonical registry path.
    pub fn invoke(&self, role: Role, call: &ToolCall) -> Result<ToolOutput, ToolError> {
        self.invoke_in(role, call, None)
    }

    /// Invoke a strongly-typed [`ToolCall`] with an optional working directory override.
    pub fn invoke_in(
        &self,
        role: Role,
        call: &ToolCall,
        cwd: Option<&Path>,
    ) -> Result<ToolOutput, ToolError> {
        let name = call.name();
        let mut serialized = serde_json::to_value(call).map_err(|err| ToolError {
            code: ToolErrorCode::InvalidInput,
            message: format!("failed to serialize tool call: {err}"),
        })?;
        let args = serialized
            .as_object_mut()
            .and_then(|obj| obj.remove("args"))
            .unwrap_or(serde_json::Value::Null);

        let result_value = self.invoke_json_in(role, name, args, cwd)?;
        serde_json::from_value(serde_json::json!({
            "tool": name,
            "result": result_value,
        }))
        .map_err(|err| ToolError {
            code: ToolErrorCode::IoError,
            message: format!("failed to decode output for tool '{name}': {err}"),
        })
    }

    fn register_builtins(&mut self) -> Result<(), ToolError> {
        self.register_rust(
            "list_dir",
            "List immediate entries in a directory without modifying files.",
            serde_json::json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "Directory path to list." },
                    "show_hidden": { "type": "boolean", "default": false, "description": "Include dotfiles." }
                },
                "required": ["path"]
            }),
            vec![ToolTag::Read],
            typed_ctx_handler(|ctx, mut args: ListDirArgs| {
                args.path = resolve_arg_in_cwd(&args.path, ctx.cwd)?;
                list_dir::list_dir(&args)
            }),
        )?;

        self.register_rust(
            "read_file",
            "Read a UTF-8 text file or line range without modifying files.",
            serde_json::json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "File path to read." },
                    "start_line": { "type": ["integer", "null"], "minimum": 1 },
                    "end_line": { "type": ["integer", "null"], "minimum": 1 }
                },
                "required": ["path"]
            }),
            vec![ToolTag::Read],
            typed_ctx_handler(|ctx, mut args: ReadFileArgs| {
                args.path = resolve_arg_in_cwd(&args.path, ctx.cwd)?;
                read_file::read_file(&args)
            }),
        )?;

        let grep_schema = serde_json::json!({
            "type": "object",
            "properties": {
                "pattern": { "type": "string", "description": "Regex or fixed substring pattern to search for." },
                "path": { "type": "string", "description": "Target file or directory path." },
                "case_insensitive": { "type": "boolean", "description": "Perform case-insensitive matching." },
                "fixed_strings": { "type": "boolean", "description": "Treat pattern as a literal substring instead of regex." },
                "show_hidden": { "type": "boolean", "description": "Include dotfiles and hidden directories (still skips .git)." },
                "max_matches": { "type": ["integer", "null"], "minimum": 1, "description": "Maximum matches to return per page (capped at 500)." },
                "offset": { "type": "integer", "minimum": 0, "description": "0-based match offset for pagination (pass next_offset from a truncated result)." },
                "max_output_bytes": { "type": ["integer", "null"], "minimum": 1, "description": "Maximum byte budget for returned matches on this page." }
            },
            "required": ["pattern", "path"]
        });

        self.register_rust(
            "grep",
            "Search for a pattern in a file or immediate files in a directory (non-recursive, paginated).",
            grep_schema.clone(),
            vec![ToolTag::Read],
            typed_ctx_handler(|ctx, mut args: GrepArgs| {
                args.path = resolve_arg_in_cwd(&args.path, ctx.cwd)?;
                grep::grep(&args)
            }),
        )?;

        self.register_rust(
            "recursive_grep",
            "Search for a pattern recursively across files in subdirectories (skips .git, target/, and .gitignore entries; paginated).",
            grep_schema,
            vec![ToolTag::Read],
            typed_ctx_handler(|ctx, mut args: GrepArgs| {
                args.path = resolve_arg_in_cwd(&args.path, ctx.cwd)?;
                grep::recursive_grep(&args)
            }),
        )?;

        self.register_rust(
            "find_files",
            "Recursively discover files under a directory (respects .gitignore, skips .git and target/; paginated).",
            serde_json::json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "Directory path to search." },
                    "pattern": { "type": ["string", "null"], "description": "Optional case-insensitive substring filter on relative file paths." },
                    "max_results": { "type": ["integer", "null"], "minimum": 1, "description": "Maximum number of file paths to return (default 200)." }
                },
                "required": ["path"]
            }),
            vec![ToolTag::Read],
            typed_ctx_handler(|ctx, mut args: FindFilesArgs| {
                args.path = resolve_arg_in_cwd(&args.path, ctx.cwd)?;
                find_files::find_files(&args)
            }),
        )?;

        self.register_rust(
            "droska__search_transcripts",
            "Search recorded agent conversation transcripts in .droska/transcripts/ by text query and optional Mikado goal/node, ticket, role, or outcome filters.",
            serde_json::json!({
                "type": "object",
                "properties": {
                    "root": { "type": "string", "description": "Repository root path." },
                    "query": { "type": ["string", "null"], "description": "Case-insensitive substring to search across messages, reasoning, tool calls, and errors." },
                    "mikado_goal_id": { "type": ["string", "null"], "description": "Filter by Mikado goal ID." },
                    "mikado_node_id": { "type": ["string", "null"], "description": "Filter by Mikado node ID." },
                    "ticket_id": { "type": ["string", "null"], "description": "Filter by ticket ID." },
                    "role": { "type": ["string", "null"], "enum": ["human", "requester", "tool_executor", "verifier", null], "description": "Filter by agent role." },
                    "outcome": { "type": ["string", "null"], "enum": ["succeeded", "failed", null], "description": "Filter by transcript outcome." },
                    "max_results": { "type": ["integer", "null"], "minimum": 1, "description": "Maximum number of hits to return (default 20)." }
                },
                "required": ["root"]
            }),
            vec![ToolTag::Read],
            typed_ctx_handler(|ctx, mut args: SearchTranscriptsArgs| {
                args.root = resolve_arg_in_cwd(&args.root, ctx.cwd)?;
                transcript::search_transcripts(&args)
            }),
        )?;

        self.register_rust(
            "droska__get_transcript",
            "Fetch a recorded agent conversation transcript by ID from .droska/transcripts/ (with optional message pagination).",
            serde_json::json!({
                "type": "object",
                "properties": {
                    "root": { "type": "string", "description": "Repository root path." },
                    "transcript_id": { "type": "string", "description": "Transcript ID returned by droska__search_transcripts." },
                    "message_start": { "type": ["integer", "null"], "minimum": 0, "description": "0-based starting message index." },
                    "max_messages": { "type": ["integer", "null"], "minimum": 1, "description": "Maximum number of messages to return." }
                },
                "required": ["root", "transcript_id"]
            }),
            vec![ToolTag::Read],
            typed_ctx_handler(|ctx, mut args: GetTranscriptArgs| {
                args.root = resolve_arg_in_cwd(&args.root, ctx.cwd)?;
                transcript::get_transcript(&args)
            }),
        )?;

        self.register_rust(
            "droska__list_wizard_examples",
            "Inspect the .droska/wizard_examples/ index, per-wizard promotion catalog (observed input/output fields, command templates, subtool patterns, error modes, side effects, equivalence buckets), and optionally diverse representative examples.",
            serde_json::json!({
                "type": "object",
                "properties": {
                    "root": { "type": "string", "description": "Repository root path." },
                    "wizard_name": { "type": ["string", "null"], "description": "Optional wizard tool name to return its catalog and representative examples." },
                    "spec_hash": { "type": ["string", "null"], "description": "Optional 16-hex-char spec hash filter." },
                    "outcome": { "type": ["string", "null"], "enum": ["succeeded", "non_zero_exit", "error", null], "description": "Optional outcome filter." },
                    "only_latest_spec": { "type": "boolean", "default": false, "description": "Restrict selected examples to the latest recorded spec hash." },
                    "include_examples": { "type": "boolean", "default": false, "description": "When true with wizard_name, also return diverse representative WizardExample records." },
                    "max_examples": { "type": ["integer", "null"], "minimum": 1, "maximum": 50, "description": "Maximum number of representative examples to return (default 10)." }
                },
                "required": ["root"]
            }),
            vec![ToolTag::Read],
            typed_ctx_handler(|ctx, mut args: ListWizardExamplesArgs| {
                args.root = resolve_arg_in_cwd(&args.root, ctx.cwd)?;
                wizard_examples::list_wizard_examples(&args)
            }),
        )?;

        self.register_rust(
            "droska__get_wizard_example",
            "Fetch a single recorded wizard invocation example and its matching specification snapshot from .droska/wizard_examples/.",
            serde_json::json!({
                "type": "object",
                "properties": {
                    "root": { "type": "string", "description": "Repository root path." },
                    "wizard_name": { "type": "string", "description": "ASCII snake_case wizard tool name." },
                    "example_id": { "type": "string", "description": "Example ID returned by droska__list_wizard_examples." }
                },
                "required": ["root", "wizard_name", "example_id"]
            }),
            vec![ToolTag::Read],
            typed_ctx_handler(|ctx, mut args: GetWizardExampleArgs| {
                args.root = resolve_arg_in_cwd(&args.root, ctx.cwd)?;
                wizard_examples::get_wizard_example(&args)
            }),
        )?;

        self.register_rust(
            "git__log",
            "Inspect recent git commit history (read-only).",
            serde_json::json!({
                "type": "object",
                "properties": {
                    "root": { "type": "string", "description": "Repository root path." },
                    "max_count": { "type": ["integer", "null"], "minimum": 1, "maximum": 200, "description": "Maximum number of commits to return (default 20)." },
                    "path": { "type": ["string", "null"], "description": "Optional relative path filter." }
                },
                "required": ["root"]
            }),
            vec![ToolTag::Read],
            typed_ctx_handler(|ctx, mut args: GitLogArgs| {
                args.root = resolve_arg_in_cwd(&args.root, ctx.cwd)?;
                git_read::git_log(&args)
            }),
        )?;

        self.register_rust(
            "git__diff",
            "Inspect git diff between two refs or the working tree (read-only, byte-truncated).",
            serde_json::json!({
                "type": "object",
                "properties": {
                    "root": { "type": "string", "description": "Repository root path." },
                    "from_ref": { "type": ["string", "null"], "description": "Optional base ref or commit SHA." },
                    "to_ref": { "type": ["string", "null"], "description": "Optional target ref or commit SHA." },
                    "path": { "type": ["string", "null"], "description": "Optional relative path filter." },
                    "max_bytes": { "type": ["integer", "null"], "minimum": 256, "description": "Maximum diff bytes to return (default 65536)." }
                },
                "required": ["root"]
            }),
            vec![ToolTag::Read],
            typed_ctx_handler(|ctx, mut args: GitDiffArgs| {
                args.root = resolve_arg_in_cwd(&args.root, ctx.cwd)?;
                git_read::git_diff(&args)
            }),
        )?;

        self.register_rust(
            "edit_file",
            "Perform exact text replacement in an existing UTF-8 file (write mode / ticket execution only).",
            serde_json::json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "Path to the file to edit." },
                    "old_text": { "type": "string", "description": "Exact text to replace (must be unique unless replace_all is true)." },
                    "new_text": { "type": "string", "description": "Replacement text." },
                    "replace_all": { "type": "boolean", "description": "Replace all occurrences instead of requiring a unique match." }
                },
                "required": ["path", "old_text", "new_text"]
            }),
            vec![ToolTag::Read, ToolTag::Write],
            typed_ctx_handler(|ctx, args: EditFileArgs| file_edit::edit_file_in(&args, ctx.role, ctx.cwd)),
        )?;

        self.register_rust(
            "write_file",
            "Create or overwrite a UTF-8 text file, creating parent directories if needed (write mode / ticket execution only).",
            serde_json::json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "Path to the file to write." },
                    "content": { "type": "string", "description": "Full UTF-8 content to write." }
                },
                "required": ["path", "content"]
            }),
            vec![ToolTag::Read, ToolTag::Write],
            typed_ctx_handler(|ctx, args: WriteFileArgs| file_edit::write_file_in(&args, ctx.role, ctx.cwd)),
        )?;

        self.register_rust(
            "rust__diagnostics",
            "Run `cargo check --message-format=json` and return structured Rust compiler errors and warnings (read-only).",
            serde_json::json!({
                "type": "object",
                "properties": {
                    "root": { "type": "string", "description": "Cargo workspace or crate root path." },
                    "package": { "type": ["string", "null"], "description": "Optional Cargo package name (`-p`)." },
                    "all_targets": { "type": "boolean", "description": "Check all targets (tests, benches, examples)." },
                    "max_diagnostics": { "type": ["integer", "null"], "minimum": 1, "description": "Maximum number of diagnostics to return (default 50)." }
                },
                "required": ["root"]
            }),
            vec![ToolTag::Read],
            typed_ctx_handler(|ctx, mut args: RustDiagnosticsArgs| {
                args.root = resolve_arg_in_cwd(&args.root, ctx.cwd)?;
                rust_lsp::rust_diagnostics(&args)
            }),
        )?;

        self.register_rust(
            "python__run_doctests",
            "Run Python doctests in a .py file (read-only, no __pycache__ created). Pass a repo-relative path like 'solution.py'.",
            serde_json::json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "Path to the Python file (e.g. 'solution.py')." },
                    "verbose": { "type": "boolean", "default": false, "description": "Include per-example verbose doctest output." }
                },
                "required": ["path"]
            }),
            vec![ToolTag::Read],
            typed_ctx_handler(|ctx, mut args: PythonRunDoctestsArgs| {
                args.path = resolve_arg_in_cwd(&args.path, ctx.cwd)?;
                python_doctest::run_doctests(&args)
            }),
        )?;

        self.register_rust(
            "rust__find_references",
            "Find all semantic references to the Rust symbol at (file, line, col) using rust-analyzer LSP (read-only).",
            serde_json::json!({
                "type": "object",
                "properties": {
                    "root": { "type": "string", "description": "Cargo workspace root path." },
                    "file": { "type": "string", "description": "Path to the Rust source file." },
                    "line": { "type": "integer", "minimum": 1, "description": "1-based line number of the symbol." },
                    "col": { "type": "integer", "minimum": 1, "description": "1-based column number of the symbol." },
                    "include_declaration": { "type": "boolean", "default": true, "description": "Include the symbol's declaration in the results (default true)." }
                },
                "required": ["root", "file", "line", "col"]
            }),
            vec![ToolTag::Read],
            typed_ctx_handler(|ctx, mut args: RustFindReferencesArgs| {
                let root = resolve_path_in_cwd(&args.root, ctx.cwd)?;
                args.root = root.to_string_lossy().into_owned();
                args.file = resolve_arg_in_cwd(&args.file, Some(&root))?;
                rust_lsp::rust_find_references(&args)
            }),
        )?;

        self.register_rust(
            "rust__rename_symbol",
            "Semantically rename a Rust symbol across the workspace at (file, line, col) using rust-analyzer LSP (write mode / ticket execution only).",
            serde_json::json!({
                "type": "object",
                "properties": {
                    "root": { "type": "string", "description": "Cargo workspace root path." },
                    "file": { "type": "string", "description": "Path to the Rust source file." },
                    "line": { "type": "integer", "minimum": 1, "description": "1-based line number of the symbol." },
                    "col": { "type": "integer", "minimum": 1, "description": "1-based column number of the symbol." },
                    "new_name": { "type": "string", "description": "New identifier name for the symbol." }
                },
                "required": ["root", "file", "line", "col", "new_name"]
            }),
            vec![ToolTag::Read, ToolTag::Write],
            typed_ctx_handler(|ctx, mut args: RustRenameSymbolArgs| {
                let root = resolve_path_in_cwd(&args.root, ctx.cwd)?;
                args.root = root.to_string_lossy().into_owned();
                args.file = resolve_arg_in_cwd(&args.file, Some(&root))?;
                rust_lsp::rust_rename_symbol_in(&args, ctx.role, ctx.cwd)
            }),
        )?;

        self.register_rust(
            "bash",
            "Execute a shell command in the workspace (write mode / ticket execution only).",
            serde_json::json!({
                "type": "object",
                "properties": {
                    "command": { "type": "string", "description": "Shell command to execute." },
                    "cwd": { "type": "string", "description": "Working directory for the command." },
                    "timeout_ms": { "type": "integer", "minimum": 1, "description": "Execution timeout in milliseconds." }
                },
                "required": ["command", "cwd", "timeout_ms"]
            }),
            vec![ToolTag::Read, ToolTag::Write],
            typed_ctx_handler(|ctx, mut args: BashArgs| {
                args.cwd = resolve_arg_in_cwd(&args.cwd, ctx.cwd)?;
                bash::run_bash(&args)
            }),
        )?;

        self.register_single_shot_wizard(
            "touch_file",
            "Create an empty file at the specified path (or update its timestamp if it already exists).",
            serde_json::json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "Path to the file to create." }
                },
                "required": ["path"]
            }),
            vec!["bash".to_owned()],
            "Create an empty file at the requested `path` (e.g. `touch -- <path>`). Do not modify, delete, or create any other files.",
        )?;

        self.register_single_shot_wizard(
            "delete_lines",
            "Delete an inclusive 1-based line range from an existing file.",
            serde_json::json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "Path to the existing file." },
                    "start_line": { "type": "integer", "minimum": 1, "description": "1-based first line number to delete (inclusive)." },
                    "end_line": { "type": "integer", "minimum": 1, "description": "1-based last line number to delete (inclusive)." }
                },
                "required": ["path", "start_line", "end_line"]
            }),
            vec!["bash".to_owned()],
            "Verify `path` is an existing regular file and `start_line <= end_line` (1-based, inclusive), then delete lines `start_line` through `end_line` inclusive from that file (e.g. `test -f <path> && sed -i '<start_line>,<end_line>d' -- <path>`). Do not modify, create, or delete any other files.",
        )?;

        self.register_multi_shot_wizard(
            "python__rename_identifier",
            "Semantically rename a Python identifier at (file, line, col) by exact reference/binding across its lexical scope (and importing modules for module-level symbols), keeping unrelated variables with the same name untouched (write mode / ticket execution only).",
            serde_json::json!({
                "type": "object",
                "properties": {
                    "root": {
                        "type": "string",
                        "description": "Workspace or Python project root path."
                    },
                    "file": {
                        "type": "string",
                        "description": "Path to the Python source file containing the identifier (absolute or relative to root)."
                    },
                    "line": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "1-based line number of the identifier to rename."
                    },
                    "col": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "1-based column number of the identifier to rename."
                    },
                    "new_name": {
                        "type": "string",
                        "description": "New valid Python identifier name."
                    }
                },
                "required": ["root", "file", "line", "col", "new_name"]
            }),
            vec![
                "read_file".to_owned(),
                "edit_file".to_owned(),
                "grep".to_owned(),
                "recursive_grep".to_owned(),
                "find_files".to_owned(),
                "bash".to_owned(),
            ],
            "Rename ONLY the exact Python identifier binding referenced at (`file`, `line`, `col`) under `root` to `new_name`, keeping every other variable, parameter, attribute, or symbol with the same name untouched:\n\
             1. Resolve `file` relative to `root` if not absolute. Validate that `new_name` is a valid Python identifier (`new_name.isidentifier()` and not a Python keyword). Inspect (`file`, `line`, `col`) (1-based line and column) and confirm the token under that position is a Python identifier (`old_name`)—not whitespace, punctuation, keyword, comment, or string literal. If invalid, abort without modifying any files and explain why. If `old_name == new_name`, make no edits and report no-op.\n\
             2. Use `python3 -B` via `bash` with Python's `ast`, `symtable`, and `tokenize` modules (always pass `-B` so no `__pycache__` or `.pyc` files are created) to resolve the exact lexical binding and defining scope of the occurrence at (`file`, `line`, `col`), and collect the exact `(line, col_start, col_end)` spans of ONLY references bound to that same definition:\n\
                - Local / parameter / comprehension / `except ... as` / walrus `:=` / `match` pattern variable: rename the defining binding and all bound reads/writes within that defining scope plus any nested scopes that capture it as a free/`nonlocal` variable, stopping at any inner scope that re-binds or shadows `old_name`. For a non-positional-only function parameter, also rename keyword-argument names ONLY at statically verifiable call sites to that exact function.\n\
                - Closure (`nonlocal` / free variable): resolve upward to the defining enclosing scope and rename that binding, any `nonlocal` declarations for it, and all references bound to that same cell.\n\
                - Module-level (`global`) variable, function, or class: rename module-level definitions/references and matching `global <old_name>` declarations in the defining module, then locate workspace `.py`/`.pyi` files under `root` (skipping `.git`, `.droska`, `__pycache__`, `.venv`, `venv`, `node_modules`) using `recursive_grep`/`find_files` and inspect their ASTs to rename ONLY verified cross-module references: unaliased `from <mod> import <old_name>` (both the import clause and non-shadowed local references bound to it), aliased `from <mod> import <old_name> as <alias>` (rename ONLY `<old_name>` in the import clause and keep `<alias>` untouched), `import <mod> [as m]` attribute accesses `<mod>.<old_name>` / `m.<old_name>` on receivers bound to that module, resolved relative imports, and `__all__` string entries if the module explicitly exports `old_name`.\n\
                - Import alias (`import x as alias` or `from m import x as alias` when cursor is on `alias`): rename ONLY the local alias binding and references bound to it in the current scope/file, never the original symbol.\n\
                - Class attribute or method (`self.attr`, `cls.attr`, `Class.attr`, or `def method`): rename ONLY references to that class's attribute/method binding (including `super()` and subclass overrides of that class), never unrelated objects or bare variables.\n\
             3. Strictly do NOT rename: other variables/parameters/functions/classes/comprehensions sharing the same name in different scopes, inner scopes that shadow `old_name`, unrelated attributes (`other.old_name`) or bare variables when renaming an attribute, keyword arguments to unrelated functions, dictionary keys, comments, or string literals (DO rename bound identifier references inside f-string `{...}` interpolation expressions).\n\
             4. Before editing, check every affected scope for name collisions or accidental shadowing with `new_name`; if an unsafe collision exists, abort without editing and report the conflict.\n\
             5. Apply minimal, exact span-based edits (via `edit_file` or a verified `python3 -B` script applying exact reverse-ordered `(line, col)` token-span replacements—NEVER blind `sed`, regex, or global text replace), preserving formatting, comments, and line endings.\n\
             6. Verify every modified file parses cleanly with `python3 -B -c \"import ast, pathlib; ...\"` (never `py_compile`, which writes `__pycache__`) and confirm unrelated same-named identifiers remained unchanged.\n\
             7. Return a concise objective summary stating the resolved binding/scope (`old_name` -> `new_name`), modified files with line numbers and edit counts, any same-named variables intentionally left untouched, and syntax verification status.",
        )?;

        self.register_multi_shot_wizard(
            "droska__promote_wizard_to_native",
            "Convert an existing Markdown wizard tool (.droska/wizards/<wizard_name>.md) into a native compiled Rust tool in droska-protocol and droska-tools, register it in ToolRegistry, add unit tests, and remove the wizard Markdown file.",
            serde_json::json!({
                "type": "object",
                "properties": {
                    "wizard_name": {
                        "type": "string",
                        "description": "ASCII snake_case name of the wizard tool to promote to a native Rust tool."
                    },
                    "repo_root": {
                        "type": "string",
                        "description": "Repository root path containing Cargo.toml, crates/, and .droska/wizards/."
                    }
                },
                "required": ["wizard_name", "repo_root"]
            }),
            vec![
                "read_file".to_owned(),
                "edit_file".to_owned(),
                "write_file".to_owned(),
                "grep".to_owned(),
                "recursive_grep".to_owned(),
                "find_files".to_owned(),
                "droska__list_wizard_examples".to_owned(),
                "droska__get_wizard_example".to_owned(),
                "bash".to_owned(),
            ],
            "Promote the wizard tool `<wizard_name>` in `<repo_root>` to a native Rust tool:\n\
             1. Read `<repo_root>/.droska/wizards/<wizard_name>.md` (or inspect `crates/droska-tools/src/registry.rs` if it is a built-in wizard) to extract its exact `name`, `description`, `parameters` JSON schema, `allowed_tools` / read-vs-write tags, and behavioral instructions.\n\
             2. Call `droska__list_wizard_examples` with `root: <repo_root>`, `wizard_name: <wizard_name>`, and `include_examples: true` (and `droska__get_wizard_example` as needed) to inspect recorded invocations, observed input/output fields, command templates/subtool sequences, error modes, and workspace diffs.\n\
             3. Add typed `*Args` and `*Output` structs plus `ToolCall` and `ToolOutput` variants to `crates/droska-protocol/src/lib.rs` (matching the existing JSON schema and observed payloads, deriving `Debug, Clone, PartialEq, Eq, Serialize, Deserialize`).\n\
             4. Implement the deterministic native Rust handler in `crates/droska-tools/src/<wizard_name>.rs` handling all observed behaviors and error modes with unit tests derived from the recorded examples, and declare `mod <wizard_name>;` in `crates/droska-tools/src/lib.rs`.\n\
             5. Register the native tool via `self.register_rust(...)` in `crates/droska-tools/src/registry.rs` with the matching schema and `ToolTag`s.\n\
             6. Remove `<repo_root>/.droska/wizards/<wizard_name>.md` (or the built-in wizard registration) so there is no duplicate tool name.\n\
             7. Run `cargo test --workspace` via `bash` and verify all tests pass with zero warnings.",
        )?;

        let creator_schema = |allowed_desc: &str| {
            serde_json::json!({
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "ASCII snake_case identifier for the new tool."
                    },
                    "description": {
                        "type": "string",
                        "description": "Description of what the tool does."
                    },
                    "parameters": {
                        "type": "object",
                        "description": "JSON Schema object defining the tool's input arguments."
                    },
                    "allowed_tools": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": allowed_desc
                    },
                    "instructions": {
                        "type": "string",
                        "description": "Prompt instructions telling the tool how to carry out its task."
                    }
                },
                "required": ["name", "description", "parameters", "allowed_tools", "instructions"]
            })
        };

        self.register_rust(
            "droska__create_single_shot_wizard_tool",
            "Create a new single-shot Wizard tool (executes strictly one command) as Markdown with YAML frontmatter under .droska/wizards/<name>.md and immediately reload the tool registry (no compilation).",
            creator_schema("Existing registered tools (e.g. [\"bash\"]) that the single-shot Wizard is allowed to invoke."),
            vec![ToolTag::Read, ToolTag::Write],
            typed_ctx_handler(|ctx, args: CreateWizardToolArgs| {
                create_wizard_tool::create_single_shot_wizard_tool(ctx, &args)
            }),
        )?;

        self.register_rust(
            "droska__create_multi_shot_wizard_tool",
            "Create a new multi-shot Wizard tool (allowed to inspect state and run multiple commands using only its declared allowed_tools) as Markdown with YAML frontmatter under .droska/wizards/<name>.md and immediately reload the tool registry (no compilation).",
            creator_schema("Existing registered tools (e.g. [\"list_dir\", \"read_file\", \"grep\", \"recursive_grep\", \"bash\"]) that the multi-shot Wizard is allowed to invoke."),
            vec![ToolTag::Read, ToolTag::Write],
            typed_ctx_handler(|ctx, args: CreateWizardToolArgs| {
                create_wizard_tool::create_multi_shot_wizard_tool(ctx, &args)
            }),
        )?;

        Ok(())
    }
}

fn typed_ctx_handler<A, R, F>(f: F) -> RustToolHandler
where
    A: DeserializeOwned + 'static,
    R: Serialize + 'static,
    F: Fn(RustToolContext<'_>, A) -> Result<R, ToolError> + Send + Sync + 'static,
{
    Arc::new(move |ctx, raw_args| {
        let args: A = serde_json::from_value(raw_args).map_err(|err| ToolError {
            code: ToolErrorCode::InvalidInput,
            message: format!("invalid tool arguments: {err}"),
        })?;
        let out = f(ctx, args)?;
        serde_json::to_value(out).map_err(|err| ToolError {
            code: ToolErrorCode::IoError,
            message: format!("failed to serialize tool output: {err}"),
        })
    })
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

    use droska_protocol::GrepOutput;

    use super::*;

    struct CountingWizard {
        calls: AtomicUsize,
    }

    impl WizardExecutor for CountingWizard {
        fn execute_wizard_tool(
            &self,
            req: &WizardToolRequest<'_>,
        ) -> Result<serde_json::Value, ToolError> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            Ok(serde_json::json!({
                "tool": req.descriptor.name,
                "instructions": req.instructions,
                "args": req.args,
                "role": req.role,
                "cwd": req.cwd.map(|p| p.to_string_lossy().into_owned()),
            }))
        }
    }

    static NEXT_ID: AtomicU64 = AtomicU64::new(0);

    #[test]
    fn read_only_and_write_tags_gate_rust_and_wizard_tools_automatically() {
        let wizard = Arc::new(CountingWizard {
            calls: AtomicUsize::new(0),
        });
        let mut reg = ToolRegistry::with_builtin_tools(Some(wizard.clone()));

        reg.register_rust(
            "custom_ro_rust",
            "Read-only Rust helper",
            serde_json::json!({"type": "object"}),
            vec![ToolTag::Read],
            Arc::new(|_, args| Ok(serde_json::json!({"kind": "ro_rust", "args": args}))),
        )
        .unwrap();

        reg.register_single_shot_wizard(
            "custom_ro_wizard",
            "Read-only Wizard helper",
            serde_json::json!({"type": "object"}),
            vec!["grep".to_owned()],
            "Inspect status without modifying files",
        )
        .unwrap();

        reg.register_rust(
            "custom_write_rust",
            "Write-mode Rust helper",
            serde_json::json!({"type": "object"}),
            vec![ToolTag::Read, ToolTag::Write],
            Arc::new(|_, _| Ok(serde_json::json!({"wrote": true}))),
        )
        .unwrap();

        reg.register_single_shot_wizard(
            "custom_write_wizard",
            "Write-mode Wizard helper",
            serde_json::json!({"type": "object"}),
            vec!["bash".to_owned()],
            "Edit a target file",
        )
        .unwrap();

        // Check capability inheritance and metadata derivation
        let ro_wiz = reg.descriptor("custom_ro_wizard").unwrap();
        assert_eq!(ro_wiz.backend, ToolBackendKind::SingleShotWizard);
        assert_eq!(ro_wiz.tags, vec![ToolTag::Read]);
        assert_eq!(ro_wiz.allowed_tools, vec!["grep"]);
        assert!(ro_wiz.is_read_only());
        assert!(!ro_wiz.requires_ticket);

        let wr_wiz = reg.descriptor("custom_write_wizard").unwrap();
        assert_eq!(wr_wiz.backend, ToolBackendKind::SingleShotWizard);
        assert_eq!(wr_wiz.tags, vec![ToolTag::Read, ToolTag::Write]);
        assert_eq!(wr_wiz.allowed_tools, vec!["bash"]);
        assert!(wr_wiz.is_write());
        assert!(wr_wiz.requires_ticket);

        let touch_desc = reg.descriptor("touch_file").unwrap();
        assert_eq!(touch_desc.backend, ToolBackendKind::SingleShotWizard);
        assert_eq!(touch_desc.tags, vec![ToolTag::Read, ToolTag::Write]);
        assert_eq!(touch_desc.allowed_tools, vec!["bash"]);
        assert!(touch_desc.is_write());
        assert!(touch_desc.requires_ticket);

        let delete_desc = reg.descriptor("delete_lines").unwrap();
        assert_eq!(delete_desc.backend, ToolBackendKind::SingleShotWizard);
        assert_eq!(delete_desc.tags, vec![ToolTag::Read, ToolTag::Write]);
        assert_eq!(delete_desc.allowed_tools, vec!["bash"]);
        assert!(delete_desc.is_write());
        assert!(delete_desc.requires_ticket);

        let create_single_desc = reg.descriptor("droska__create_single_shot_wizard_tool").unwrap();
        assert_eq!(create_single_desc.namespace.as_deref(), Some("droska"));
        assert_eq!(create_single_desc.backend, ToolBackendKind::Rust);
        assert_eq!(create_single_desc.tags, vec![ToolTag::Read, ToolTag::Write]);
        assert!(!create_single_desc.is_read_only());
        assert!(create_single_desc.is_write());
        assert!(create_single_desc.requires_ticket);

        let create_multi_desc = reg.descriptor("droska__create_multi_shot_wizard_tool").unwrap();
        assert_eq!(create_multi_desc.namespace.as_deref(), Some("droska"));
        assert_eq!(create_multi_desc.backend, ToolBackendKind::Rust);
        assert_eq!(create_multi_desc.tags, vec![ToolTag::Read, ToolTag::Write]);
        assert!(!create_multi_desc.is_read_only());
        assert!(create_multi_desc.is_write());
        assert!(create_multi_desc.requires_ticket);

        let ro_list: Vec<String> = reg
            .read_only_descriptors()
            .into_iter()
            .map(|d| d.name)
            .collect();
        assert!(ro_list.contains(&"grep".to_owned()));
        assert!(ro_list.contains(&"recursive_grep".to_owned()));
        assert!(ro_list.contains(&"custom_ro_rust".to_owned()));
        assert!(ro_list.contains(&"custom_ro_wizard".to_owned()));
        assert!(!ro_list.contains(&"custom_write_wizard".to_owned()));
        assert!(!ro_list.contains(&"touch_file".to_owned()));
        assert!(!ro_list.contains(&"delete_lines".to_owned()));
        assert!(!ro_list.contains(&"droska__create_single_shot_wizard_tool".to_owned()));
        assert!(!ro_list.contains(&"droska__create_multi_shot_wizard_tool".to_owned()));

        // Read-only Rust & Wizard tools automatically work for Human, Requester, Verifier without a ticket
        for role in [Role::Human, Role::Requester, Role::Verifier] {
            let out_rust = reg
                .invoke_json(role, "custom_ro_rust", serde_json::json!({"x": 1}))
                .unwrap();
            assert_eq!(out_rust["kind"], "ro_rust");

            let out_wiz = reg
                .invoke_json(role, "custom_ro_wizard", serde_json::json!({"q": "hi"}))
                .unwrap();
            assert_eq!(out_wiz["tool"], "custom_ro_wizard");
        }
        assert_eq!(wizard.calls.load(Ordering::Relaxed), 3);

        // ToolExecutor cannot invoke read-only discovery tools
        assert_eq!(
            reg.invoke_json(Role::ToolExecutor, "custom_ro_rust", serde_json::json!({}))
                .unwrap_err()
                .code,
            ToolErrorCode::PermissionDenied
        );
        assert_eq!(
            reg.invoke_json(Role::ToolExecutor, "custom_ro_wizard", serde_json::json!({}))
                .unwrap_err()
                .code,
            ToolErrorCode::PermissionDenied
        );

        // Requester is denied all write tools (Rust and Wizard)
        for write_tool in [
            "bash",
            "droska__create_single_shot_wizard_tool",
            "droska__create_multi_shot_wizard_tool",
            "touch_file",
            "delete_lines",
            "custom_write_rust",
            "custom_write_wizard",
        ] {
            let err = reg
                .invoke_json(Role::Requester, write_tool, serde_json::json!({}))
                .unwrap_err();
            assert_eq!(err.code, ToolErrorCode::PermissionDenied);
        }
        // Verifier is allowed `bash` for verification, but denied other write tools
        assert!(reg.is_allowed(Role::Verifier, "bash"));
        for write_tool in [
            "droska__create_single_shot_wizard_tool",
            "droska__create_multi_shot_wizard_tool",
            "touch_file",
            "delete_lines",
            "custom_write_rust",
            "custom_write_wizard",
        ] {
            let err = reg
                .invoke_json(Role::Verifier, write_tool, serde_json::json!({}))
                .unwrap_err();
            assert_eq!(err.code, ToolErrorCode::PermissionDenied);
        }
        // Write tools did not invoke Wizard when denied
        assert_eq!(wizard.calls.load(Ordering::Relaxed), 3);

        // Human & ToolExecutor can invoke Write tools
        assert_eq!(
            reg.invoke_json(Role::ToolExecutor, "custom_write_rust", serde_json::json!({}))
                .unwrap()["wrote"],
            true
        );
        assert_eq!(
            reg.invoke_json(Role::Human, "custom_write_wizard", serde_json::json!({}))
                .unwrap()["tool"],
            "custom_write_wizard"
        );
        assert_eq!(
            reg.invoke_json(
                Role::ToolExecutor,
                "touch_file",
                serde_json::json!({"path": "AGENTS.md"})
            )
            .unwrap()["tool"],
            "touch_file"
        );
        assert_eq!(
            reg.invoke_json_in(
                Role::ToolExecutor,
                "delete_lines",
                serde_json::json!({"path": "AGENTS.md", "start_line": 1, "end_line": 2}),
                Some(Path::new("/tmp/custom-root"))
            )
            .unwrap()["cwd"],
            "/tmp/custom-root"
        );
        assert_eq!(wizard.calls.load(Ordering::Relaxed), 6);
    }

    #[test]
    fn builtin_grep_tools_have_read_only_metadata_and_run_via_registry() {
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "droska-reg-grep-{}-{id}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let sub = dir.join("nested");
        std::fs::create_dir_all(&sub).unwrap();
        std::fs::write(dir.join("top.txt"), "hello root\n").unwrap();
        std::fs::write(sub.join("deep.txt"), "hello deep\n").unwrap();

        let reg = ToolRegistry::with_builtin_tools(None);
        let names: Vec<String> = reg.descriptors().into_iter().map(|d| d.name).collect();
        let mut sorted_names = names.clone();
        sorted_names.sort();
        assert_eq!(names, sorted_names);
        for core_builtin in [
            "bash",
            "delete_lines",
            "droska__create_multi_shot_wizard_tool",
            "droska__create_single_shot_wizard_tool",
            "droska__get_transcript",
            "droska__get_wizard_example",
            "droska__list_wizard_examples",
            "droska__promote_wizard_to_native",
            "droska__search_transcripts",
            "git__diff",
            "git__log",
            "grep",
            "list_dir",
            "python__rename_identifier",
            "read_file",
            "recursive_grep",
            "touch_file",
        ] {
            assert!(
                names.iter().any(|name| name == core_builtin),
                "missing core built-in tool: {core_builtin}"
            );
        }
        assert!(!names.iter().any(|name| name.starts_with("ticket_")));
        assert!(!names.iter().any(|name| name.starts_with("mikado_")));

        for name in ["git__log", "git__diff"] {
            assert_eq!(reg.descriptor(name).unwrap().namespace.as_deref(), Some("git"));
        }
        for name in [
            "droska__create_multi_shot_wizard_tool",
            "droska__create_single_shot_wizard_tool",
            "droska__get_transcript",
            "droska__get_wizard_example",
            "droska__list_wizard_examples",
            "droska__promote_wizard_to_native",
            "droska__search_transcripts",
        ] {
            assert_eq!(reg.descriptor(name).unwrap().namespace.as_deref(), Some("droska"));
        }

        let create_desc = reg.descriptor("droska__create_single_shot_wizard_tool").unwrap();
        assert_eq!(create_desc.backend, ToolBackendKind::Rust);
        assert_eq!(create_desc.tags, vec![ToolTag::Read, ToolTag::Write]);
        assert!(create_desc.requires_ticket);

        let py_rename_desc = reg.descriptor("python__rename_identifier").unwrap();
        assert_eq!(py_rename_desc.namespace.as_deref(), Some("python"));
        assert_eq!(py_rename_desc.backend, ToolBackendKind::MultiShotWizard);
        assert_eq!(py_rename_desc.tags, vec![ToolTag::Read, ToolTag::Write]);
        assert!(py_rename_desc.requires_ticket);
        assert_eq!(
            py_rename_desc.allowed_tools,
            vec![
                "read_file",
                "edit_file",
                "grep",
                "recursive_grep",
                "find_files",
                "bash"
            ]
        );
        assert_eq!(
            py_rename_desc.parameters["required"],
            serde_json::json!(["root", "file", "line", "col", "new_name"])
        );
        assert!(reg.wizard_spec("python__rename_identifier").is_some());

        for name in ["grep", "recursive_grep"] {
            let desc = reg.descriptor(name).unwrap();
            assert_eq!(desc.backend, ToolBackendKind::Rust);
            assert_eq!(desc.tags, vec![ToolTag::Read]);
            assert!(desc.is_read_only());
            assert!(!desc.requires_ticket);
        }
        let bash_desc = reg.descriptor("bash").unwrap();
        assert_eq!(bash_desc.tags, vec![ToolTag::Read, ToolTag::Write]);
        assert!(bash_desc.requires_ticket);

        let dir_str = dir.to_string_lossy().into_owned();
        let flat_out: GrepOutput = match reg
            .invoke(
                Role::Requester,
                &ToolCall::Grep(GrepArgs {
                    pattern: "hello".to_owned(),
                    path: dir_str.clone(),
                    case_insensitive: false,
                    fixed_strings: true,
                    show_hidden: false,
                    max_matches: None,
                    offset: 0,
                    max_output_bytes: None,
                }),
            )
            .unwrap()
        {
            ToolOutput::Grep(out) => out,
            other => panic!("expected Grep, got {other:?}"),
        };
        assert_eq!(flat_out.matches.len(), 1);

        let rec_out: GrepOutput = match reg
            .invoke(
                Role::Verifier,
                &ToolCall::RecursiveGrep(GrepArgs {
                    pattern: "hello".to_owned(),
                    path: dir_str.clone(),
                    case_insensitive: false,
                    fixed_strings: true,
                    show_hidden: false,
                    max_matches: None,
                    offset: 0,
                    max_output_bytes: None,
                }),
            )
            .unwrap()
        {
            ToolOutput::RecursiveGrep(out) => out,
            other => panic!("expected RecursiveGrep, got {other:?}"),
        };
        assert_eq!(rec_out.matches.len(), 2);

        let wiz_err = reg
            .invoke(
                Role::ToolExecutor,
                &ToolCall::Grep(GrepArgs {
                    pattern: "hello".to_owned(),
                    path: dir_str,
                    case_insensitive: false,
                    fixed_strings: true,
                    show_hidden: false,
                    max_matches: None,
                    offset: 0,
                    max_output_bytes: None,
                }),
            )
            .unwrap_err();
        assert_eq!(wiz_err.code, ToolErrorCode::PermissionDenied);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn registration_rejects_invalid_names_duplicates_and_missing_allowed_tools() {
        let mut reg = ToolRegistry::with_builtin_tools(None);

        assert_eq!(
            reg.register_rust(
                "   ",
                "blank",
                serde_json::json!({}),
                vec![ToolTag::Read],
                Arc::new(|_, _| Ok(serde_json::json!({}))),
            )
            .unwrap_err()
            .code,
            ToolErrorCode::InvalidInput
        );

        assert_eq!(
            reg.register_rust(
                "grep",
                "dup",
                serde_json::json!({}),
                vec![ToolTag::Read],
                Arc::new(|_, _| Ok(serde_json::json!({}))),
            )
            .unwrap_err()
            .code,
            ToolErrorCode::Conflict
        );

        assert_eq!(
            reg.register_rust(
                "no_tags",
                "missing tags",
                serde_json::json!({}),
                vec![],
                Arc::new(|_, _| Ok(serde_json::json!({}))),
            )
            .unwrap_err()
            .code,
            ToolErrorCode::InvalidInput
        );

        assert_eq!(
            reg.register_single_shot_wizard(
                "no_allowed",
                "empty allowed_tools",
                serde_json::json!({}),
                vec![],
                "do nothing",
            )
            .unwrap_err()
            .code,
            ToolErrorCode::InvalidInput
        );

        assert_eq!(
            reg.register_single_shot_wizard(
                "unknown_allowed",
                "references unknown tool",
                serde_json::json!({}),
                vec!["does_not_exist".to_owned()],
                "do nothing",
            )
            .unwrap_err()
            .code,
            ToolErrorCode::NotFound
        );
    }

    #[test]
    fn register_multi_shot_wizard_and_subtool_allowlist_enforcement() {
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "droska-multishot-subtool-{}-{id}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("sample.txt");
        std::fs::write(&file, "alpha\n").unwrap();

        let wizard = Arc::new(CountingWizard {
            calls: AtomicUsize::new(0),
        });
        let mut reg = ToolRegistry::with_builtin_tools(Some(wizard));

        reg.register_multi_shot_wizard(
            "inspect_then_edit",
            "Inspect files and edit with bash.",
            serde_json::json!({ "type": "object" }),
            vec!["read_file".to_owned(), "bash".to_owned()],
            "Read first, then run bash.",
        )
        .unwrap();

        let desc = reg.descriptor("inspect_then_edit").unwrap();
        assert_eq!(desc.backend, ToolBackendKind::MultiShotWizard);
        assert_eq!(desc.tags, vec![ToolTag::Read, ToolTag::Write]);
        assert_eq!(desc.allowed_tools, vec!["read_file", "bash"]);
        assert!(desc.requires_ticket);
        assert!(reg.wizard_spec("inspect_then_edit").is_some());

        // Allowed subtool works via invoke_allowed_subtool even though ToolExecutor cannot directly invoke read_file.
        let read_out = reg
            .invoke_allowed_subtool(
                "inspect_then_edit",
                "read_file",
                serde_json::json!({ "path": file.to_string_lossy() }),
                Some(&dir),
            )
            .unwrap();
        assert_eq!(read_out["content"], "alpha");

        // Undeclared subtool is denied.
        let denied = reg
            .invoke_allowed_subtool(
                "inspect_then_edit",
                "grep",
                serde_json::json!({ "pattern": "alpha", "path": dir.to_string_lossy() }),
                Some(&dir),
            )
            .unwrap_err();
        assert_eq!(denied.code, ToolErrorCode::PermissionDenied);
        assert!(denied.message.contains("not in allowed_tools"));

        // Self-invocation is denied.
        let self_denied = reg
            .invoke_allowed_subtool(
                "inspect_then_edit",
                "inspect_then_edit",
                serde_json::json!({}),
                Some(&dir),
            )
            .unwrap_err();
        assert_eq!(self_denied.code, ToolErrorCode::PermissionDenied);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn reload_wizards_loads_dependency_ordered_markdown_tools_and_preserves_state_on_error() {
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "droska-reload-wizards-{}-{id}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let wizards_dir = dir.join(".droska/wizards");
        std::fs::create_dir_all(&wizards_dir).unwrap();

        // Alphabetically earlier multi-shot wizard referencing a read-only single-shot wizard.
        std::fs::write(
            wizards_dir.join("aaa_outer_multi.md"),
            "---\nname: aaa_outer_multi\nbackend: multi_shot_wizard\ndescription: Uses zzz_inner_ro.\nallowed_tools:\n  - zzz_inner_ro\nparameters:\n  type: object\n---\n\nInvoke zzz_inner_ro.\n",
        )
        .unwrap();
        std::fs::write(
            wizards_dir.join("zzz_inner_ro.md"),
            "---\nname: zzz_inner_ro\nbackend: single_shot_wizard\ndescription: Read-only helper.\nallowed_tools:\n  - grep\nparameters:\n  type: object\n---\n\nGrep repository.\n",
        )
        .unwrap();

        let wizard = Arc::new(CountingWizard {
            calls: AtomicUsize::new(0),
        });
        let reg = ToolRegistry::with_builtin_tools_for_repo(&dir, Some(wizard)).unwrap();

        let outer = reg.descriptor("aaa_outer_multi").unwrap();
        let inner = reg.descriptor("zzz_inner_ro").unwrap();
        assert_eq!(outer.backend, ToolBackendKind::MultiShotWizard);
        assert!(outer.is_read_only());
        assert_eq!(inner.backend, ToolBackendKind::SingleShotWizard);
        assert!(inner.is_read_only());
        assert_eq!(
            reg.invoke_json_in(Role::Requester, "aaa_outer_multi", serde_json::json!({}), Some(&dir))
                .unwrap()["tool"],
            "aaa_outer_multi"
        );

        // Removing zzz_inner_ro while aaa_outer_multi still references it fails atomically without dropping previous tools.
        std::fs::remove_file(wizards_dir.join("zzz_inner_ro.md")).unwrap();
        let missing_dep = reg.reload_wizards(&dir).unwrap_err();
        assert_eq!(missing_dep.code, ToolErrorCode::NotFound);
        assert!(reg.descriptor("aaa_outer_multi").is_some());
        assert!(reg.descriptor("zzz_inner_ro").is_some());

        // Built-in conflict also rolls back without altering current dynamic tools.
        std::fs::write(
            wizards_dir.join("bash.md"),
            "---\nname: bash\nbackend: single_shot_wizard\ndescription: Conflict.\nallowed_tools:\n  - grep\nparameters:\n  type: object\n---\n\nNope.\n",
        )
        .unwrap();
        let conflict = reg.reload_wizards(&dir).unwrap_err();
        assert_eq!(conflict.code, ToolErrorCode::Conflict);
        assert!(reg.descriptor("aaa_outer_multi").is_some());

        // Removing all wizard files cleanly unloads previously reloaded tools.
        std::fs::remove_file(wizards_dir.join("bash.md")).unwrap();
        std::fs::remove_file(wizards_dir.join("aaa_outer_multi.md")).unwrap();
        assert_eq!(reg.reload_wizards(&dir).unwrap(), 0);
        assert!(reg.descriptor("aaa_outer_multi").is_none());
        assert!(reg.descriptor("zzz_inner_ro").is_none());
        assert!(reg.descriptor("touch_file").is_some());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn droska_yml_filters_tools_by_name_and_namespace_and_keeps_wizards_visible() {
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "droska-yml-{}-{id}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        assert!(
            std::process::Command::new("git")
                .args(["-C", dir.to_str().unwrap(), "init", "-q"])
                .status()
                .unwrap()
                .success()
        );
        let wizard = Arc::new(CountingWizard {
            calls: AtomicUsize::new(0),
        });
        let reg = ToolRegistry::with_builtin_tools_for_repo(&dir, Some(wizard)).unwrap();
        let all_count = reg.all_descriptors().len();
        assert_eq!(reg.descriptors().len(), all_count);

        // Comments-only .droska.yml keeps all tools visible.
        std::fs::write(dir.join(".droska.yml"), "# show everything\n").unwrap();
        reg.reload_repo_config(&dir).unwrap();
        assert_eq!(reg.descriptors().len(), all_count);

        // Exact tools + reserved ticket/python namespaces hide rust__*, grep, bash, and wizard promoters.
        std::fs::write(
            dir.join(".droska.yml"),
            "tools:\n  - list_dir\n  - read_file\n  - edit_file\n  - write_file\n  - ticket\n  - python\n",
        )
        .unwrap();
        reg.reload_repo_config(&dir).unwrap();
        let names: Vec<String> = reg.descriptors().into_iter().map(|d| d.name).collect();
        assert_eq!(
            names,
            vec![
                "edit_file",
                "list_dir",
                "python__rename_identifier",
                "python__run_doctests",
                "read_file",
                "write_file"
            ]
        );

        // Verifier can still execute bash internally when bash is omitted from .droska.yml.
        let bash_out = reg
            .invoke_json_in(
                Role::Verifier,
                "bash",
                serde_json::json!({
                    "command": "echo ok",
                    "cwd": dir.to_str().unwrap(),
                    "timeout_ms": 5000
                }),
                Some(&dir),
            )
            .unwrap();
        assert_eq!(bash_out["stdout"], "ok\n");

        // Dynamic .droska/wizards/*.md tools remain visible automatically even when unlisted.
        let wizards_dir = dir.join(".droska/wizards");
        std::fs::create_dir_all(&wizards_dir).unwrap();
        std::fs::write(
            wizards_dir.join("custom_helper.md"),
            "---\nname: custom_helper\nbackend: single_shot_wizard\ndescription: Helper.\nallowed_tools:\n  - read_file\nparameters:\n  type: object\n---\n\nRun helper.\n",
        )
        .unwrap();
        reg.reload_wizards(&dir).unwrap();
        let names_with_wiz: Vec<String> = reg.descriptors().into_iter().map(|d| d.name).collect();
        assert!(names_with_wiz.contains(&"custom_helper".to_owned()));
        assert!(!names_with_wiz.contains(&"rust__diagnostics".to_owned()));

        // `rust` namespace exposes all rust__* tools.
        std::fs::write(dir.join(".droska.yml"), "tools:\n  - rust\n").unwrap();
        reg.reload_repo_config(&dir).unwrap();
        let rust_names: Vec<String> = reg.descriptors().into_iter().map(|d| d.name).collect();
        assert!(rust_names.contains(&"rust__diagnostics".to_owned()));
        assert!(rust_names.contains(&"rust__find_references".to_owned()));
        assert!(rust_names.contains(&"rust__rename_symbol".to_owned()));
        assert!(rust_names.contains(&"custom_helper".to_owned()));
        assert!(!rust_names.contains(&"list_dir".to_owned()));

        // `git` and `droska` namespaces expose their respective namespaced tools.
        std::fs::write(dir.join(".droska.yml"), "tools:\n  - git\n  - droska\n").unwrap();
        reg.reload_repo_config(&dir).unwrap();
        let gd_names: Vec<String> = reg.descriptors().into_iter().map(|d| d.name).collect();
        assert!(gd_names.contains(&"git__log".to_owned()));
        assert!(gd_names.contains(&"git__diff".to_owned()));
        assert!(gd_names.contains(&"droska__search_transcripts".to_owned()));
        assert!(gd_names.contains(&"droska__get_transcript".to_owned()));
        assert!(gd_names.contains(&"droska__create_single_shot_wizard_tool".to_owned()));
        assert!(gd_names.contains(&"droska__create_multi_shot_wizard_tool".to_owned()));
        assert!(gd_names.contains(&"droska__promote_wizard_to_native".to_owned()));
        assert!(!gd_names.contains(&"list_dir".to_owned()));

        // Unknown tool/namespace fails with InvalidInput.
        std::fs::write(dir.join(".droska.yml"), "tools:\n  - bogus_ns\n").unwrap();
        let bad_entry = reg.reload_repo_config(&dir).unwrap_err();
        assert_eq!(bad_entry.code, ToolErrorCode::InvalidInput);

        // Unknown top-level YAML field fails with InvalidData.
        std::fs::write(dir.join(".droska.yml"), "unknown_key: []\n").unwrap();
        let bad_key = reg.reload_repo_config(&dir).unwrap_err();
        assert_eq!(bad_key.code, ToolErrorCode::InvalidData);

        // Valid review_gate accepts a read-only native Rust tool.
        std::fs::write(
            dir.join(".droska.yml"),
            "review_gate:\n  tool: python__run_doctests\n  args:\n    path: solution.py\n  max_revisions: 3\n",
        )
        .unwrap();
        reg.reload_repo_config(&dir).unwrap();
        let loaded_cfg = repo_config::load_repo_config(&dir).unwrap().unwrap();
        let gate = loaded_cfg.review_gate.unwrap();
        assert_eq!(gate.tool, "python__run_doctests");
        assert_eq!(gate.args, serde_json::json!({ "path": "solution.py" }));
        assert_eq!(gate.resolved_max_revisions(), 3);

        // Invalid review_gate rejects bash, write tools, wizard tools, and unknown tools.
        for bad_tool in ["bash", "edit_file", "custom_helper", "does_not_exist"] {
            std::fs::write(
                dir.join(".droska.yml"),
                format!("review_gate:\n  tool: {bad_tool}\n"),
            )
            .unwrap();
            let err = reg.reload_repo_config(&dir).unwrap_err();
            assert_eq!(
                err.code,
                ToolErrorCode::InvalidInput,
                "expected InvalidInput for review_gate.tool={bad_tool}"
            );
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn search_transcripts_filters_and_runs_via_registry() {
        use std::fs;
        use std::process::Command;
        use droska_protocol::{
            ConversationTranscript, TranscriptMessage, TranscriptMessageRole, TranscriptOutcome,
        };

        let dir = std::env::temp_dir().join(format!(
            "droska-transcript-search-{}-{}",
            std::process::id(),
            transcript::generate_transcript_id().unwrap()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("hello.txt"), "initial\n").unwrap();
        for args in [
            vec!["init", "-q"],
            vec!["config", "user.name", "Droska Test"],
            vec!["config", "user.email", "test@droska.local"],
            vec!["add", "hello.txt"],
            vec!["commit", "-q", "-m", "init"],
        ] {
            assert!(
                Command::new("git")
                    .arg("-C")
                    .arg(&dir)
                    .args(args)
                    .status()
                    .unwrap()
                    .success()
            );
        }
        let root = dir.to_string_lossy().into_owned();

        let sample_transcript = |id: &str, ticket_id: Option<&str>| ConversationTranscript {
            id: id.to_owned(),
            role: Role::ToolExecutor,
            phase: "execute_wizard".to_owned(),
            mikado_goal_id: Some("goal-1".to_owned()),
            mikado_node_id: Some("node-1".to_owned()),
            ticket_id: ticket_id.map(str::to_owned),
            model: Some("Qwen/Qwen4-35B-A3B".to_owned()),
            temperature: serde_json::Number::from_f64(0.0),
            max_tokens: Some(512),
            seed: Some(42),
            started_at: "2026-12-18T20:00:00Z".to_owned(),
            finished_at: "2026-12-18T20:00:05Z".to_owned(),
            outcome: TranscriptOutcome::Succeeded,
            error: None,
            tools: Vec::new(),
            token_trace: None,
            messages: vec![
                TranscriptMessage {
                    role: TranscriptMessageRole::System,
                    content: Some("You are a wizard.".to_owned()),
                    reasoning: None,
                    tool_calls: Vec::new(),
                    tool_call_id: None,
                    tool_name: None,
                    exit_code: None,
                    prompt_tokens: None,
                    generated_tokens: None,
                },
                TranscriptMessage {
                    role: TranscriptMessageRole::Assistant,
                    content: Some("Running edit.".to_owned()),
                    reasoning: Some("Need to update hello.txt".to_owned()),
                    tool_calls: Vec::new(),
                    tool_call_id: None,
                    tool_name: None,
                    exit_code: None,
                    prompt_tokens: Some(42),
                    generated_tokens: Some(12),
                },
            ],
        };

        let t1 = sample_transcript("20261218T200001Z-111111", Some("ticket-1"));
        let mut t2 = sample_transcript("20261218T200002Z-222222", Some("ticket-2"));
        t2.role = Role::Verifier;
        t2.outcome = TranscriptOutcome::Failed;
        t2.error = Some("compilation failed on borrow checker".to_owned());
        t2.mikado_goal_id = Some("goal-2".to_owned());

        transcript::record_transcript(&dir, &t1).unwrap();
        transcript::record_transcript(&dir, &t2).unwrap();

        let reg = ToolRegistry::with_builtin_tools(None);
        let out = match reg
            .invoke(
                Role::Requester,
                &ToolCall::SearchTranscripts(SearchTranscriptsArgs {
                    root: root.clone(),
                    query: Some("borrow checker".to_owned()),
                    mikado_goal_id: None,
                    mikado_node_id: None,
                    ticket_id: None,
                    role: None,
                    outcome: Some(TranscriptOutcome::Failed),
                    max_results: Some(10),
                }),
            )
            .unwrap()
        {
            ToolOutput::SearchTranscripts(out) => out,
            other => panic!("unexpected output: {other:?}"),
        };

        assert_eq!(out.total_transcripts, 2);
        assert_eq!(out.total_hits, 1);
        assert!(!out.truncated);
        assert_eq!(out.hits[0].transcript_id, t2.id);
        assert!(out.hits[0].snippet.contains("borrow checker"));

        // Truncation check with max_results=1 and no query
        let page = transcript::search_transcripts(&SearchTranscriptsArgs {
            root,
            query: None,
            mikado_goal_id: None,
            mikado_node_id: None,
            ticket_id: None,
            role: None,
            outcome: None,
            max_results: Some(1),
        })
        .unwrap();
        assert_eq!(page.total_hits, 2);
        assert_eq!(page.hits.len(), 1);
        assert!(page.truncated);

        // Fetch full transcript via droska__get_transcript with pagination
        let fetched = match reg
            .invoke(
                Role::Requester,
                &ToolCall::GetTranscript(GetTranscriptArgs {
                    root: dir.to_string_lossy().into_owned(),
                    transcript_id: t2.id.clone(),
                    message_start: Some(1),
                    max_messages: Some(1),
                }),
            )
            .unwrap()
        {
            ToolOutput::GetTranscript(out) => out,
            other => panic!("unexpected output: {other:?}"),
        };
        assert_eq!(fetched.total_messages, 2);
        assert_eq!(fetched.transcript.messages.len(), 1);
        assert!(!fetched.truncated);

        // Write & edit tools: denied for Requester, allowed for ToolExecutor
        let note_path = dir.join("sub/note.txt").to_string_lossy().into_owned();
        let write_call = ToolCall::WriteFile(WriteFileArgs {
            path: note_path.clone(),
            content: "alpha beta\n".to_owned(),
        });
        assert!(reg.invoke(Role::Requester, &write_call).is_err());
        reg.invoke(Role::ToolExecutor, &write_call).unwrap();

        let edit_call = ToolCall::EditFile(EditFileArgs {
            path: note_path.clone(),
            old_text: "beta".to_owned(),
            new_text: "gamma".to_owned(),
            replace_all: false,
        });
        assert!(reg.invoke(Role::Requester, &edit_call).is_err());
        reg.invoke(Role::ToolExecutor, &edit_call).unwrap();
        assert_eq!(fs::read_to_string(&note_path).unwrap(), "alpha gamma\n");

        // find_files, git__log, git__diff: allowed for Requester
        let found = match reg
            .invoke(
                Role::Requester,
                &ToolCall::FindFiles(FindFilesArgs {
                    path: dir.to_string_lossy().into_owned(),
                    pattern: Some("note".to_owned()),
                    max_results: None,
                }),
            )
            .unwrap()
        {
            ToolOutput::FindFiles(out) => out,
            other => panic!("unexpected output: {other:?}"),
        };
        assert_eq!(found.files, vec!["sub/note.txt"]);

        let log_out = match reg
            .invoke(
                Role::Requester,
                &ToolCall::GitLog(GitLogArgs {
                    root: dir.to_string_lossy().into_owned(),
                    max_count: Some(5),
                    path: None,
                }),
            )
            .unwrap()
        {
            ToolOutput::GitLog(out) => out,
            other => panic!("unexpected output: {other:?}"),
        };
        assert!(log_out.commits.len() >= 3);

        let diff_out = match reg
            .invoke(
                Role::Requester,
                &ToolCall::GitDiff(GitDiffArgs {
                    root: dir.to_string_lossy().into_owned(),
                    from_ref: None,
                    to_ref: None,
                    path: None,
                    max_bytes: None,
                }),
            )
            .unwrap()
        {
            ToolOutput::GitDiff(out) => out,
            other => panic!("unexpected output: {other:?}"),
        };
        assert!(!diff_out.truncated);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn registry_auto_records_wizard_examples_and_exposes_catalog_tools() {
        use std::fs;

        let dir = std::env::temp_dir().join(format!(
            "droska-reg-wiz-ex-{}-{}",
            std::process::id(),
            wizard_examples::generate_example_id().unwrap()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        for args in [
            vec!["init", "-q"],
            vec!["config", "user.name", "Droska Test"],
            vec!["config", "user.email", "test@droska.local"],
        ] {
            assert!(
                std::process::Command::new("git")
                    .arg("-C")
                    .arg(&dir)
                    .args(args)
                    .status()
                    .unwrap()
                    .success()
            );
        }

        struct ScriptedWizard;
        impl WizardExecutor for ScriptedWizard {
            fn execute_wizard_tool(
                &self,
                req: &WizardToolRequest<'_>,
            ) -> Result<serde_json::Value, ToolError> {
                match req.descriptor.backend {
                    ToolBackendKind::SingleShotWizard => Ok(serde_json::json!({
                        "exit_code": 0,
                        "stdout": "",
                        "stderr": "",
                        "truncated": false,
                        "timed_out": false,
                        "command": "touch AGENTS.md"
                    })),
                    ToolBackendKind::MultiShotWizard => Ok(serde_json::json!({
                        "backend": "multi_shot_wizard",
                        "turns": 2,
                        "steps": [
                            {
                                "tool": "bash",
                                "args": { "command": "echo hi" },
                                "status": "ok",
                                "exit_code": 0
                            }
                        ],
                        "summary": "done"
                    })),
                    ToolBackendKind::Rust => unreachable!(),
                }
            }
        }

        let mut reg = ToolRegistry::with_builtin_tools(Some(Arc::new(ScriptedWizard)));
        let promote_desc = reg.descriptor("droska__promote_wizard_to_native").unwrap();
        assert!(
            promote_desc
                .allowed_tools
                .contains(&"droska__list_wizard_examples".to_owned())
        );
        assert!(
            promote_desc
                .allowed_tools
                .contains(&"droska__get_wizard_example".to_owned())
        );

        reg.register_multi_shot_wizard(
            "demo_multi_wiz",
            "Demo multi-shot wizard.",
            serde_json::json!({ "type": "object", "properties": {} }),
            vec!["bash".to_owned()],
            "Run echo hi.",
        )
        .unwrap();

        reg.invoke_json_in(
            Role::ToolExecutor,
            "touch_file",
            serde_json::json!({ "path": "AGENTS.md" }),
            Some(&dir),
        )
        .unwrap();
        reg.invoke_json_in(
            Role::ToolExecutor,
            "demo_multi_wiz",
            serde_json::json!({}),
            Some(&dir),
        )
        .unwrap();

        let listed = match reg
            .invoke(
                Role::Requester,
                &ToolCall::ListWizardExamples(ListWizardExamplesArgs {
                    root: dir.to_string_lossy().into_owned(),
                    wizard_name: Some("touch_file".to_owned()),
                    spec_hash: None,
                    outcome: None,
                    only_latest_spec: false,
                    include_examples: true,
                    max_examples: Some(5),
                }),
            )
            .unwrap()
        {
            ToolOutput::ListWizardExamples(out) => out,
            other => panic!("unexpected output: {other:?}"),
        };
        assert_eq!(listed.wizards.len(), 2);
        assert_eq!(listed.catalog.as_ref().unwrap().total_invocations, 1);
        assert_eq!(listed.examples.len(), 1);

        let ex_id = listed.examples[0].id.clone();
        let fetched = match reg
            .invoke(
                Role::Requester,
                &ToolCall::GetWizardExample(GetWizardExampleArgs {
                    root: dir.to_string_lossy().into_owned(),
                    wizard_name: "touch_file".to_owned(),
                    example_id: ex_id.clone(),
                }),
            )
            .unwrap()
        {
            ToolOutput::GetWizardExample(out) => out,
            other => panic!("unexpected output: {other:?}"),
        };
        assert_eq!(fetched.example.id, ex_id);
        assert_eq!(fetched.example.commands, vec!["touch AGENTS.md"]);

        assert_eq!(droska_store::ticket_git::worktree_status(&dir).unwrap(), "");
        let _ = fs::remove_dir_all(&dir);
    }
}
