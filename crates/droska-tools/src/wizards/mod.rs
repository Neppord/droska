use droska_protocol::ToolError;

use crate::ToolRegistry;

/// Register all generated Wizard-backed tools compiled into `droska-tools`.
pub fn register_all(_registry: &mut ToolRegistry) -> Result<(), ToolError> {
    Ok(())
}
