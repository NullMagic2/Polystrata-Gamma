//! Native Rust replacement for PolyStrata Control (`strata_control`, `strata_cli`,
//! `tools/strata_mcp.py`, `polystrata_bridge.py`, `nemochonk.py`, `poly_gguf.py`,
//! and `gamma_model_resources.py`).

pub mod bridge;
pub mod catalog;
pub mod cli;
pub mod doctor;
pub mod mcp;
pub mod prepare;
pub mod resources;
pub mod runtime;

pub use bridge::{run_bridge_stdio, PolyBridge};
pub use cli::{execute_cli_to_writer, run_cli};
pub use doctor::{inspect as doctor_inspect, installed_models};
pub use mcp::{run_mcp_stdio, McpServer};
pub use prepare::{handles_custom_install, prepare_model, prepare_nemochonk, prepare_poly_gguf};
pub use resources::{ensure_resource, gpu_environment, run_resources_cli};
pub use runtime::{
    create_profile, list_profiles, runtime_cleanup, runtime_start, runtime_status, runtime_stop,
    use_config_profile,
};

#[cfg(test)]
mod tests;
