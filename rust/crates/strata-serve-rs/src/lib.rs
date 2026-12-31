//! Native Rust replacement for `terminal/serve` (`server.py`, `frontend.py`,
//! `global_sampling.py`, `live_steering.py`, `slate_memory.py`, and multimodal `MMI1` helpers).

pub mod engine;
pub mod parser;
pub mod sampling;
pub mod server;
pub mod steering;
pub mod template;
pub mod vision;

pub use engine::{DoneStats, EngineConfig, EngineEvent, EngineSnapshot, GenRequest, StrataEngine};
pub use parser::{
    create_parser, OutputParser, ParseEvent, ParserConfig, ParserDialect, ReasoningTracker,
    ToolSchema,
};
pub use sampling::{
    drain_loading_engine, read_defaults as read_sampling_defaults, validate as validate_sampling,
    wire_keys, DryHistory, SamplingDefaults, SamplingParams, DEFAULTS as SAMPLING_DEFAULTS,
};
pub use server::{build_router, build_service_state, run_server, run_server_cli, ServeOptions, ServiceState};
pub use steering::{GammaFollowUpEvent, LiveSteeringRegistry};
pub use template::{
    anthropic_to_messages, effective_preserve_thinking, openai_to_messages, responses_to_messages,
    ChatTemplate,
};
pub use vision::{
    base64_decode, base64_encode, ExternalVisionEncoder, MayaPicture, MayaVisionGeometry,
    StagedVisionFile, VisionConfig,
};
