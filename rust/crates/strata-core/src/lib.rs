//! Core hardware detection, binary GGUF metadata/tensor reader, GGUF tokenizer
//! extractor + Byte-BPE/SentencePiece encoder, DF2P drafter packer, and Slate/HIP policy.

pub mod paths;
pub mod process;
pub mod hardware;
pub mod gguf;
pub mod tokenizer;
pub mod dflash2_pack;
pub mod slate;
pub mod agent_api;
