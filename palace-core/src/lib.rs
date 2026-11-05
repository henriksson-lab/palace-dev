pub mod aabb;
pub mod array;
#[cfg(not(target_arch = "wasm32"))]
pub mod chunk_utils;
pub mod coordinate;
pub mod data;
pub mod dim;
#[cfg(not(target_arch = "wasm32"))]
pub mod dtypes;
pub mod event;
pub mod gpu;
#[cfg(not(target_arch = "wasm32"))]
pub mod jit;
pub mod mat;
#[cfg(not(target_arch = "wasm32"))]
pub mod operator;
#[cfg(not(target_arch = "wasm32"))]
pub mod operators;
#[cfg(not(target_arch = "wasm32"))]
pub mod runtime;
#[cfg(not(target_arch = "wasm32"))]
pub mod raycast_profile;
#[cfg(not(target_arch = "wasm32"))]
pub mod storage;
#[cfg(not(target_arch = "wasm32"))]
pub mod task;
#[cfg(not(target_arch = "wasm32"))]
pub mod task_graph;
#[cfg(not(target_arch = "wasm32"))]
pub mod task_manager;
#[cfg(all(test, not(target_arch = "wasm32")))]
pub mod test_util;
#[cfg(not(target_arch = "wasm32"))]
pub mod threadpool;
#[cfg(not(target_arch = "wasm32"))]
pub mod transfunc;
pub mod util;
pub mod vec;
#[cfg(not(target_arch = "wasm32"))]
pub mod vulkan;

// Reexports of dependencies
pub use cgmath;

// TODO look into thiserror/anyhow
pub type Error = Box<dyn std::error::Error + 'static>;
