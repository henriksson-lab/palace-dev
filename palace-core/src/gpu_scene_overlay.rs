//! Frame-independent detection fragments resolved over GPU-resident image attachments.
//! The producer may sample masks/markers on the CPU; it never reads the volume frame.
use std::sync::Arc;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum SceneOverlayKind {
    MaskSamples = 1,
    OrderedLayers = 2,
}
#[derive(Clone, Debug)]
pub struct SceneOverlayPass {
    kind: SceneOverlayKind,
    words: Arc<[u32]>,
}
impl SceneOverlayPass {
    /// Mask samples: [pixel, distance bits, RGBA little endian, unquantized shade bits].
    /// Layers: [pixel, mask distance bits, mask RGBA, object distance bits, object RGBA].
    /// Every pass has strictly increasing pixel indices: no intra-pass write races.
    pub fn new(kind: SceneOverlayKind, words: Arc<[u32]>, pixels: u32) -> Result<Self, String> {
        let stride = match kind {
            SceneOverlayKind::MaskSamples => 4,
            SceneOverlayKind::OrderedLayers => 5,
        };
        if words.len() % stride != 0 {
            return Err("misaligned scene-overlay fragment records".into());
        }
        let mut previous = None;
        for r in words.chunks_exact(stride) {
            if r[0] >= pixels || previous.is_some_and(|p| r[0] <= p) {
                return Err("scene-overlay pixels must be unique, ordered and in bounds".into());
            }
            previous = Some(r[0]);
            let valid_depth = |bits| {
                let d = f32::from_bits(bits);
                d.is_finite() || d == f32::INFINITY
            };
            if !valid_depth(r[1]) {
                return Err("invalid scene-overlay depth".into());
            }
            match kind {
                SceneOverlayKind::MaskSamples => {
                    let shade = f32::from_bits(r[3]);
                    if !shade.is_finite() || shade < 0. || shade > 1. {
                        return Err("invalid scene-overlay shade".into());
                    }
                }
                SceneOverlayKind::OrderedLayers => {
                    if !valid_depth(r[3]) {
                        return Err("invalid object fragment depth".into());
                    }
                }
            }
        }
        Ok(Self { kind, words })
    }
    pub fn kind(&self) -> SceneOverlayKind {
        self.kind
    }
    pub fn words(&self) -> &Arc<[u32]> {
        &self.words
    }
    pub fn records(&self) -> u32 {
        (self.words.len()
            / match self.kind {
                SceneOverlayKind::MaskSamples => 4,
                SceneOverlayKind::OrderedLayers => 5,
            }) as u32
    }
}
#[derive(Clone, Debug)]
pub struct SceneOverlayPacket {
    id: u64,
    width: u32,
    height: u32,
    passes: Arc<[SceneOverlayPass]>,
}
impl SceneOverlayPacket {
    pub const MAX_BYTES: usize = 256 * 1024 * 1024;
    pub fn new(
        id: u64,
        width: u32,
        height: u32,
        passes: Vec<SceneOverlayPass>,
    ) -> Result<Self, String> {
        let pixels = width
            .checked_mul(height)
            .filter(|n| *n > 0)
            .ok_or("invalid scene-overlay dimensions")?;
        if id == 0 || passes.len() > 4096 {
            return Err("invalid scene-overlay identity/pass count".into());
        }
        if passes
            .iter()
            .any(|p| p.kind == SceneOverlayKind::OrderedLayers)
            && (passes.len() != 1 || passes[0].kind != SceneOverlayKind::OrderedLayers)
        {
            return Err("ordered scene layers must be one independent pass".into());
        }
        let mut bytes = 0usize;
        for pass in &passes {
            SceneOverlayPass::new(pass.kind, pass.words.clone(), pixels)?;
            bytes = bytes
                .checked_add(pass.words.len() * 4)
                .ok_or("scene-overlay size overflows")?;
        }
        if bytes > Self::MAX_BYTES {
            return Err("scene-overlay fragment budget exceeded".into());
        }
        Ok(Self {
            id,
            width,
            height,
            passes: passes.into(),
        })
    }
    pub fn cache_id(&self) -> u64 {
        self.id
    }
    pub fn width(&self) -> u32 {
        self.width
    }
    pub fn height(&self) -> u32 {
        self.height
    }
    pub fn passes(&self) -> &[SceneOverlayPass] {
        &self.passes
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn overlay_admission_refuses_pixel_write_races() {
        assert!(SceneOverlayPass::new(
            SceneOverlayKind::MaskSamples,
            Arc::from([
                0,
                1f32.to_bits(),
                0,
                1f32.to_bits(),
                0,
                2f32.to_bits(),
                0,
                1f32.to_bits()
            ]),
            1
        )
        .is_err());
        assert!(SceneOverlayPass::new(
            SceneOverlayKind::OrderedLayers,
            Arc::from([1, 0, 0, 0, 0]),
            1
        )
        .is_err());
        assert!(SceneOverlayPacket::new(1, 0, 1, vec![]).is_err());
    }
}
