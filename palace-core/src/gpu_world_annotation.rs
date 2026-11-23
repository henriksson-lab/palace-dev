//! Camera-independent annotation primitives for portable GPU projection and binning.
use std::sync::Arc;
pub const WORLD_RECORD_WORDS: usize = 13;
pub const SHOW_THROUGH_VOLUME: u32 = 1 << 31;
pub const LANDMARK_GLYPH: u32 = 1 << 8;
pub const SCREEN_RADIUS: u32 = 1 << 9;
/// Immutable source geometry. Declaration order is the implicit record index and
/// resolves exact depth ties, independently of parallel bin insertion order.
#[derive(Clone, Debug)]
pub struct WorldAnnotationPacket {
    cache_id: u64,
    words: Arc<[u32]>,
}
impl WorldAnnotationPacket {
    pub const MAX_PRIMITIVES: usize = 1_000_000;
    pub fn new(cache_id: u64, words: Arc<[u32]>) -> Result<Self, String> {
        if cache_id == 0
            || words.len() % WORLD_RECORD_WORDS != 0
            || words.len() / WORLD_RECORD_WORDS > Self::MAX_PRIMITIVES
        {
            return Err("invalid or oversized immutable world annotation packet".into());
        }
        for r in words.chunks_exact(WORLD_RECORD_WORDS) {
            if !(1..=3).contains(&(r[0] & 255))
                || r[1] == 0
                || !f32::from_bits(r[3]).is_finite()
                || f32::from_bits(r[3]) < 0.
                || r[4..].iter().any(|w| !f32::from_bits(*w).is_finite())
            {
                return Err("nonfinite or invalid world annotation primitive".into());
            }
        }
        Ok(Self { cache_id, words })
    }
    pub fn cache_id(&self) -> u64 {
        self.cache_id
    }
    pub fn words(&self) -> &Arc<[u32]> {
        &self.words
    }
    pub fn primitive_count(&self) -> u32 {
        (self.words.len() / WORLD_RECORD_WORDS) as u32
    }
}
#[derive(Clone, Copy, Debug)]
pub struct WorldAnnotationCamera {
    pub origin_zyx: [f32; 3],
    pub forward_zyx: [f32; 3],
    pub right_zyx: [f32; 3],
    pub up_zyx: [f32; 3],
    pub focal_scale: f32,
    /// Raw physical ZYX offsets for each unit physical XYZ axis, including affine calibration.
    pub radius_axes_zyx: [[f32; 3]; 3],
}
impl WorldAnnotationCamera {
    pub fn validate(&self) -> Result<(), String> {
        if self
            .origin_zyx
            .iter()
            .chain(&self.forward_zyx)
            .chain(&self.right_zyx)
            .chain(&self.up_zyx)
            .chain(self.radius_axes_zyx.iter().flatten())
            .any(|v| !v.is_finite())
            || !self.focal_scale.is_finite()
            || self.focal_scale <= 0.
            || self
                .radius_axes_zyx
                .iter()
                .any(|v| v.iter().map(|s| s * s).sum::<f32>() <= 0.)
        {
            return Err("invalid world annotation camera".into());
        }
        let basis = [self.forward_zyx, self.right_zyx, self.up_zyx];
        for i in 0..3 {
            let norm = basis[i].iter().map(|x| x * x).sum::<f32>();
            if (norm - 1.).abs() > 0.001 {
                return Err("world annotation camera basis is not unit length".into());
            }
            for j in 0..i {
                let dot = basis[i]
                    .iter()
                    .zip(basis[j])
                    .map(|(a, b)| a * b)
                    .sum::<f32>();
                if dot.abs() > 0.001 {
                    return Err("world annotation camera basis is not orthogonal".into());
                }
            }
        }
        Ok(())
    }
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WorldAnnotationStats {
    pub tile_links: u32,
    pub flags: u32,
    pub processed: u32,
    pub visible: u32,
    pub tile_pixel_work: u32,
    pub geometry_uploaded: bool,
}
impl WorldAnnotationStats {
    pub fn checked(words: &[u32], expected: u32, uploaded: bool) -> Result<Self, String> {
        if words.len() < 5 {
            return Err("missing world annotation completion status".into());
        }
        let s = Self {
            tile_links: words[0],
            flags: words[1],
            processed: words[2],
            visible: words[3],
            tile_pixel_work: words[4],
            geometry_uploaded: uploaded,
        };
        if s.flags != 0 {
            return Err(format!("world annotation GPU admission exceeded: flags={} (1=tile links, 2=tile pixel work, 4=near-plane triangle, 8=nonfinite projection); processed={}/{}; tile_pixel_work_counter={}; tile_links={}; visible={}",s.flags,s.processed,expected,s.tile_pixel_work,s.tile_links,s.visible));
        }
        if s.processed != expected {
            return Err("incomplete world annotation GPU dispatch".into());
        }
        Ok(s)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn packet_admission_and_status_are_explicit() {
        assert!(WorldAnnotationPacket::new(1, Arc::from([0u32; 13])).is_err());
        assert!(WorldAnnotationPacket::new(0, Arc::from([])).is_err());
        assert!(WorldAnnotationStats::checked(&[8, 1, 5, 5, 256], 5, false).is_err());
        let failure=WorldAnnotationStats::checked(&[27,2,11,9,128_000_256],11,false).unwrap_err();
        assert!(failure.contains("tile_pixel_work_counter=128000256") && failure.contains("tile_links=27") && failure.contains("visible=9"));
        assert!(WorldAnnotationStats::checked(&[8, 0, 4, 4, 256], 5, false).is_err());
        assert!(
            WorldAnnotationStats::checked(&[8, 0, 5, 5, 256], 5, true)
                .unwrap()
                .geometry_uploaded
        );
    }
}
