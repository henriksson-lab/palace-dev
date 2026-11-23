//! Immutable indexed world-space triangle meshes for fused volume composition.
use std::sync::Arc;

pub const MESH_VERTEX_WORDS: usize = 6; // position ZYX, normal ZYX
pub const MESH_FACE_WORDS: usize = 4; // three vertex indices, style index
pub const MESH_STYLE_WORDS: usize = 4; // annotation id, ARGB, flags, reserved
pub const MESH_STYLE_TWO_SIDED: u32 = 1;
pub const MESH_STYLE_SMOOTH: u32 = 1 << 1;
pub const MESH_STYLE_WIREFRAME: u32 = 1 << 2;

/// A revision-pinned indexed mesh packet. Geometry and styles are separate so display edits do not
/// invalidate retained vertex/index GPU buffers.
#[derive(Clone, Debug)]
pub struct IndexedWorldMeshPacket {
    geometry_revision: u64,
    vertices: Arc<[u32]>,
    faces: Arc<[u32]>,
    styles: Arc<[u32]>,
}

impl IndexedWorldMeshPacket {
    /// Aggregate scene capacity; individual mesh assets keep their own smaller limits.
    pub const MAX_VERTICES: usize = 16_000_000;
    pub const MAX_FACES: usize = 16_000_000;
    pub const MAX_STYLES: usize = 4_096;

    pub fn new(
        geometry_revision: u64,
        vertices: Arc<[u32]>,
        faces: Arc<[u32]>,
        styles: Arc<[u32]>,
    ) -> Result<Self, String> {
        if geometry_revision == 0
            || vertices.len() % MESH_VERTEX_WORDS != 0
            || faces.len() % MESH_FACE_WORDS != 0
            || styles.len() % MESH_STYLE_WORDS != 0
            || vertices.is_empty()
            || faces.is_empty()
            || styles.is_empty()
            || vertices.len() / MESH_VERTEX_WORDS > Self::MAX_VERTICES
            || faces.len() / MESH_FACE_WORDS > Self::MAX_FACES
            || styles.len() / MESH_STYLE_WORDS > Self::MAX_STYLES
        {
            return Err(format!("invalid or oversized indexed world mesh packet: revision={geometry_revision}, vertices={} (limit {}), faces={} (limit {}), styles={} (limit {}), vertex_words={}, face_words={}, style_words={} ", vertices.len()/MESH_VERTEX_WORDS, Self::MAX_VERTICES, faces.len()/MESH_FACE_WORDS, Self::MAX_FACES, styles.len()/MESH_STYLE_WORDS, Self::MAX_STYLES, vertices.len(), faces.len(), styles.len()));
        }
        let vertex_count = vertices.len() / MESH_VERTEX_WORDS;
        let style_count = styles.len() / MESH_STYLE_WORDS;
        for vertex in vertices.chunks_exact(MESH_VERTEX_WORDS) {
            if vertex.iter().any(|word| !f32::from_bits(*word).is_finite()) {
                return Err("indexed world mesh contains a non-finite vertex".into());
            }
            let normal_length = vertex[3..6]
                .iter()
                .map(|word| f32::from_bits(*word).powi(2))
                .sum::<f32>();
            if !(0.999..=1.001).contains(&normal_length) {
                return Err("indexed world mesh normal is not unit length".into());
            }
        }
        for face in faces.chunks_exact(MESH_FACE_WORDS) {
            if face[0] as usize >= vertex_count
                || face[1] as usize >= vertex_count
                || face[2] as usize >= vertex_count
                || face[3] as usize >= style_count
                || face[0] == face[1]
                || face[1] == face[2]
                || face[0] == face[2]
            {
                return Err("indexed world mesh contains an invalid face".into());
            }
        }
        for style in styles.chunks_exact(MESH_STYLE_WORDS) {
            if style[0] == 0
                || style[2] & !(MESH_STYLE_TWO_SIDED | MESH_STYLE_SMOOTH | MESH_STYLE_WIREFRAME)
                    != 0
            {
                return Err("indexed world mesh contains an invalid style".into());
            }
        }
        Ok(Self {
            geometry_revision,
            vertices,
            faces,
            styles,
        })
    }

    pub fn geometry_revision(&self) -> u64 {
        self.geometry_revision
    }
    pub fn vertices(&self) -> &Arc<[u32]> {
        &self.vertices
    }
    pub fn faces(&self) -> &Arc<[u32]> {
        &self.faces
    }
    pub fn styles(&self) -> &Arc<[u32]> {
        &self.styles
    }
    pub fn vertex_count(&self) -> u32 {
        (self.vertices.len() / MESH_VERTEX_WORDS) as u32
    }
    pub fn face_count(&self) -> u32 {
        (self.faces.len() / MESH_FACE_WORDS) as u32
    }
    pub fn style_count(&self) -> u32 {
        (self.styles.len() / MESH_STYLE_WORDS) as u32
    }
    pub fn geometry_bytes(&self) -> usize {
        (self.vertices.len() + self.faces.len()) * 4
    }
    pub fn with_styles(&self, styles: Arc<[u32]>) -> Result<Self, String> {
        Self::new(
            self.geometry_revision,
            self.vertices.clone(),
            self.faces.clone(),
            styles,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn packet_separates_validated_geometry_from_mutable_style() {
        let f = f32::to_bits;
        let vertices: Arc<[u32]> = [
            f(0.),
            f(0.),
            f(0.),
            f(0.),
            f(0.),
            f(1.),
            f(0.),
            f(0.),
            f(1.),
            f(0.),
            f(0.),
            f(1.),
            f(0.),
            f(1.),
            f(0.),
            f(0.),
            f(0.),
            f(1.),
        ]
        .into();
        let faces: Arc<[u32]> = [0, 1, 2, 0].into();
        let styles: Arc<[u32]> = [1, 0x00ff00ff, MESH_STYLE_SMOOTH, 0].into();
        let packet =
            IndexedWorldMeshPacket::new(7, vertices.clone(), faces.clone(), styles).unwrap();
        assert_eq!(packet.face_count(), 1);
        assert!(Arc::ptr_eq(packet.vertices(), &vertices));
        assert!(Arc::ptr_eq(packet.faces(), &faces));
    }
}
