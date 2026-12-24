/// Key-Value Cache for one attention layer across sequence history.
#[derive(Clone, Debug, Default)]
pub struct LayerKvCache {
    /// Flattened cached keys: [tokens, num_kv_heads * head_dim]
    pub keys: Vec<Vec<f32>>,
    /// Flattened cached values: [tokens, num_kv_heads * head_dim]
    pub values: Vec<Vec<f32>>,
}
