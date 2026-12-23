//! Image and audio understanding for Qwen3-Omni. A resident Python helper runs only the model's
//! image and audio encoders (on the CPU, 1-2 GB each, loaded when first needed) and the official processor, and returns a
//! prompt for the engine: token ids, M-RoPE positions and the encoder rows. The language model
//! itself runs in the Rust engine. Nothing leaves the machine.

use crate::maya::passkey::{b64url, unb64url};
use crate::maya::voice::Sidecar;
use crate::tefq_engine::{MmPrompt, MmSlot};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// Smallest and largest picture the encoder gets. One token covers 32x32 pixels, so a picture is
/// 256 to 1,024 tokens: enough for ordinary text in a screenshot. Video frames are never enlarged.
const PICTURE_PIXELS: [u32; 2] = [512 * 512, 1024 * 1024];

const HELPER: &str = r#"
import sys, json, io, base64, wave, functools
import numpy as np, torch
from PIL import Image
from safetensors import safe_open
from transformers import AutoConfig, AutoFeatureExtractor, AutoImageProcessor, AutoTokenizer
from transformers.models.qwen3_omni_moe import modeling_qwen3_omni_moe as M
from transformers.models.qwen3_omni_moe.processing_qwen3_omni_moe import Qwen3OmniMoeProcessor
torch.set_grad_enabled(False)
root, min_pixels, max_pixels = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
cfg = AutoConfig.from_pretrained(root).thinker_config
# Built by hand: the stock loader also builds the video processor, which needs torchvision (not
# installed). Video arrives as frames, which go through the image path.
Qwen3OmniMoeProcessor.check_argument_for_proper_class = lambda self, name, arg: None
proc = Qwen3OmniMoeProcessor(image_processor=AutoImageProcessor.from_pretrained(root, backend="pil"), feature_extractor=AutoFeatureExtractor.from_pretrained(root),
                             tokenizer=AutoTokenizer.from_pretrained(root), chat_template=json.load(open(root + "/chat_template.json"))["chat_template"])
try:
    weight_map = json.load(open(root + "/model.safetensors.index.json"))["weight_map"]
except FileNotFoundError:
    with safe_open(root + "/model.safetensors", "pt") as f:
        weight_map = {k: "model.safetensors" for k in f.keys()}

def load(cls, sub_cfg, prefix, dtype):
    mod = cls._from_config(sub_cfg, dtype=dtype).eval()
    # Copied in one by one, so memory never holds the weights twice.
    todo = dict(mod.state_dict())
    for shard in sorted({f for k, f in weight_map.items() if k.startswith(prefix)}):
        with safe_open(root + "/" + shard, "pt") as f:
            for k in f.keys():
                if k.startswith(prefix):
                    todo.pop(k[len(prefix):]).copy_(f.get_tensor(k))
    if todo:
        raise ValueError("weights missing: " + ", ".join(list(todo)[:3]))
    return mod

# Each is loaded when it is first needed. Pictures use f32: most processors only imitate bf16, which
# takes almost five times as long.
@functools.cache
def visual():
    return load(M.Qwen3OmniMoeVisionEncoder, cfg.vision_config, "thinker.visual.", torch.float32)
@functools.cache
def audio():
    return load(M.Qwen3OmniMoeAudioEncoder, cfg.audio_config, "thinker.audio_tower.", torch.bfloat16)
# get_rope_index needs only the config, so it runs on a bare instance with no weights.
rope = object.__new__(M.Qwen3OmniMoePreTrainedModelForConditionalGeneration)
rope.__dict__.update(config=cfg, spatial_merge_size=cfg.vision_config.spatial_merge_size)
rope_cfg = getattr(cfg.text_config, "rope_parameters", None) or getattr(cfg.text_config, "rope_scaling", None) or {}
sections = list(rope_cfg.get("mrope_section", [24, 20, 20]))

def b64(t):
    return base64.urlsafe_b64encode(t.float().contiguous().numpy().astype("<f4").tobytes()).rstrip(b"=").decode()

def image(data, enlarge):
    im = Image.open(io.BytesIO(base64.b64decode(data))).convert("RGB")
    # Small pictures are enlarged too: each 32x32 square is one token, and with few of them the
    # model misreads even large letters. Video frames are not: eight of them would fill the prompt.
    area = im.width * im.height
    scale = (min(max(area, min_pixels if enlarge else 0), max_pixels) / area) ** 0.5
    if scale == 1:
        return im
    return im.resize((max(32, int(im.width * scale)), max(32, int(im.height * scale))))

def wav16k(data):
    with wave.open(io.BytesIO(base64.b64decode(data))) as w:
        if w.getsampwidth() != 2 or w.getnchannels() != 1:
            raise ValueError("need 16-bit mono WAV")
        if w.getnframes() > w.getframerate() * 60:
            raise ValueError("audio longer than 60 s")
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
        rate = w.getframerate()
    if rate != 16000:
        x = np.interp(np.arange(0, len(x), rate / 16000), np.arange(len(x)), x).astype(np.float32)
    return x

sys.stdout.write(json.dumps({"ready": True}) + "\n"); sys.stdout.flush()
for line in sys.stdin:
    try:
        req = json.loads(line)
        images = [image(d, len(req["images"]) <= 2) for d in req.get("images", [])]
        audios = [wav16k(d) for d in req.get("audio", [])]
        conv = [{"role": m["role"], "content": [{"type": "text", "text": m["content"]}]} for m in req["messages"]]
        conv[-1]["content"] = [{"type": "image"} for _ in images] + [{"type": "audio"} for _ in audios] + conv[-1]["content"]
        text = proc.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
        inp = proc(text=text, images=images or None, audio=audios or None, return_tensors="pt", padding=True)
        ids = inp["input_ids"]
        mask = inp.get("attention_mask", torch.ones_like(ids))
        alens = inp["feature_attention_mask"].sum(1) if "feature_attention_mask" in inp else None
        pos, _ = rope.get_rope_index(ids, inp.get("image_grid_thw"), None, mask, False, alens, None)
        slots = []
        flat = ids[0]
        if images:
            out = visual()(inp["pixel_values"], grid_thw=inp["image_grid_thw"])
            rows, deep = out.pooler_output, out.deepstack_features
            where = (flat == cfg.image_token_id).nonzero().flatten().tolist()
            if len(where) != rows.shape[0]:
                raise ValueError("image tokens and image features differ")
            slots += [{"i": i, "embed": b64(rows[j]), "deepstack": [b64(d[j]) for d in deep]} for j, i in enumerate(where)]
        if audios:
            feats = inp["input_features"].permute(0, 2, 1)[inp["feature_attention_mask"].bool()].permute(1, 0)
            rows = audio()(feats.to(torch.bfloat16), feature_lens=alens, return_dict=True).last_hidden_state
            where = (flat == cfg.audio_token_id).nonzero().flatten().tolist()
            if len(where) != rows.shape[0]:
                raise ValueError("audio tokens and audio features differ")
            slots += [{"i": i, "embed": b64(rows[j]), "deepstack": []} for j, i in enumerate(where)]
        out = {"ids": flat.tolist(), "pos": pos[:, 0, :].T.long().tolist(), "sections": sections, "slots": slots}
    except Exception as e:
        out = {"error": type(e).__name__ + ": " + str(e)[:300]}
    sys.stdout.write(json.dumps(out) + "\n"); sys.stdout.flush()
"#;

/// The Qwen3-Omni encoders, started on first use and kept loaded.
pub struct Omni {
    pub python: PathBuf,
    /// The original Qwen3-Omni folder (config, processor files and safetensors shards).
    pub model: PathBuf,
    sidecar: Option<Sidecar>,
}

impl Omni {
    pub fn new(python: PathBuf, model: PathBuf) -> Self {
        Self { python, model, sidecar: None }
    }

    /// True when `dir` holds what the helper needs, every weight shard included (a download in
    /// progress has the index long before the shards).
    pub fn looks_ready(dir: &Path) -> bool {
        let files = ["config.json", "preprocessor_config.json", "chat_template.json"].iter().all(|f| dir.join(f).is_file());
        let shards = match std::fs::read_to_string(dir.join("model.safetensors.index.json")) {
            Ok(text) => serde_json::from_str::<Value>(&text).ok().and_then(|v| {
                let map = v["weight_map"].as_object()?;
                Some(!map.is_empty() && map.values().all(|f| f.as_str().is_some_and(|f| !f.contains(['/', '\\']) && !f.contains("..") && dir.join(f).is_file())))
            }),
            Err(_) => Some(dir.join("model.safetensors").is_file()),
        };
        files && shards == Some(true)
    }

    /// The original Qwen3-Omni folder in `dir`, if there is a complete one.
    pub fn find(dir: &Path) -> Option<PathBuf> {
        std::fs::read_dir(dir).ok()?.flatten().map(|e| e.path()).find(|d| {
            let omni = std::fs::read_to_string(d.join("config.json"))
                .ok()
                .and_then(|s| serde_json::from_str::<Value>(&s).ok())
                .is_some_and(|c| c["model_type"] == "qwen3_omni_moe");
            omni && Self::looks_ready(d)
        })
    }

    /// Like `prepare`, but asks `keep_going` every second. When it says no, this returns at once and
    /// the helper finishes in the background.
    pub fn prepare_watched(
        omni: &Arc<Mutex<Omni>>,
        messages: Vec<(String, String)>,
        images: Vec<Vec<u8>>,
        audio: Vec<Vec<u8>>,
        keep_going: &mut dyn FnMut() -> bool,
    ) -> Result<MmPrompt, String> {
        let (tx, rx) = std::sync::mpsc::channel();
        let omni = Arc::clone(omni);
        std::thread::spawn(move || {
            let mut omni = omni.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            let _ = tx.send(omni.prepare(&messages, &images, &audio));
        });
        loop {
            match rx.recv_timeout(Duration::from_secs(1)) {
                Ok(r) => return r,
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) if keep_going() => {}
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => return Err("Generation cancelled by client".into()),
                Err(e) => return Err(format!("the picture helper failed: {e}")),
            }
        }
    }

    /// Builds the engine prompt for `messages` (role, text), with images (PNG/JPEG bytes) and 16-bit
    /// mono WAV clips attached to the last message.
    pub fn prepare(&mut self, messages: &[(String, String)], images: &[Vec<u8>], audio: &[Vec<u8>]) -> Result<MmPrompt, String> {
        if self.sidecar.is_none() {
            let [least, most] = PICTURE_PIXELS.map(|p| p.to_string());
            self.sidecar = Some(Sidecar::start_script(&self.python, HELPER, &[self.model.as_os_str(), least.as_ref(), most.as_ref()])?);
        }
        let req = json!({
            "messages": messages.iter().map(|(r, c)| json!({ "role": r, "content": c })).collect::<Vec<_>>(),
            "images": images.iter().map(|i| base64_std::encode(i)).collect::<Vec<_>>(),
            "audio": audio.iter().map(|a| base64_std::encode(a)).collect::<Vec<_>>(),
        });
        let reply = self.sidecar.as_mut().ok_or("image helper missing")?.ask(&req);
        if reply.is_err() {
            self.sidecar = None;
        }
        parse_reply(&reply?)
    }
}

/// Standard base64 (with padding) for the request, which Python decodes with `b64decode`.
pub(crate) mod base64_std {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    pub fn encode(bytes: &[u8]) -> String {
        let url = super::b64url(bytes);
        let mut s: String = url.chars().map(|c| match c { '-' => char::from(T[62]), '_' => char::from(T[63]), c => c }).collect();
        while !s.len().is_multiple_of(4) {
            s.push('=');
        }
        s
    }
}

fn floats(v: &Value) -> Result<Vec<f32>, String> {
    let bytes = v.as_str().and_then(unb64url).ok_or("bad encoder row")?;
    let (rows, rest) = bytes.as_chunks::<4>();
    if !rest.is_empty() {
        return Err("encoder row is not f32".into());
    }
    Ok(rows.iter().map(|c| f32::from_le_bytes(*c)).collect())
}

/// The helper's reply as an engine prompt. The engine validates sizes against the model.
fn parse_reply(v: &Value) -> Result<MmPrompt, String> {
    if let Some(e) = v["error"].as_str() {
        return Err(format!("image/audio helper: {e}"));
    }
    let num = |x: &Value| x.as_u64().ok_or_else(|| "bad number in helper reply".to_string());
    let ids = v["ids"].as_array().ok_or("no ids")?.iter().map(|x| num(x).and_then(|n| u32::try_from(n).map_err(|e| e.to_string()))).collect::<Result<Vec<_>, _>>()?;
    let pos = v["pos"]
        .as_array()
        .ok_or("no positions")?
        .iter()
        .map(|p| match p.as_array().map(Vec::as_slice) {
            Some([t, h, w]) => Ok([num(t)? as usize, num(h)? as usize, num(w)? as usize]),
            _ => Err("a position needs three axes".to_string()),
        })
        .collect::<Result<Vec<_>, _>>()?;
    let sections = match v["sections"].as_array().map(Vec::as_slice) {
        Some([a, b, c]) => [num(a)? as usize, num(b)? as usize, num(c)? as usize],
        _ => return Err("bad M-RoPE sections".into()),
    };
    let mut slots = HashMap::new();
    for s in v["slots"].as_array().ok_or("no slots")? {
        let deepstack = s["deepstack"].as_array().ok_or("no deepstack")?.iter().map(floats).collect::<Result<Vec<_>, _>>()?;
        slots.insert(num(&s["i"])? as usize, MmSlot { embed: floats(&s["embed"])?, deepstack });
    }
    Ok(MmPrompt { ids, pos, sections, slots })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_helper_reply_parses_and_errors_surface() {
        let row = b64url(&[1.0f32, -2.5].iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>());
        let v = json!({ "ids": [5, 151655, 7], "pos": [[0,0,0],[1,1,2],[3,3,3]], "sections": [24,20,20],
                        "slots": [{ "i": 1, "embed": row, "deepstack": [row] }] });
        let mm = parse_reply(&v).unwrap();
        assert_eq!(mm.ids, vec![5, 151655, 7]);
        assert_eq!(mm.pos[1], [1, 1, 2]);
        assert_eq!(mm.slots[&1].embed, vec![1.0, -2.5]);
        assert_eq!(mm.slots[&1].deepstack.len(), 1);
        assert!(parse_reply(&json!({ "error": "ValueError: x" })).unwrap_err().contains("ValueError"));
        assert!(parse_reply(&json!({ "ids": [1], "pos": [[0,0]], "sections": [24,20,20], "slots": [] })).is_err());
        assert_eq!(base64_std::encode(b"\xfb\xff"), "+/8=");
        assert_eq!(base64_std::encode(b"abc"), "YWJj");
    }

    #[test]
    fn test_ready_needs_every_shard() {
        let dir = std::env::temp_dir().join(format!("sri-omni-ready-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        for f in ["config.json", "preprocessor_config.json", "chat_template.json"] {
            std::fs::write(dir.join(f), "{}").unwrap();
        }
        assert!(!Omni::looks_ready(&dir), "no weights");
        std::fs::write(dir.join("model.safetensors.index.json"), r#"{"weight_map":{"a":"m-1.safetensors","b":"m-2.safetensors"}}"#).unwrap();
        std::fs::write(dir.join("m-1.safetensors"), "x").unwrap();
        assert!(!Omni::looks_ready(&dir), "one shard still downloading");
        std::fs::write(dir.join("m-2.safetensors"), "x").unwrap();
        assert!(Omni::looks_ready(&dir));
        std::fs::write(dir.join("model.safetensors.index.json"), r#"{"weight_map":{"a":"../m-1.safetensors"}}"#).unwrap();
        assert!(!Omni::looks_ready(&dir), "shards stay in the folder");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Real model, picture and speech. Run with SRI_PYTHON, SRI_OMNI_MODEL (converted tefq dir),
    /// SRI_OMNI_DIR (original folder), SRI_OMNI_PNG and SRI_OMNI_WAV set, then
    /// `cargo test --release --lib omni::tests::live -- --ignored --nocapture`. Each env
    /// var's `_EXPECT` twin is a word the answer must contain.
    #[test]
    #[ignore]
    fn live_picture_and_speech() {
        use crate::tefq_engine::{TefqGenerateConfig, TefqLoadOptions, TefqMoeEngine};
        let var = |k: &str| std::env::var(k).unwrap_or_else(|_| panic!("set {k}"));
        let mut omni = Omni::new(var("SRI_PYTHON").into(), var("SRI_OMNI_DIR").into());
        assert!(Omni::looks_ready(&omni.model));
        let mut engine = TefqMoeEngine::load(var("SRI_OMNI_MODEL"), TefqLoadOptions::default()).unwrap();
        let cfg = TefqGenerateConfig { max_tokens: 48, greedy: true, temperature: 0.0, seed: 1 };
        for (file, question) in [("SRI_OMNI_PNG", "What text is written in this picture? Answer briefly."), ("SRI_OMNI_WAV", "What does the speaker say? Answer briefly.")] {
            let bytes = std::fs::read(var(file)).unwrap();
            let (images, audio) = if file.ends_with("PNG") { (vec![bytes], vec![]) } else { (vec![], vec![bytes]) };
            let t = std::time::Instant::now();
            let mm = omni.prepare(&[("user".into(), question.into())], &images, &audio).unwrap();
            let (n, slots, enc) = (mm.ids.len(), mm.slots.len(), t.elapsed());
            let res = engine.generate_multimodal(&mm, &cfg, None).unwrap();
            println!("{file}: {n} tokens ({slots} from the encoder, {enc:.1?}), prefill {:.1} tok/s: {}", res.telemetry.prefill_tok_per_sec, res.text.trim());
            let want = var(&format!("{file}_EXPECT")).to_lowercase();
            assert!(res.text.to_lowercase().contains(&want), "{file}: expected {want:?}");
        }
    }
}
