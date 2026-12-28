# Maya's speech-to-text helper: Whisper on the CPU (the graphics card holds the language model).
# One JSON line in, one out. Run by voice.rs with isolated Python; it opens no connection.
#
# Whisper normally reads a 30 s window however short the clip, and once more to find the language.
# Here the window follows the clip and is read once, with whole-number weights: on an i7-14700HX a
# 5 s sentence takes about 1 s instead of 16, and 2.7 GB instead of 7.6.
import sys, json, io, wave, gc
import numpy as np, torch
import torch.nn.functional as F
from transformers import WhisperForConditionalGeneration, WhisperProcessor

try:
    import torch.ao.nn.quantized.dynamic as small
except ImportError:
    small = None  # a newer torch without it: right, only slower and larger

RATE, WINDOW = 16000, 30          # Whisper's own
SHORTEST = 10                     # seconds; with less around a short clip it repeats itself
torch.set_num_threads(min(8, torch.get_num_threads() or 4))
torch.set_grad_enabled(False)
proc = WhisperProcessor.from_pretrained(sys.argv[1], local_files_only=True)
model = WhisperForConditionalGeneration.from_pretrained(sys.argv[1], torch_dtype=torch.float16, local_files_only=True).eval()


def shrink(module):
    # One layer at a time, so the full-size copy of the model never exists.
    for name, child in module.named_children():
        if isinstance(child, torch.nn.Linear) and name != "proj_out":
            child.float().qconfig = torch.ao.quantization.default_dynamic_qconfig
            setattr(module, name, small.Linear.from_float(child))
        else:
            shrink(child)


if small:
    shrink(model)
model.float()
gc.collect()
enc, dec, cfg = model.model.encoder, model.model.decoder, model.generation_config
START, END = model.config.decoder_start_token_id, model.config.eos_token_id
SILENT = torch.tensor([t for t in (cfg.suppress_tokens or []) if t >= 0], dtype=torch.long)
# A model for English only has no language or task words.
LANGS = getattr(cfg, "lang_to_id", None) or {}


def read_sound(x, seconds):
    mel = proc.feature_extractor(x, sampling_rate=RATE, return_tensors="pt").input_features
    n = min(WINDOW, seconds) * 50
    h = F.gelu(enc.conv2(F.gelu(enc.conv1(mel[:, :, : n * 2])))).permute(0, 2, 1) + enc.embed_positions.weight[:n]
    for layer in enc.layers:
        h = layer(h, None)
        h = h[0] if isinstance(h, tuple) else h
    return enc.layer_norm(h)


def write(sound, most):
    lang, ids = None, [START]
    if LANGS:
        first = model.proj_out(dec(input_ids=torch.tensor([ids]), encoder_hidden_states=sound).last_hidden_state)[0, -1]
        names = list(LANGS)
        lang = names[int(first[torch.tensor([LANGS[n] for n in names])].argmax())]
        ids += [LANGS[lang], cfg.task_to_id["transcribe"]]
    ids.append(cfg.no_timestamps_token_id)
    out, past, step = [], None, torch.tensor([ids])
    while len(out) < most:
        r = dec(input_ids=step, encoder_hidden_states=sound, past_key_values=past, use_cache=True)
        past, scores = r.past_key_values, model.proj_out(r.last_hidden_state[:, -1])[0]
        scores[SILENT] = -1e9
        token = int(scores.argmax())
        if token == END:
            break
        out.append(token)
        step = torch.tensor([[token]])
    return proc.tokenizer.decode(out, skip_special_tokens=True).strip(), lang


def repeats(text):
    # The same three or more words twice in a row: people rarely do that, a lost Whisper always does.
    w = "".join(c for c in text.lower() if c.isalnum() or c == " ").split()
    return any(w[i : i + n] == w[i + n : i + 2 * n] for n in range(3, len(w) // 2 + 1) for i in range(len(w) - 2 * n + 1))


def hear(x):
    seconds = len(x) / RATE
    most = int(30 + seconds * 10)
    window = max(SHORTEST, int(seconds * 1.5) + 1)
    text, lang = write(read_sound(x, window), most)
    if window < WINDOW and repeats(text):
        text, lang = write(read_sound(x, WINDOW), most)
    return text, lang


def names():
    from transformers.models.whisper.tokenization_whisper import LANGUAGES
    return LANGUAGES


NAMES = names()
sys.stdout.write(json.dumps({"ready": True}) + "\n"); sys.stdout.flush()
for line in sys.stdin:
    try:
        raw = bytes.fromhex(json.loads(line)["wav_hex"])
        with wave.open(io.BytesIO(raw)) as w:
            if w.getsampwidth() != 2 or w.getnchannels() != 1:
                raise ValueError("need 16-bit mono WAV")
            rate = w.getframerate()
            if rate <= 0:
                raise ValueError("invalid sample rate")
            if w.getnframes() > rate * 60:
                raise ValueError("clip longer than 60 s")
            x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
        if rate != RATE:
            x = np.interp(np.arange(0, len(x), rate / RATE), np.arange(len(x)), x).astype(np.float32)
        said, language = [], None
        # Longer than one window: cut at the quietest moment near its end, never in the middle of a word.
        while len(x):
            cut = len(x)
            if cut > (WINDOW - 1) * RATE:
                near = range(20 * RATE, (WINDOW - 1) * RATE, RATE // 10)
                cut = min(near, key=lambda i: float(np.abs(x[i : i + RATE // 5]).mean()))
            text, lang = hear(x[:cut])
            said.append(text)
            language = language or (NAMES.get(lang.strip("<|>")) if lang else "english")
            x = x[cut:]
        out = {"text": " ".join(t for t in said if t), "language": language}
    except Exception as e:
        out = {"error": type(e).__name__ + ": " + str(e)[:200]}
    sys.stdout.write(json.dumps(out) + "\n"); sys.stdout.flush()
