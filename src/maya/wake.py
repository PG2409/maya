# Maya's wake-word helper: a small openWakeWord model on the processor listens for one word, then the
# command after it is recorded until silence. Run by app/wake.rs with isolated Python (-I); no speech
# model runs here. JSON lines both ways. It starts paused, and paused means the microphone is closed.
import sys, json, os, io, wave, queue, threading
from importlib.util import find_spec


def offline(event, args):
    # Whatever a package tries: sound never leaves this computer, and nothing is fetched.
    if event in ("socket.connect", "socket.getaddrinfo", "socket.sendto", "socket.sendmsg"):
        raise PermissionError("the wake-word helper has no network")


sys.addaudithook(offline)
out, sys.stdout = sys.stdout, sys.stderr  # a package that prints must not break the protocol


def say(event, **more):
    out.write(json.dumps({"event": event, **more}) + "\n")
    out.flush()


def give_up(message, again=False):
    say("error", message=message, again=again)
    os._exit(1)


path, word, limit = sys.argv[1], sys.argv[2], float(sys.argv[3])
missing = [m for m in ("numpy", "onnxruntime", "openwakeword", "sounddevice") if not (m in sys.modules or find_spec(m))]
if missing:
    give_up("The wake word needs Python packages that are not installed: " + ", ".join(missing) + ". Add them to the Python chosen in Settings, then save again")

RATE, STEP = 16000, 1280       # openWakeWord's own: 80 ms at a time
SEC = RATE / STEP
BEFORE = int(1.2 * SEC)        # kept from before the word was recognised: it holds the start of the command
WORD_TAIL = 2                  # pieces right after it that may still be the word itself
WAIT, SILENCE, MOST = 6 * SEC, 1.2 * SEC, 28 * SEC

own = {}  # the files openWakeWord needs beside the wake word's own; empty until its package is there
try:
    import numpy as np, sounddevice as sd
    from openwakeword.model import Model
    own = {"melspec_model_path": "melspectrogram.onnx", "embedding_model_path": "embedding_model.onnx"}
    beside = {k: os.path.join(os.path.dirname(path), f) for k, f in own.items()}
    model = Model(wakeword_models=[path], inference_framework="onnx", **{k: f for k, f in beside.items() if os.path.isfile(f)})
except Exception as e:
    # Looked for only now, so a version that keeps these files elsewhere still works.
    inside = {f for top in getattr(sys.modules.get("openwakeword"), "__path__", []) for _, _, files in os.walk(top) for f in files}
    lacks = [f for k, f in own.items() if not os.path.isfile(beside[k]) and f not in inside]
    if lacks:
        give_up("The wake word also needs openWakeWord's own " + " and ".join(lacks) + ". Maya downloads nothing: put them in " + os.path.dirname(path) + ", beside your wake-word model, then save again")
    give_up("The wake-word model did not load (" + type(e).__name__ + ": " + str(e)[:200] + ")")

todo = queue.Queue()
allowed, turns = False, 0      # `turns` rises with every pause, so a short one still drops what was recorded


def orders():
    global allowed, turns, limit
    for line in sys.stdin:
        try:
            c = json.loads(line)
            if c["cmd"] == "pause":
                allowed, turns = False, turns + 1
            elif c["cmd"] == "resume":
                allowed = True
            elif c["cmd"] == "set_threshold":
                limit = float(c["value"])
            elif c["cmd"] == "stop":
                break
        except (ValueError, KeyError, TypeError):
            continue
        todo.put(None)
    os._exit(0)  # Maya closed the pipe, or said stop


stream, seen = None, 0
before, clip, floor = [], None, 0.0025
after = loud = quiet = 0
begun = False


def close():
    global stream, clip
    if stream:
        stream.abort()
        stream.close()
        stream = None
        say("shut")
    before.clear()
    clip = None


def forget():
    # What the model still holds of the sound so far must not wake it now. Some versions' reset() clears
    # only the scores, not the sound; those get two seconds of silence instead.
    try:
        if hasattr(model.preprocessor, "reset"):
            return model.reset()
    except Exception:
        pass
    for _ in range(int(2 * SEC)):
        model.predict(np.zeros(STEP, dtype=np.int16))


def open_mic():
    global stream
    while not todo.empty():
        todo.get_nowait()
    forget()
    stream = sd.RawInputStream(samplerate=RATE, channels=1, dtype="int16", blocksize=STEP, callback=lambda data, *_: todo.put(bytes(data)))
    stream.start()
    say("open")


def as_wav(pieces):
    b = io.BytesIO()
    with wave.open(b, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(RATE)
        w.writeframes(b"".join(pieces))
    return b.getvalue()


def hear(piece):
    global clip, floor, after, loud, quiet, begun
    x = np.frombuffer(piece, dtype=np.int16)
    rms = float(np.sqrt(np.mean((x / 32768.0) ** 2)))
    if clip is None:
        # The room's own noise, as the page measures it: falls fast, rises slowly.
        floor = (floor + rms) / 2 if rms < floor else min(0.015, floor * 0.98 + rms * 0.02)
        before.append(piece)
        del before[:-BEFORE]
        score = max((float(v) for v in model.predict(x).values()), default=0.0)
        if score >= limit:
            say("wake", word=word, score=round(score, 3))
            clip, after, loud, quiet, begun = list(before), 0, 0, 0, False
        return
    clip.append(piece)
    after += 1
    loud = loud + 1 if after > WORD_TAIL and rms > max(0.01, min(0.045, floor * 2.5)) else 0
    begun = begun or loud >= 2
    quiet = quiet + 1 if rms < max(0.006, min(0.03, floor * 1.6)) else 0
    if begun and quiet >= SILENCE or len(clip) >= MOST:
        done, clip = clip, None
        say("command", wav_hex=as_wav(done).hex())
    elif not begun and after >= WAIT:
        clip = None
        say("nothing")
    if clip is None:
        before.clear()
        forget()


threading.Thread(target=orders, daemon=True).start()
say("ready")
while True:
    try:
        piece = todo.get(timeout=3 if stream else None)
    except queue.Empty:
        give_up("The microphone stopped sending sound. Check it in Windows sound settings", again=True)
    try:
        if stream and (not allowed or seen != turns):
            close()
        seen = turns
        if allowed and not stream:
            open_mic()
        elif stream and piece:
            hear(piece)
    except Exception as e:
        give_up("The microphone did not open (" + type(e).__name__ + ": " + str(e)[:200] + ")", again=True)
