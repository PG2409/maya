"""Speed check for Maya's own engine. Reads the model, changes nothing: uses.json is put back.

  python 2026-12-25-maya-v2-speed.py --model C:/onep/models/qwen3_30b_tefq
  python 2026-12-25-maya-v2-speed.py --model ... --exe OLD.exe --exe NEW.exe --rounds 3

With two --exe it runs them in turns, so both meet the same conditions, and prints the difference.
Close Maya and other programs that use the graphics card first. One round of the 30B takes about 30 s.
"""
import argparse, ctypes, http.client, json, os, pathlib, re, statistics, subprocess, tempfile, threading, time
from ctypes import wintypes

PORT = 18977
NOTES = " ".join(
    f"Item {i}: the store in town {i} sold {i * 7 % 53} lamps and {i * 11 % 47} chairs, and the manager asked for {i % 5 + 1} more shelves."
    for i in range(1, 17)
)
ASK = ["Write a short summary of these notes.", "Which town sold the most chairs? Explain how you found it.", "Write a short summary of these notes."]


class Counters(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
        (n, ctypes.c_size_t) for n in ("peak_ws", "ws", "a", "b", "c", "d", "private", "peak_private")]


def peak_ram(handle):
    m = Counters()
    m.cb = ctypes.sizeof(m)
    ctypes.windll.psapi.GetProcessMemoryInfo(wintypes.HANDLE(handle), ctypes.byref(m), m.cb)
    return m.peak_ws >> 20


def ask(question, tokens):
    body = json.dumps({"model": "maya", "messages": [{"role": "user", "content": NOTES + "\n\n" + question}],
                       "max_tokens": tokens, "temperature": 0, "stream": True})
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=300)
    began, first, text, n = time.time(), None, "", 0
    c.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
    r = c.getresponse()
    if r.status != 200:
        raise SystemExit(f"{r.status}: {r.read()[:300]}")
    for line in r:
        line = line.decode("utf8", "replace").strip()
        if line.startswith("data: {"):
            piece = (json.loads(line[6:]).get("choices") or [{}])[0].get("delta", {}).get("content")
            if piece:
                first = first or time.time()
                text += piece
                n += 1
    if n < 2:
        raise SystemExit("the model gave no answer")
    took = time.time() - first
    return first - began, (n - 1) / took, text, n - 1, took


def one_run(exe, model, tokens):
    uses = pathlib.Path(model, "uses.json")
    before = uses.read_bytes() if uses.is_file() else None
    pack = pathlib.Path(model, "experts.tefq")
    m = json.loads(pathlib.Path(model, "manifest.json").read_text("utf8"))
    expert_mb = pack.stat().st_size / (m["num_layers"] * m["num_experts"]) / 1e6
    env = dict(os.environ, SRI_PROFILE="1")
    env.pop("SRI_API_KEY", None)
    vram, done = [0], threading.Event()

    def watch():
        while not done.wait(0.5):
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
            vram[0] = max([vram[0]] + [int(x) for x in out.split() if x.isdigit()])

    with tempfile.TemporaryFile("w+") as log:
        p = subprocess.Popen([exe, "serve", "--model", model, "--port", str(PORT)], stdout=log, stderr=log, env=env)
        threading.Thread(target=watch, daemon=True).start()
        try:
            began = time.time()
            while True:
                if p.poll() is not None or time.time() - began > 180:
                    log.seek(0)
                    raise SystemExit("the server did not start:\n" + log.read()[-800:])
                try:
                    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=3)
                    c.request("GET", "/v1/models")
                    c.getresponse().read()
                    break
                except OSError:
                    time.sleep(0.3)
            got = [ask(q, tokens) for q in ASK]
            ram = peak_ram(int(p._handle))
        finally:
            done.set()
            p.terminate()
            p.wait()
            if before is not None:
                uses.write_bytes(before)
        log.seek(0)
        decode = re.findall(r"\[PROF:decode\] tokens=(\d+).*?cold_io=[\d.]+ms/(\d+)", log.read())
    disk = [int(c) * expert_mb / int(t) for t, c in decode]
    return {"first word, fresh start (s)": got[0][0], "first word, later (s)": got[1][0],
            "tokens/s, question 1": got[0][1], "tokens/s, question 2": got[1][1], "tokens/s, question 3": got[2][1],
            "tokens/s, all questions": sum(g[3] for g in got) / sum(g[4] for g in got),
            "disk MB/token, question 2": disk[1] if len(disk) > 1 else 0.0,
            "card peak (MiB)": vram[0], "RAM peak (MiB)": ram}, [g[2] for g in got]


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--model", required=True)
    a.add_argument("--exe", action="append")
    a.add_argument("--rounds", type=int, default=1)
    a.add_argument("--tokens", type=int, default=64, help="answer length; use 256 for a fast model")
    a = a.parse_args()
    root = pathlib.Path(__file__).resolve().parents[3]
    exes = [str(pathlib.Path(e).resolve()) for e in a.exe or [root / "target" / "release" / "sri.exe"]]
    rows, texts = [[] for _ in exes], []
    for _ in range(a.rounds):
        for e, row in zip(exes, rows):
            numbers, text = one_run(e, a.model, a.tokens)
            row.append(numbers)
            texts.append(text)
    for key in rows[0][0]:
        mid = [statistics.median(r[key] for r in row) for row in rows]
        change = f"   {100 * (mid[1] / mid[0] - 1):+.0f}%" if len(mid) == 2 and mid[0] else ""
        print(f"{key:30}" + "".join(f"{m:12.2f}" for m in mid) + change)
    print("same text every time:", all(t == texts[0] for t in texts) and texts[0][0] == texts[0][2])


if __name__ == "__main__":
    main()
