#!/usr/bin/env python3
"""Controlled ~512K-token cold prefill, needle retrieval, 512K-depth decode, and cached-prefix repeat benchmark."""
import json, subprocess, sys, time, urllib.request, uuid

BASE = sys.argv[1].rstrip("/") if len(sys.argv) > 1 else "http://127.0.0.1:8000"
MODEL = sys.argv[2] if len(sys.argv) > 2 else "qwen4-35b-a3b-nvfp4"
OUT = sys.argv[3] if len(sys.argv) > 3 else "results/bench_512k_tp8_df7.json"

FILL = [
    "The quick brown fox jumps over the lazy dog near the riverbank at dawn. ",
    "A courier crossed the old stone bridge with a parcel of maps and a lantern. ",
    "Rain tapped on the greenhouse roof while the tomatoes ripened in neat rows. ",
    "The engineer logged each reading twice before the night shift took over. ",
]

def build_doc(target_tokens: int, nonce: str, code: str, room: str) -> str:
    # ~15.1 Qwen4 tokens per sentence -> ~34,800 sentences for ~525,000 tokens
    reps = int(target_tokens / 15.05)
    half = reps // 2
    first_half = "".join(FILL[i % 4] for i in range(half))
    second_half = "".join(FILL[(half + i) % 4] for i in range(reps - half))
    needle = f"\nNote for the archive: the catalog reference label is {code} and the reading room is number {room}.\n"
    return f"[Document-ID: {nonce}]\n" + first_half + needle + second_half

def stream_req(prompt: str, max_tokens: int):
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "reasoning_effort": "none",
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        BASE + "/v1/chat/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    first = last = None
    parts = []
    usage = {}
    with urllib.request.urlopen(req, timeout=1800) as r:
        for line in r:
            line = line.strip()
            if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]":
                continue
            ev = json.loads(line[5:].strip())
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices") or []:
                c = (ch.get("delta") or {}).get("content") or ""
                if c:
                    now = time.perf_counter()
                    if first is None:
                        first = now
                    last = now
                    parts.append(c)
    text = "".join(parts)
    ptoks = usage.get("prompt_tokens", 0)
    ctoks = usage.get("completion_tokens", len(parts))
    ttft = round(first - t0, 3) if first else None
    prefill_tps = round(ptoks / (first - t0), 1) if (first and ptoks) else None
    decode_tps = round((ctoks - 1) / (last - first), 2) if (first and last and last > first and ctoks > 1) else None
    return {
        "prompt_tokens": ptoks,
        "completion_tokens": ctoks,
        "ttft_s": ttft,
        "prefill_tok_s": prefill_tps,
        "decode_tok_s": decode_tps,
        "total_s": round(time.perf_counter() - t0, 3),
        "text": text,
    }

# Warmup small request
stream_req("Say ready.", 8)

# Drop cold host page cache
dropped = subprocess.run(["sudo", "-n", "sh", "-c", "sync; echo 3 > /proc/sys/vm/drop_caches"]).returncode == 0

nonce = uuid.uuid4().hex
code = f"EMERALD-FALCON-{nonce[:4].upper()}-91"
room = "742"
doc = build_doc(526000, nonce, code, room)

print("1) Running cold ~512K needle + 256-token decode...", flush=True)
q1 = (
    doc
    + "\n\nFirst state the exact catalog reference label and reading room number from the archive note, "
    + "then write a detailed 200-word technical explanation of why hybrid linear Gated DeltaNet plus sparse indexed attention scales cleanly to 512K+ tokens."
)
r_cold = stream_req(q1, 280)
r_cold["dropped_caches"] = dropped
r_cold["needle_ok"] = (code in r_cold["text"]) and (room in r_cold["text"])
print(json.dumps({k: v for k, v in r_cold.items() if k != "text"}, indent=2), flush=True)
print("Reply preview:", r_cold["text"][:300], flush=True)

print("2) Running cached-prefix ~512K follow-up turn (same 512K document, new question)...", flush=True)
q2 = (
    doc
    + "\n\nRepeat the catalog reference label and reading room number from the archive note, then write a concise Python function implementing binary search with docstring and 3 assertions."
)
r_cached = stream_req(q2, 280)
r_cached["needle_ok"] = (code in r_cached["text"]) and (room in r_cached["text"])
print(json.dumps({k: v for k, v in r_cached.items() if k != "text"}, indent=2), flush=True)
print("Reply preview:", r_cached["text"][:300], flush=True)

out = {"cold_512k": r_cold, "cached_512k_followup": r_cached}
json.dump(out, open(OUT, "w"), indent=2)
print("Saved to", OUT)
