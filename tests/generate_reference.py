"""Generate tiny GGUF + logits using an independent dense sequence implementation.
Python standard library only; generated fixtures are committed, so builds need no Python.
Run from any directory: python tests/generate_reference.py
"""
import math
import random
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "fixtures"
H, HEADS, KV_HEADS, D, FF, VOCAB, LAYERS, LOOPS = 4, 4, 2, 2, 8, 5, 2, 2
EPS, BASE = 1e-5, 10000.0
rng = random.Random(20261222)
weights = {}

def matrix(name, cols, rows):
    w = [[rng.uniform(-0.6, 0.6) for _ in range(cols)] for _ in range(rows)]
    weights[name] = ([cols, rows], [v for row in w for v in row])
    return w

def vector(name):
    w = [rng.uniform(0.7, 1.3) for _ in range(H)]
    weights[name] = ([H], w)
    return w

embedding = matrix("token_embd.weight", H, VOCAB)
output = matrix("output.weight", H, VOCAB)
final_norm = vector("output_norm.weight")
layers = []
for i in range(LAYERS):
    prefix = f"blk.{i}."
    layers.append({
        "norm_a": vector(prefix + "attn_norm.weight"),
        "q": matrix(prefix + "attn_q.weight", H, HEADS * D),
        "k": matrix(prefix + "attn_k.weight", H, KV_HEADS * D),
        "v": matrix(prefix + "attn_v.weight", H, KV_HEADS * D),
        "o": matrix(prefix + "attn_output.weight", HEADS * D, H),
        "norm_f": vector(prefix + "ffn_norm.weight"),
        "gate": matrix(prefix + "ffn_gate.weight", H, FF),
        "up": matrix(prefix + "ffn_up.weight", H, FF),
        "down": matrix(prefix + "ffn_down.weight", FF, H),
    })

# Reference reads the exact serialized F32 weights, then computes in Python doubles.
def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]
for _, values in weights.values():
    for i in range(len(values)):
        values[i] = f32(values[i])
# Matrices hold separate rows; update them from the stored flattened values.
embedding = [weights["token_embd.weight"][1][i*H:(i+1)*H] for i in range(VOCAB)]
output = [weights["output.weight"][1][i*H:(i+1)*H] for i in range(VOCAB)]
for i, layer in enumerate(layers):
    for key, tensor_name in {"q":"attn_q", "k":"attn_k", "v":"attn_v", "o":"attn_output", "gate":"ffn_gate", "up":"ffn_up", "down":"ffn_down"}.items():
        shape, data = weights[f"blk.{i}.{tensor_name}.weight"]
        layer[key] = [data[j*shape[0]:(j+1)*shape[0]] for j in range(shape[1])]

def norm(x, w):
    scale = 1 / math.sqrt(sum(v*v for v in x) / len(x) + EPS)
    return [v * scale * weight for v, weight in zip(x, w)]

def mv(w, x):
    return [sum(a*b for a, b in zip(row, x)) for row in w]

def rotate(x, position):
    y = x.copy()
    for head in range(len(x) // D):
        for j in range(0, D, 2):
            angle = position * BASE ** (-j / D)
            c, s = math.cos(angle), math.sin(angle)
            a, b = x[head*D+j:head*D+j+2]
            y[head*D+j:head*D+j+2] = [a*c-b*s, a*s+b*c]
    return y

def forward_sequence(tokens):
    # Layer-major batched causal attention, independent of the C++ token-major KV path.
    hidden = [embedding[t].copy() for t in tokens]
    for loop in range(LOOPS):
        for layer in layers:
            n = [norm(x, layer["norm_a"]) for x in hidden]
            q = [rotate(mv(layer["q"], x), t) for t, x in enumerate(n)]
            k = [rotate(mv(layer["k"], x), t) for t, x in enumerate(n)]
            v = [mv(layer["v"], x) for x in n]
            result = []
            for t in range(len(tokens)):
                heads = []
                for h in range(HEADS):
                    kh = h // (HEADS // KV_HEADS)
                    scores = [sum(q[t][h*D+j]*k[p][kh*D+j] for j in range(D))/math.sqrt(D) for p in range(t+1)]
                    probabilities = [math.exp(s-max(scores)) for s in scores]
                    total = sum(probabilities)
                    heads.extend(sum(probabilities[p]/total*v[p][kh*D+j] for p in range(t+1)) for j in range(D))
                residual = [a+b for a, b in zip(hidden[t], mv(layer["o"], heads))]
                nff = norm(residual, layer["norm_f"])
                gate, up = mv(layer["gate"], nff), mv(layer["up"], nff)
                activated = [a/(1+math.exp(-a))*b for a, b in zip(gate, up)]
                result.append([a+b for a, b in zip(residual, mv(layer["down"], activated))])
            hidden = result
        if loop + 1 < LOOPS:
            hidden = [norm(x, final_norm) for x in hidden]
    return [mv(output, norm(x, final_norm)) for x in hidden]

def string(s):
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b

meta = {"general.architecture": (8, "nanbeige")}
for key, value in {
    "embedding_length": H, "block_count": LAYERS, "num_loops": LOOPS,
    "attention.head_count": HEADS, "attention.head_count_kv": KV_HEADS,
    "attention.key_length": D, "attention.value_length": D,
    "rope.dimension_count": D, "feed_forward_length": FF, "vocab_size": VOCAB,
    "context_length": 16,
}.items():
    meta["nanbeige." + key] = (4, value)
meta["nanbeige.attention.layer_norm_rms_epsilon"] = (6, EPS)
meta["nanbeige.rope.freq_base"] = (6, BASE)
meta["nanbeige.skip_loop_final_norm"] = (7, False)
blob = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(weights), len(meta)))
for name, (typ, value) in meta.items():
    blob += string(name) + struct.pack("<I", typ)
    blob += string(value) if typ == 8 else struct.pack({4:"<I",6:"<f",7:"<?"}[typ], value)
data = bytearray()
for name, (shape, values) in weights.items():
    blob += string(name) + struct.pack("<I", len(shape)) + struct.pack("<"+"Q"*len(shape), *shape)
    blob += struct.pack("<IQ", 0, len(data))
    data += struct.pack("<"+"f"*len(values), *values)
    data += b"\0" * (-len(data) % 32)
blob += b"\0" * (-len(blob) % 32)
ROOT.mkdir(exist_ok=True)
(ROOT / "tiny-nanbeige.gguf").write_bytes(blob + data)
tokens = [0, 1, 3]
logits = forward_sequence(tokens)
(ROOT / "tiny-logits.txt").write_text("\n".join(str(token)+" "+" ".join(f"{x:.12g}" for x in row) for token, row in zip(tokens, logits))+"\n",encoding="utf-8")
print("Generated tiny 2-layer x 2-loop GQA reference:", ROOT)
