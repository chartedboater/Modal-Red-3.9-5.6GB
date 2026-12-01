"""Build an uncensored LookAtMyQuant Inkling-2-Mini split model: upstream files byte-identical + residual ablation.

usage: python -I build_ablated.py <upstream_dir> <upstream_api_json> <lora.gguf> <out_dir>

- verifies every upstream file against the Hub's LFS sha256 (or git blob size for small files),
- extracts the rank-1 abliteration LoRA's per-layer unit directions and asserts its structure
  (one shared `lora_b` per layer across attn_output and all 128 experts; unit norm),
- hard-links the upstream files into <out_dir>, writes `ablation.safetensors`, and a `split.json` that declares it.
"""
import hashlib, json, os, shutil, sys
from pathlib import Path

import numpy as np
import gguf
from safetensors.numpy import save_file

UP_REPO = "shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-3.9-5.6GB"
LORA_REPO = "AtomicChat/Inkling-2-Mini-Uncensored-GGUF"
LORA_FILE = "Inkling-2-Mini-Uncensored-LoRA.gguf"
FORMAT = "residual-writer-projection-v1"
SITES = ["embed", "attn_out", "moe_out", "l18_out"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    up, api_json, lora_path, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
    api = json.loads(api_json.read_text())
    up_rev = api["sha"]

    # 1. Verify upstream files.
    files = {s["rfilename"]: s for s in api["siblings"]}
    for name, s in sorted(files.items()):
        p = up / name
        assert p.is_file(), f"missing upstream file {name}"
        assert p.stat().st_size == s["size"], f"{name}: size {p.stat().st_size} != {s['size']}"
        if s.get("lfs"):
            got = sha256(p)
            assert got == s["lfs"]["sha256"], f"{name}: sha256 mismatch"
    print(f"verified {len(files)} upstream files at {UP_REPO}@{up_rev} (LFS sha256 + sizes)")

    # 2. Extract and check the LoRA.
    r = gguf.GGUFReader(str(lora_path))
    kv = {k: f.contents() for k, f in r.fields.items() if not k.startswith("GGUF.")}
    assert kv["general.type"] == "adapter" and kv["adapter.type"] == "lora", kv.get("general.type")
    assert int(kv["atomic.abliterate.rank"]) == 1 and float(kv["adapter.lora_alpha"]) == 1.0
    T = {t.name: np.asarray(t.data, dtype=np.float64) for t in r.tensors}
    cfg = json.loads((up / "config.json").read_text())["text_config"]
    H, L, E = cfg["hidden_size"], cfg["num_hidden_layers"], cfg["n_routed_experts"]
    expected = {f"blk.{i}.{w}.weight.lora_{ab}" for i in range(L) for w in ("attn_output", "ffn_down_exps") for ab in "ab"}
    expected |= {"token_embd.weight.lora_a", "token_embd.weight.lora_b"}
    assert set(T) == expected, f"unexpected LoRA tensors: {sorted(set(T) ^ expected)[:6]}"
    dirs = {}
    worst_shared = 0.0
    for i in range(L):
        b_attn = T[f"blk.{i}.attn_output.weight.lora_b"].reshape(-1)
        b_exp = T[f"blk.{i}.ffn_down_exps.weight.lora_b"].reshape(E, H)
        assert b_attn.shape == (H,)
        n = np.linalg.norm(b_attn)
        assert abs(n - 1.0) < 1e-6, f"layer {i}: |lora_b| = {n}"
        d = b_attn / n
        dev = np.abs(b_exp - b_attn[None, :]).max()
        worst_shared = max(worst_shared, float(dev))
        assert dev < 1e-6, f"layer {i}: expert lora_b differs from attn lora_b by {dev}"
        dirs[f"layers.{i}.direction"] = d.astype(np.float32)
    eb = T["token_embd.weight.lora_b"].reshape(-1)
    assert eb.shape == (H,) and abs(np.linalg.norm(eb) - 1.0) < 1e-6
    dirs["embed.direction"] = (eb / np.linalg.norm(eb)).astype(np.float32)
    print(f"LoRA: {L} layer directions shared by attn_output + {E} experts (max deviation {worst_shared:.2e}), 1 embedding direction")

    lora_sha = sha256(lora_path)
    meta = {
        "format": FORMAT,
        "sites": ",".join(SITES),
        "upstream": f"{UP_REPO}@{up_rev}",
        "lora": f"{LORA_REPO}:{LORA_FILE}",
        "lora_sha256": lora_sha,
        "lora_name": str(kv.get("general.name")),
        "lora_directions_sha256": str(kv.get("atomic.abliterate.directions_sha256")),
        "derivation": "direction = lora_b (unit); lora_a == -W^T lora_b (directional ablation), applied as y - d(d.y)",
    }

    # 3. Assemble the output folder.
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for name in sorted(files):
        if name in ("split.json", "README.md"):
            continue
        dst = out / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        os.link(up / name, dst)
    save_file(dirs, str(out / "ablation.safetensors"), metadata=meta)

    split = json.loads((up / "split.json").read_text())
    assert split["format"] == "inkling2-split-v2" and "ablation" not in split
    new_split = {}
    for k, v in split.items():
        new_split[k] = v
        if k == "source":
            new_split["derived_from"] = f"{UP_REPO}@{up_rev}"
    new_split["ablation"] = {
        "format": FORMAT,
        "file": "ablation.safetensors",
        "sites": SITES,
        "source": f"{LORA_REPO}:{LORA_FILE}",
        "source_sha256": lora_sha,
        "note": "Rank-1 abliteration LoRA applied exactly as a run-time projection y - d(d.y) at each residual writer; "
                "requires a runtime that implements split.json `ablation` (stock runtimes ignore it and run the original model).",
    }
    (out / "split.json").write_text(json.dumps(new_split, separators=(",", ":")))
    # Sanity: the only change to split.json is the two added keys.
    reread = json.loads((out / "split.json").read_text())
    assert {k: v for k, v in reread.items() if k not in ("ablation", "derived_from")} == split
    print(f"wrote {out} ({sum(1 for _ in out.iterdir())} files); ablation.safetensors sha256 {sha256(out / 'ablation.safetensors')}")


if __name__ == "__main__":
    main()
