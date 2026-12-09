# Vast Gate B bundle

## Checkpoints

| File | Backbone | Notes |
| --- | --- | --- |
| `adapter-icae-soft32-localmax.pt` | 0.5B | short digit_v2 digit_em≈0.875 |
| `adapter-icae-soft128-localmax.pt` | 0.5B | long digit plateau ≈0.75 (same as soft32) |
| `adapter-icae-soft32-1p5b-localmax.pt` | **1.5B** | **recommended**; long digit_em≈0.9375 |

See `GATE_B_RESULTS.md` for the measurement table.

## Reproduce 1.5B long digit-only

```bash
cd /workspace/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver
git pull origin feat/photon-adapter-hpc-vast
mkdir -p .photon models
cp artifacts/vast/adapter-icae-soft32-1p5b-localmax.pt .photon/

# GGUF if missing (~3.6GB)
python - <<'PY'
from huggingface_hub import hf_hub_download
print(hf_hub_download(
    "Qwen/Qwen2.5-1.5B-Instruct-GGUF",
    "qwen2.5-1.5b-instruct-fp16.gguf",
    local_dir="models",
))
PY

PYTHONPATH=. python tests/adapter_bench.py \
  --gguf models/qwen2.5-1.5b-instruct-fp16.gguf \
  --adapter .photon/adapter-icae-soft32-1p5b-localmax.pt \
  --validation data/digit_long/val_digit_only.jsonl \
  --max-tokens 8192 --limit 16
```
