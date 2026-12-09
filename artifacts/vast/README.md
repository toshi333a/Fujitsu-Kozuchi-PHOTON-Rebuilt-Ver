# Vast Gate B bundle

- `adapter-icae-soft32-localmax.pt` — recommended (≈4.4×, digit_em≈0.875 on digit_v2)
- Code on branch `feat/photon-adapter-hpc-vast` (fact-biased identity residual)

## On Vast

```bash
cd /workspace/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver
git pull
mkdir -p .photon models
cp artifacts/vast/adapter-icae-soft32-localmax.pt .photon/

# GGUF (name may vary; check ls)
pip install -U huggingface_hub
huggingface-cli download Qwen/Qwen2.5-0.5B-Instruct-GGUF --local-dir models/qwen-gguf
# pick an fp16/Q8 gguf and symlink:
# ln -sf models/qwen-gguf/<file>.gguf models/qwen2.5-0.5b-instruct-fp16.gguf

PYTHONPATH=. python tests/adapter_bench.py \
  --gguf models/qwen2.5-0.5b-instruct-fp16.gguf \
  --adapter .photon/adapter-icae-soft32-localmax.pt \
  --validation data/digit_v2/val.jsonl --limit 16
```
