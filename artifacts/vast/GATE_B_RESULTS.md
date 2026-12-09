# Gate B results (Vast A100-SXM4-80GB)

Date: 2026-12-10 (JST session)

## Setup

- Recipe: ICAE soft_prompt + fact-biased identity residual (`identity_logit=8`)
- Soft tokens: 32
- Data: `data/digit_long/val_digit_only.jsonl` (n=16), `--max-tokens 8192`

## Results

| Backbone | Adapter | digit_em | exact_match | primary | ratio | vs zero Δdigit |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-0.5B | `adapter-icae-soft32-localmax.pt` | 0.75 | 0.0625 | 0.238 | ~96× | +0.75 |
| Qwen2.5-0.5B | `adapter-icae-soft128-localmax.pt` | 0.75 | 0.0 | 0.202 | ~24× | +0.75 |
| **Qwen2.5-1.5B** | **`adapter-icae-soft32-1p5b-localmax.pt`** | **0.9375** | **0.3125** | **0.477** | ~96× | **+0.9375** |

Short `digit_v2` (0.5B soft32) earlier: digit_em=0.875.

## Conclusion

- Length scale: fact recall holds under ~3k-token buried docs (trained ≫ zero).
- Soft width: 32→128 does not raise long digit_em (plateau 0.75 on 0.5B).
- Backbone scale: 0.5B→1.5B improves long digit_em 0.75→0.9375 and exact_match.

Recommended carry-forward: **1.5B soft32 localmax**.
