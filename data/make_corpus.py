"""Corpus with document / question / response for ICAE P0 (+ fact_lines for AE bias).

Mix of short (easy) and mid-length docs so local greedy digit_em can move before Vast.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


CITIES = (
    "Kyoto", "Osaka", "Nagoya", "Sapporo", "Fukuoka", "Sendai", "Kobe", "Yokohama",
    "Hiroshima", "Naha", "Kanazawa", "Matsuyama",
)
AGENTS = (
    "Haru", "Rin", "Sora", "Mei", "Kai", "Yui", "Ren", "Aoi", "Nao", "Kou", "Mika", "Tou",
)
PRODUCTS = (
    "cedar crate", "iron latch", "silk ribbon", "oak pallet", "brass seal", "linen wrap",
)


def filler_lines(n: int, seed: int) -> list[str]:
    rows = []
    for i in range(n):
        city = CITIES[(seed + i) % len(CITIES)]
        agent = AGENTS[(seed * 3 + i) % len(AGENTS)]
        product = PRODUCTS[(seed + 2 * i) % len(PRODUCTS)]
        rows.append(
            f"Log {i:03d}: agent {agent} checked a {product} at depot {city}; "
            f"status=ok batch={(seed + i) % 97}."
        )
    return rows


def place(fact: str, fillers: list[str], slot: str) -> list[str]:
    if slot == "start":
        return [fact] + fillers
    if slot == "middle":
        mid = max(1, len(fillers) // 2)
        return fillers[:mid] + [fact] + fillers[mid:]
    cut = max(0, len(fillers) - 3)
    return fillers[:cut] + [fact] + fillers[cut:]


def pack(document: str, question: str, response: str, fact_lines: list[str]) -> dict:
    prompt = (
        "<|im_start|>user\n"
        + document
        + "\n"
        + question
        + "<|im_end|>\n<|im_start|>assistant\n"
    )
    return {
        "document": document,
        "question": question,
        "response": response,
        "fact_lines": fact_lines,
        "prompt": prompt,
    }


def qa_example(idx: int, code: int, lines: int) -> dict:
    slot = ["start", "middle", "early_end"][idx % 3]
    fact = f"Record: the access code for the green locker is {code}."
    body = "\n".join(place(fact, filler_lines(lines, code), slot))
    question = "What is the access code for the green locker? Reply with only the three digits."
    return pack(body, question, f"{code}", [fact])


def recon_example(idx: int, code: int, lines: int) -> dict:
    city = CITIES[code % len(CITIES)]
    agent = AGENTS[(code // 3) % len(AGENTS)]
    product = PRODUCTS[(code // 5) % len(PRODUCTS)]
    day = (code % 28) + 1
    facts = [
        f"Record: the access code for the green locker is {code}.",
        f"Memo: lead agent {agent} sealed the {product} bound for {city}.",
        f"Note: shipment window closes on day {day}.",
    ]
    body = filler_lines(lines, code + 17)
    span = max(3, int(len(body) * 0.7))
    positions = sorted({0, span // 3, (2 * span) // 3})
    for fact, pos in zip(facts, positions):
        body.insert(min(pos, len(body)), fact)
    question = (
        "Rewrite the three buried records in order as: "
        "CODE=<digits>; AGENT=<name>; CITY=<city>; DAY=<number>."
    )
    response = f"CODE={code}; AGENT={agent}; CITY={city}; DAY={day}"
    return pack("\n".join(body), question, response, facts)


def build_rows() -> list[dict]:
    rows: list[dict] = []
    # Easy short docs (still >= ~64 tokens with ~10 log lines).
    for idx, code in enumerate(range(101, 141)):
        lines = 10 + (idx % 3)
        rows.append(qa_example(idx, code, lines))
        if idx % 2 == 0:
            rows.append(recon_example(idx, code + 400, lines + 4))
    # Mid-length (previous regime).
    for idx, code in enumerate(range(201, 261)):
        lines = 22 + (idx % 5) * 3
        rows.append(qa_example(idx + 100, code, lines))
        rows.append(recon_example(idx + 100, code + 300, lines))
    return rows


def build_digit_focus_rows() -> list[dict]:
    """Ultra-short docs, digit-only answers — Gate A push for local digit_em."""
    rows: list[dict] = []
    # Prefer almost-fact-only docs (few fillers) so soft=32–64 can carry digits.
    for idx, code in enumerate(range(100, 300)):
        lines = 4 + (idx % 3)
        rows.append(qa_example(idx, code, lines))
        if idx % 8 == 0:
            rows.append(recon_example(idx, code + 500, lines + 2))
    return rows


def build_long_rows() -> list[dict]:
    """Long buried-fact docs for Vast Gate B (compression stress / length scale)."""
    rows: list[dict] = []
    # ~80–140 filler lines ≈ mid-thousands of tokens with the Qwen tokenizer.
    for idx, code in enumerate(range(400, 460)):
        lines = 80 + (idx % 6) * 10
        rows.append(qa_example(idx, code, lines))
        if idx % 3 == 0:
            rows.append(recon_example(idx, code + 100, lines))
    # Extra-long tail for a harder held-out slice.
    for idx, code in enumerate(range(500, 520)):
        lines = 180 + (idx % 4) * 20
        rows.append(qa_example(idx + 200, code, lines))
    return rows


def _write_split(root: Path, rows: list[dict], prefix: str = "") -> dict:
    train, val = [], []
    for i, row in enumerate(rows):
        (val if i % 5 == 4 else train).append(row)
    train_name = f"{prefix}train.jsonl" if prefix else "train.jsonl"
    val_name = f"{prefix}val.jsonl" if prefix else "val.jsonl"
    for name, split in ((train_name, train), (val_name, val)):
        (root / name).write_text(
            "\n".join(json.dumps(row, ensure_ascii=False) for row in split) + "\n",
            encoding="utf-8",
        )
    return {"train": len(train), "val": len(val), "total": len(rows)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument(
        "--mode",
        choices=("mixed", "digit_focus", "both", "long"),
        default="mixed",
        help="mixed|digit_focus|both|long (Vast length-scale digit QA)",
    )
    args = parser.parse_args()
    root = args.out_dir or Path(__file__).resolve().parent
    root.mkdir(parents=True, exist_ok=True)
    report: dict = {"out_dir": str(root), "mode": args.mode}
    if args.mode in {"mixed", "both"}:
        rows = build_rows()
        stats = _write_split(root, rows)
        stats["easy_approx"] = sum(1 for r in rows if r["document"].count("\n") < 20)
        report["mixed"] = stats
    if args.mode in {"digit_focus", "both"}:
        rows = build_digit_focus_rows()
        # Write as digit_train/val when both; as train/val when digit_focus alone.
        if args.mode == "both":
            stats = _write_split(root, rows, prefix="digit_")
        else:
            stats = _write_split(root, rows)
        stats["digit_only"] = sum(1 for r in rows if str(r["response"]).isdigit())
        report["digit_focus"] = stats
    if args.mode == "long":
        rows = build_long_rows()
        stats = _write_split(root, rows)
        stats["digit_only"] = sum(1 for r in rows if str(r["response"]).isdigit())
        stats["mean_newlines"] = sum(r["document"].count("\n") for r in rows) / max(1, len(rows))
        report["long"] = stats
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
