#!/usr/bin/env python
"""Qwen-Drive VLM 의 MLX 변환본을 같은 사진·질문으로 대조한다 (기준 = bf16).

무엇을 재나
- 답이 기준(bf16)과 얼마나 같은가 — 글자 단위 일치율, 완전 일치 수
- 타언어 문자가 끼는가 — 영어 답의 한자·가나·한글·키릴, 한국어 답의 한자·가나·키릴
- 반복 루프 — 같은 4단어 묶음이 5번 이상
- 속도·피크 메모리 — mlx_vlm 이 돌려주는 값. DTO Driver 가 켜져 있던 행은 app_running 으로 표시

디코딩은 앱(dto-driver/app.py)과 같다: apply_chat_template(enable_thinking=False) + temperature 0.
greedy 라 답은 결정적이다. 속도만 순서 효과가 있어서 패스 B 를 역순으로 한 번 더 돈다.

합격 기준 (돌리기 전에 정한 것 — 결과를 보고 바꾸지 않는다)
1. 타언어 문자가 낀 답 수 ≤ 기준 + 1
2. 반복 루프 0건
3. 짧은 위험 한 줄(en_short)을 사진과 대조해 기준보다 새로 틀린 것이 없다 (사람/Claude 가 눈으로)

    ~/mlx-env/bin/python mlx/eval_quant_vqa.py --ref bf16 \
        --variant bf16=hf/Qwen-Drive-1.0-4B-VLM-mlx-bf16 --variant 8bit=hf/...-8bit \
        --image a.jpg --image b.jpg --out hf/eval/run
"""

from __future__ import annotations

import argparse
import difflib
import gc
import json
import re
import socket
import statistics
import time
from collections import Counter
from pathlib import Path

QUESTIONS = [
    ("en_long",
     "Describe this driving scene in detail: the road layout, the traffic participants and where they are "
     "relative to the ego vehicle, any traffic signs or signals, and what the ego vehicle should do next and why.",
     400),
    ("en_short",
     "What is the most important thing the driver must watch out for in this scene? Answer in one sentence.",
     60),
    ("ko",
     "이 장면에서 운전자가 주의해야 할 것과 지금 해야 할 안전한 행동을 두세 문장으로 설명해 줘.",
     200),
]

FOREIGN = {
    "en": re.compile(r"[぀-ヿ㐀-鿿가-힯Ѐ-ӿ]"),
    "ko": re.compile(r"[぀-ヿ㐀-鿿Ѐ-ӿ]"),
}


def app_running() -> bool:
    """DTO Driver(:8790 답변, :8791 탑뷰) 가 켜져 있으면 GPU 를 나눠 써서 속도 값이 오염된다 — 행마다 표시."""
    for port in (8790, 8791):
        try:
            socket.create_connection(("127.0.0.1", port), timeout=0.05).close()
            return True
        except OSError:
            pass
    return False


def has_loop(text: str) -> bool:
    words = text.split()
    if len(words) < 40:
        return False
    grams = Counter(" ".join(words[i:i + 4]) for i in range(len(words) - 3))
    return grams.most_common(1)[0][1] >= 5


def run_variant(name, path, jobs, pass_name, out_f):
    import mlx.core as mx
    from mlx_vlm import apply_chat_template, generate, load
    from mlx_vlm.utils import load_config

    t0 = time.time()
    model, processor = load(path)
    config = load_config(path)
    load_s = time.time() - t0
    print(f"[{pass_name}] {name}: 로드 {load_s:.1f}초, {len(jobs)}건", flush=True)
    rows = []
    for image, (qid, question, max_tokens) in jobs:
        mx.reset_peak_memory()
        busy = app_running()
        prompt = apply_chat_template(processor, config, question, num_images=1, enable_thinking=False)
        t1 = time.time()
        r = generate(model, processor, prompt, image=[str(image)], max_tokens=max_tokens, temperature=0.0, verbose=False)
        wall = time.time() - t1
        text = r.text.strip()
        lang = "ko" if qid == "ko" else "en"
        row = {
            "pass": pass_name, "variant": name, "image": str(image), "qid": qid, "text": text,
            "prompt_tokens": getattr(r, "prompt_tokens", None),
            "generation_tokens": getattr(r, "generation_tokens", None),
            "prompt_tps": getattr(r, "prompt_tps", None),
            "generation_tps": getattr(r, "generation_tps", None),
            "peak_gb": mx.get_peak_memory() / 1e9, "wall_s": wall, "load_s": load_s,
            "foreign": FOREIGN[lang].findall(text), "loop": has_loop(text),
            "hit_max": (getattr(r, "generation_tokens", 0) or 0) >= max_tokens,
            "app_running": busy or app_running(),
        }
        rows.append(row)
        out_f.write(json.dumps(row, ensure_ascii=False) + "\n")
        out_f.flush()
    del model, processor
    gc.collect()
    mx.clear_cache()
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", action="append", required=True, help="NAME=PATH, 적은 순서대로 돈다")
    ap.add_argument("--limit", action="append", default=[], help="NAME=N, 그 변형은 앞 N건만 (원본 대조용)")
    ap.add_argument("--image", action="append", required=True)
    ap.add_argument("--ref", default="bf16")
    ap.add_argument("--speed-images", type=int, default=6, help="패스 B(역순 속도) 에 쓸 사진 수, en_long 만")
    ap.add_argument("--out", required=True, help="확장자 없이. .jsonl 과 .summary.json 을 만든다")
    args = ap.parse_args()

    variants = [v.split("=", 1) for v in args.variant]
    limits = {k: int(v) for k, v in (x.split("=", 1) for x in args.limit)}
    jobs = [(Path(img), q) for img in args.image for q in QUESTIONS]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    with open(out.with_suffix(".jsonl"), "w") as f:
        for name, path in variants:
            rows += run_variant(name, path, jobs[: limits.get(name, len(jobs))], "A", f)
        speed_jobs = [(Path(img), QUESTIONS[0]) for img in args.image[: args.speed_images]]
        for name, path in reversed(variants):
            if name in limits:
                continue
            rows += run_variant(name, path, speed_jobs, "B", f)

    ref = {(r["image"], r["qid"]): r["text"] for r in rows if r["pass"] == "A" and r["variant"] == args.ref}
    summary = {}
    for name, _ in variants:
        a = [r for r in rows if r["pass"] == "A" and r["variant"] == name]
        b = [r for r in rows if r["pass"] == "B" and r["variant"] == name]
        sims = [difflib.SequenceMatcher(None, ref[(r["image"], r["qid"])], r["text"]).ratio()
                for r in a if (r["image"], r["qid"]) in ref]
        same = sum(1 for r in a if ref.get((r["image"], r["qid"])) == r["text"])
        summary[name] = {
            "answers": len(a),
            "identical_to_ref": same,
            "similarity_mean": round(statistics.mean(sims), 3) if sims else None,
            "foreign_answers": sum(1 for r in a if r["foreign"]),
            "foreign_by_q": dict(Counter(r["qid"] for r in a if r["foreign"])),
            "loops": sum(1 for r in a if r["loop"]),
            "hit_max": sum(1 for r in a if r["hit_max"]),
            "gen_tps_median_A": round(statistics.median(r["generation_tps"] for r in a), 1),
            "gen_tps_median_B": round(statistics.median(r["generation_tps"] for r in b), 1) if b else None,
            "prompt_tps_median": round(statistics.median(r["prompt_tps"] for r in a), 1),
            "peak_gb_max": round(max(r["peak_gb"] for r in a), 2),
            "load_s": round(a[0]["load_s"], 1),
            "app_running_rows": sum(1 for r in a + b if r["app_running"]),
        }
    out.with_suffix(".summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
