import csv
import json
import re
import time
from pathlib import Path

import ollama

from assistant import ask_with_retry, load_article

MODELS = ["llama3.2:3b", "qwen2.5:3b", "phi3:mini"]
QUESTIONS_PATH = "data/questions.json"
RESULTS_DIR = Path("results")


def normalize(text: str) -> str:
    text = text.lower()
    return re.sub(r"(?<=\d),(?=\d)", "", text)  # 1,850 -> 1850


def keyword_match(answer: str, keywords: list) -> bool:
    text = normalize(answer)
    for group in keywords:  # every group must match
        alternatives = group.split("|")  # any alternative in a group is fine
        if not any(
            re.search(rf"\b{re.escape(a.lower())}\b", text) for a in alternatives
        ):
            return False
    return True


def is_correct(q: dict, out: dict) -> bool:
    if not out["valid"]:
        return False
    r = out["result"]
    if not q["answerable"]:  # model must admit it doesn't know
        return (not r["found_in_article"]) and r["answer"].strip().upper() == "NOT_FOUND"
    if not r["found_in_article"]:
        return False
    return keyword_match(r["answer"], q["keywords"])


def model_ram_gb(model: str) -> float:
    """Memory Ollama reports for the loaded model (GB)."""
    for m in ollama.ps().models:
        if m.model == model:
            return m.size / 1e9
    return 0.0


def model_disk_gb(model: str) -> float:
    for m in ollama.list().models:
        if m.model == model:
            return m.size / 1e9
    return 0.0


def unload(model: str) -> None:
    ollama.generate(model=model, prompt="", keep_alive=0)


def benchmark_model(model: str, questions: list, article: str):
    print(f"\n##### {model} #####")
    unload(model)  # start from a clean state
    time.sleep(2)

    # Load time: first tiny request forces the model into RAM
    t0 = time.time()
    ollama.chat(
        model=model,
        messages=[{"role": "user", "content": "hi"}],
        options={"num_predict": 1},
    )
    load_seconds = time.time() - t0
    print(f"load time: {load_seconds:.1f}s")

    rows = []
    peak_ram = 0.0
    for q in questions:
        out = ask_with_retry(model, q["question"], article)
        peak_ram = max(peak_ram, model_ram_gb(model))
        correct = is_correct(q, out)
        r = out["result"] or {}
        rows.append({
            "model": model,
            "id": q["id"],
            "type": q["type"],
            "question": q["question"],
            "expected": q["expected_answer"],
            "answer": r.get("answer", ""),
            "found_in_article": r.get("found_in_article", ""),
            "confidence": r.get("confidence", ""),
            "valid": out["valid"],
            "attempts": out["attempts"],
            "correct": correct,
            "seconds": round(out["total_seconds"], 1),
            "tokens_per_sec": round(out["tokens_per_sec"], 1),
            "quality_1_to_5": "",  # fill in manually later
        })
        mark = "OK " if correct else "BAD"
        print(f"  [{mark}] Q{q['id']:>2} attempts={out['attempts']} "
              f"{out['total_seconds']:.1f}s | {r.get('answer', 'INVALID')[:60]}")

    n = len(rows)
    traps = [r for r in rows if r["type"] == "unanswerable"]
    summary = {
        "model": model,
        "accuracy_pct": round(100 * sum(r["correct"] for r in rows) / n),
        "valid_first_try_pct": round(
            100 * sum(r["valid"] and r["attempts"] == 1 for r in rows) / n
        ),
        "avg_attempts": round(sum(r["attempts"] for r in rows) / n, 2),
        "hallucinated_traps": sum(not r["correct"] for r in traps),
        "avg_seconds": round(sum(r["seconds"] for r in rows) / n, 1),
        "avg_tok_per_sec": round(sum(r["tokens_per_sec"] for r in rows) / n, 1),
        "load_seconds": round(load_seconds, 1),
        "peak_ram_gb": round(peak_ram, 2),
        "disk_gb": round(model_disk_gb(model), 2),
    }
    unload(model)
    return rows, summary


def write_outputs(all_rows: list, summaries: list) -> None:
    RESULTS_DIR.mkdir(exist_ok=True)

    with open(RESULTS_DIR / "answers.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    with open(RESULTS_DIR / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summaries, f, indent=2)

    cols = [
        ("model", "Model"),
        ("accuracy_pct", "Accuracy %"),
        ("valid_first_try_pct", "Valid 1st try %"),
        ("avg_attempts", "Avg attempts"),
        ("hallucinated_traps", "Failed traps (of 2)"),
        ("avg_seconds", "Avg sec/question"),
        ("avg_tok_per_sec", "Tokens/sec"),
        ("load_seconds", "Load sec"),
        ("peak_ram_gb", "RAM GB"),
        ("disk_gb", "Disk GB"),
    ]
    lines = ["| " + " | ".join(c[1] for c in cols) + " |",
             "|" + "---|" * len(cols)]
    for s in summaries:
        lines.append("| " + " | ".join(str(s[c[0]]) for c in cols) + " |")
    table = "\n".join(lines)

    (RESULTS_DIR / "summary.md").write_text(table, encoding="utf-8")
    print("\n" + table)
    print("\nSaved: results/answers.csv, results/summary.json, results/summary.md")


if __name__ == "__main__":
    article = load_article()
    with open(QUESTIONS_PATH, encoding="utf-8") as f:
        questions = json.load(f)

    all_rows, summaries = [], []
    for model in MODELS:
        rows, summary = benchmark_model(model, questions, article)
        all_rows.extend(rows)
        summaries.append(summary)

    write_outputs(all_rows, summaries)