import ollama
import os
from pydantic import ValidationError
from schemas import AssistantAnswer

ARTICLE_PATH = "data/article.txt"
MAX_ATTEMPTS = 3


_HEAD = """You are a helpful assistant. Answer ONLY using the article provided.
If the article does not contain the answer, set found_in_article to false
and set answer to "NOT_FOUND".

Answer style:
- Give a short, complete answer in plain words. Do not restate the question.
- Always include the unit or currency, for example "Rs. 620", "2 months", "14 days".
- supporting_quote must be copied exactly from the article.
"""

_ARITH = "- For calculations, use the numbers from the article and check the arithmetic.\n"

_TAIL = """
Respond with JSON only, with exactly these fields:
answer, found_in_article, confidence (high/medium/low), supporting_quote."""

PROMPT_VARIANT = os.environ.get("PROMPT_VARIANT", "noarith")  # "arith" or "noarith"
SYSTEM_PROMPT = _HEAD + (_ARITH if PROMPT_VARIANT == "arith" else "") + _TAIL


def load_article() -> str:
    with open(ARTICLE_PATH, encoding="utf-8") as f:
        return f.read()


def norm(text: str) -> str:
    return " ".join(text.lower().split())

def check_rules(result: AssistantAnswer, article: str) -> None:
    """Extra checks that a schema alone cannot express."""
    if not result.found_in_article:
        if result.answer.strip().upper() != "NOT_FOUND":
            raise ValueError(
                'found_in_article is false, so answer must be exactly "NOT_FOUND"'
            )
    else:
        if result.answer.strip().upper() == "NOT_FOUND":
            raise ValueError('answer is "NOT_FOUND" but found_in_article is true')
        quote = norm(result.supporting_quote)
        if not quote or quote not in norm(article):
            raise ValueError(
                "supporting_quote must be copied exactly from the article"
            )

        # Rule 3: reject sentence fragments
        words = result.answer.strip().split()
        if words and words[0].lower() in {"but", "and", "or", "so", "because"}:
            raise ValueError(
                "answer is a sentence fragment; give a complete, standalone answer"
            )

        # Rule 4: reject a bare number with no unit or currency
        if result.answer.strip().replace(",", "").isdigit():
            raise ValueError(
                "answer is a bare number; include the unit or currency, "
                "e.g. 'Rs. 999' or '2 months'"
            )


def ask_with_retry(model: str, question: str, article: str, use_schema: bool = True) -> dict:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"ARTICLE:\n{article}\n\nQUESTION: {question}"},
    ]
    schema = AssistantAnswer.model_json_schema() if use_schema else None

    errors = []
    result = None
    total_ns = eval_ns = eval_tokens = 0
    attempts = 0

    for attempt in range(1, MAX_ATTEMPTS + 1):
        attempts = attempt
        resp = ollama.chat(
            model=model,
            messages=messages,
            format=schema,
            options={"temperature": 0},
        )
        total_ns += resp.total_duration or 0
        eval_ns += resp.eval_duration or 0
        eval_tokens += resp.eval_count or 0
        raw = resp.message.content

        try:
            result = AssistantAnswer.model_validate_json(raw)  # schema check
            check_rules(result, article)                       # rule check
            break                                              # success
        except (ValidationError, ValueError) as e:
            result = None
            msg = str(e)[:400]
            errors.append(msg)
            # Feed the bad output and the error back to the model
            messages.append({"role": "assistant", "content": raw})
            messages.append({
                "role": "user",
                "content": f"Your previous output was invalid:\n{msg}\n"
                           "Return corrected JSON only.",
            })

    return {
        "model": model,
        "question": question,
        "valid": result is not None,
        "attempts": attempts,
        "errors": errors,
        "result": result.model_dump() if result else None,
        "total_seconds": total_ns / 1e9,
        "tokens_per_sec": eval_tokens / (eval_ns / 1e9) if eval_ns else 0.0,
    }


if __name__ == "__main__":
    article = load_article()
    model = "llama3.2:3b"

    tests = [
        ("What is the minimum order value for free shipping?", True),
        ("What is the annual revenue of Brewnest Coffee Co.?", True),
        ("Who founded Brewnest Coffee Co.?", False),  # schema enforcement OFF
    ]

    for question, use_schema in tests:
        out = ask_with_retry(model, question, article, use_schema=use_schema)
        print("\n" + "=" * 60)
        print("Q:", question, f"(schema enforced: {use_schema})")
        print("Valid:", out["valid"], "| Attempts:", out["attempts"])
        for i, err in enumerate(out["errors"], 1):
            print(f"  Attempt {i} error: {err[:150]}")
        print("Result:", out["result"])
        print(f"Time: {out['total_seconds']:.1f}s | {out['tokens_per_sec']:.1f} tok/s")