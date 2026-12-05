from assistant import check_rules, load_article
from schemas import AssistantAnswer

article = load_article()
quote = "Orders above Rs. 999 ship free"  # replace with an exact line from your article

def make(answer):
    return AssistantAnswer(answer=answer, found_in_article=True,
                           confidence="high", supporting_quote=quote)

for ans, should_fail in [("But within 14 days", True), ("2", True),
                         ("2 months", False), ("Rs. 999", False)]:
    try:
        check_rules(make(ans), article)
        print(ans, "-> passed", "(UNEXPECTED)" if should_fail else "(ok)")
    except ValueError as e:
        print(ans, "-> rejected", "(ok)" if should_fail else "(UNEXPECTED)")