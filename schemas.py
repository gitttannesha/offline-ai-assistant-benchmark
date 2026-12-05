from typing import Literal
from pydantic import BaseModel, Field

class AssistantAnswer(BaseModel):
    answer: str = Field(
        min_length=1,
        description=(
            "A short, complete answer in plain words. Include the unit or "
            "currency (e.g. 'Rs. 620', '2 months', '14 days'). Do not restate "
            "the question. Use NOT_FOUND if the article does not say."
        ),
    )
    found_in_article: bool
    confidence: Literal["high", "medium", "low"]
    supporting_quote: str