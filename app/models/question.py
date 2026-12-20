"""What the analyze endpoint returns."""

from pydantic import BaseModel, Field


class QuestionPayload(BaseModel):
    text: str = Field(description="The question as the model read it.")
    choices: list[str] = Field(description="The answer choices.")
    selected_answer_index: int | None = Field(
        default=None,
        description="Zero-based index of the selected answer, or null when user input is needed.",
    )
    needs_user_input: bool = Field(
        description="True when the AI cannot decide from facts and needs the user's knowledge.",
    )
    explanation: str = Field(description="Short reason for the answer or for asking the user.")


class Usage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class AnalyzeResponse(BaseModel):
    request_id: str
    provider: str
    model: str
    question: QuestionPayload
    usage: Usage
