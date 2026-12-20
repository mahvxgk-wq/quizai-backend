"""The provider interface.

The rest of the app knows only these types. A new provider (Gemini, OpenAI) implements
`analyze_question` and is added to the registry; no screen or route changes.
"""

from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass(frozen=True)
class QuestionAnalysis:
    """What one provider returns for one photo. Plain data, no SDK types."""

    text: str
    choices: list[str]
    selected_answer_index: int | None
    needs_user_input: bool
    explanation: str
    provider: str
    model: str
    usage: dict[str, int] = field(default_factory=dict)


class AIProviderError(Exception):
    """A planned provider failure. The service turns it into an AppError."""

    def __init__(
        self,
        code: str,
        message: str,
        status_code: int = 502,
        detail: dict[str, Any] | None = None,
        retry_after_seconds: int | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code
        self.detail = dict(detail or {})
        if retry_after_seconds is not None:
            self.detail["retry_after_seconds"] = retry_after_seconds


class AIProvider(Protocol):
    """Every provider has a name and reads one image into one question."""

    name: str

    async def analyze_question(self, image: bytes, mime: str) -> QuestionAnalysis:
        ...
