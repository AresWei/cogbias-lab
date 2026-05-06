"""Base agent — wraps the Anthropic API with token accounting,
automatic retry on transient errors, and a uniform message-history
interface so all subclasses share the same plumbing.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from cogbias_lab.utils.token_accountant import (
    TokenAccountant,
    TokenLedgerEntry,
    get_default_accountant,
)


@dataclass
class AgentResponse:
    text: str
    input_tokens: int
    output_tokens: int
    raw_response: object = None


@dataclass
class BaseAgent:
    """Shared agent infrastructure.

    Subclasses primarily override `system_prompt()` and `pre_process()`/
    `post_process()` hooks; the API plumbing is identical everywhere.
    """

    role: str  # e.g. "subject", "judge"
    model: str = "claude-sonnet-4-6"  # cheaper default for development
    max_tokens: int = 2048
    temperature: float = 0.7
    persona_id: str | None = None
    accountant: TokenAccountant | None = None
    history: list[dict] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.accountant is None:
            self.accountant = get_default_accountant()

    # --- to be overridden by subclasses -----------------------------

    def system_prompt(self) -> str:
        raise NotImplementedError

    # --- core API call ----------------------------------------------

    @retry(
        retry=retry_if_exception_type((ConnectionError, TimeoutError)),
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=1, min=2, max=20),
    )
    def _call_api(self, messages: list[dict]) -> AgentResponse:
        """Real API call. Lazy-imported so unit tests don't need the SDK."""
        from anthropic import Anthropic

        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError(
                "ANTHROPIC_API_KEY env var is required for real API calls. "
                "For testing, use a MockAgent or patch _call_api."
            )

        client = Anthropic(api_key=api_key)
        resp = client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            system=self.system_prompt(),
            messages=messages,
        )
        text = "".join(b.text for b in resp.content if hasattr(b, "text"))
        return AgentResponse(
            text=text,
            input_tokens=resp.usage.input_tokens,
            output_tokens=resp.usage.output_tokens,
            raw_response=resp,
        )

    def respond(
        self,
        user_message: str,
        *,
        experiment_id: str = "ad-hoc",
        bias_condition: str = "none",
        purpose: str = "",
    ) -> str:
        """Append a user message, get a reply, log everything."""
        self.history.append({"role": "user", "content": user_message})

        response = self._call_api(self.history)

        self.history.append({"role": "assistant", "content": response.text})

        # Record in the ledger
        if self.accountant is not None:
            self.accountant.record(
                TokenLedgerEntry(
                    timestamp=time.time(),
                    experiment_id=experiment_id,
                    agent_role=self.role,
                    persona_id=self.persona_id,
                    bias_condition=bias_condition,
                    model=self.model,
                    input_tokens=response.input_tokens,
                    output_tokens=response.output_tokens,
                    purpose=purpose,
                )
            )
        return response.text

    def reset(self) -> None:
        self.history.clear()
