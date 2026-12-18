"""G6 verifier score: a second ALLaM pass asking whether the cited articles answer the question.

It runs on records that passed G1-G5, with the generation loader (4-bit, the same pinned
revision). The prompt holds the question and the full text of every cited article together and
asks for نعم or لا alone. Nothing is generated: one forward pass gives the next-token
distribution where the reply would start, and

    score = P(yes) / (P(yes) + P(no))

computed from log probabilities. Each answer word is looked up as the first token that follows
the rendered prompt, written both with and without a leading space, and P(yes) and P(no) each
sum those spellings. For ALLaM the chat template ends at [/INST] with no space and every
spelling is a single token: with the word-start marker ▁نعم 3938 and ▁لا 463, how a reply
normally begins; without it نعم 48519 and لا 357. mass = P(yes) + P(no) is logged as well;
a low mass means the model would have started its reply with something else.

The refusal threshold, MIN_VERIFY, and the decision, verify_gate, are in daleel.generation.gate.
"""

import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from daleel.generation.prompt import Message, citation

MODEL_ID = "humain-ai/ALLaM-7B-Instruct-preview"
YES = "نعم"
NO = "لا"

SYSTEM = "أنت مدقق يحكم هل تجيب مواد نظام العمل السعودي المعطاة عن سؤال. أجب بكلمة واحدة فقط."
INSTRUCTION = f"هل تجيب المادة أو المواد أعلاه عن السؤال إجابة صريحة؟ أجب بـ{YES} أو {NO} فقط."


class LogitModel(Protocol):
    context_window: int

    def render(self, messages: Sequence[Message]) -> str: ...

    def encode_text(self, text: str) -> list[int]: ...

    def next_token_logprobs(self, ids: Sequence[int], token_ids: Sequence[int]) -> list[float]: ...


@dataclass(frozen=True)
class Verification:
    score: float
    mass: float
    prompt_tokens: int
    seconds: float


def build_messages(question: str, articles: Sequence[Mapping[str, Any]]) -> list[Message]:
    blocks = "\n\n".join(f"{citation(a)}\n{a['text']}" for a in articles)
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"المواد:\n\n{blocks}\n\nالسؤال: {question}\n\n{INSTRUCTION}"},
    ]


def answer_token_ids(model: LogitModel, prompt: str, word: str) -> tuple[int, ...]:
    """First token after the prompt for word, written without and with a leading space."""
    head = model.encode_text(prompt)
    ids = []
    for spelling in (word, f" {word}"):
        full = model.encode_text(prompt + spelling)
        if full[: len(head)] != head or len(full) == len(head):
            raise ValueError(f"{spelling!r} does not extend the prompt's tokens")
        ids.append(full[len(head)])
    return tuple(dict.fromkeys(ids))


def logsumexp(values: Sequence[float]) -> float:
    top = max(values)
    if top == -math.inf:
        return top
    return top + math.log(sum(math.exp(v - top) for v in values))


def yes_score(yes: Sequence[float], no: Sequence[float]) -> tuple[float, float]:
    """Score and mass from the log probabilities of the yes and no tokens."""
    lse_yes, lse_no = logsumexp(yes), logsumexp(no)
    mass = math.exp(logsumexp([lse_yes, lse_no]))
    if lse_yes == lse_no == -math.inf:
        return 0.5, mass
    diff = lse_no - lse_yes
    return (0.0 if diff > 700 else 1.0 / (1.0 + math.exp(diff))), mass


class Verifier:
    def __init__(self, model: LogitModel) -> None:
        self.model = model
        probe = model.render(build_messages("", []))
        self.yes_ids = answer_token_ids(model, probe, YES)
        self.no_ids = answer_token_ids(model, probe, NO)

    def info(self) -> dict[str, Any]:
        return {"yes_ids": list(self.yes_ids), "no_ids": list(self.no_ids)}

    def verify(self, question: str, articles: Sequence[Mapping[str, Any]]) -> Verification:
        ids = self.model.encode_text(self.model.render(build_messages(question, articles)))
        start = time.perf_counter()
        logprobs = self.model.next_token_logprobs(ids, [*self.yes_ids, *self.no_ids])
        seconds = time.perf_counter() - start
        split = len(self.yes_ids)
        score, mass = yes_score(logprobs[:split], logprobs[split:])
        return Verification(score=score, mass=mass, prompt_tokens=len(ids), seconds=seconds)
