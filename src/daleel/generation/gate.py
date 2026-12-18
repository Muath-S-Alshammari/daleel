"""The evidence gate: deterministic checks on a generated answer, run after generation.

An output that contains the refusal sentence is a refusal, and its final text is that sentence
alone. Otherwise the checks run in this order, and the first failure turns the answer into the
refusal with its reason:

G1 no_citation           no label maps to a corpus article
G2 unparsed_or_unknown   a label is malformed or names no corpus article
G3 outside_context       a cited article was not in the context given to the model
G4 number_not_grounded   a quantity in the answer is in no cited article, with the same value
G5 low_support           under MIN_SUPPORT of the answer's content tokens are in the cited
                         articles, or the answer has no content tokens
G6 low_verify            the verifier score is under MIN_VERIFY; only with rescore --verify and
                         only for an answer that passed G1-G5 (verify_gate)

The G6 score comes from a second ALLaM pass in daleel.generation.verify. Relevance, the
retriever's cosine between the question and the best cited article, is logged by
daleel.generation.rescore but gates nothing: on dev it does not separate the two groups.
"""

import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from daleel.generation.citations import is_refusal, parse_citations
from daleel.generation.prompt import REFUSAL
from daleel.text.normalize import analyze
from daleel.text.numbers import Quantity, quantities

MODEL_REFUSAL = "model_refusal"
NO_CITATION = "no_citation"
UNPARSED_OR_UNKNOWN = "unparsed_or_unknown"
OUTSIDE_CONTEXT = "outside_context"
NUMBER_NOT_GROUNDED = "number_not_grounded"
LOW_SUPPORT = "low_support"
CHECKS = (NO_CITATION, UNPARSED_OR_UNKNOWN, OUTSIDE_CONTEXT, NUMBER_NOT_GROUNDED, LOW_SUPPORT)
LOW_VERIFY = "low_verify"

# Dev-tuned on dev_v1 with the ALLaM baseline: should-answer support ranged 0.538 to 1.000, and
# one should-refuse answer passed G1-G4 at 0.182. Not tuned on the golden set.
MIN_SUPPORT = 0.35
# Dev-tuned on dev_v1 with the ALLaM baseline, not on golden: among answers that passed G1-G5
# the lowest correct one scored 0.940 and the highest should-refuse one caught 0.651. The
# log-odds midpoint of the two is 0.84 and 0.80 sits near it. Not raised toward 0.94: a 0.025
# margin over 19 should-answer records would be overfitting.
MIN_VERIFY = 0.80
THRESHOLD_NOTE = (
    f"thresholds (dev-tuned on dev_v1, not golden): G5 low_support refuses support < "
    f"{MIN_SUPPORT}; G6 low_verify refuses verify_score < {MIN_VERIFY} (only with --verify); "
    "relevance is logged only, no threshold (should-answer and should-refuse ranges overlap on "
    "dev)"
)

BRACKETS = re.compile(r"\[[^\[\]]*\]")
# Function words, plus the words answers use to point at an article.
STOPWORDS = frozenset(
    analyze(
        "في من إلى الى على عن مع أن إن ان أو او ثم لا لم لن ما ماذا هل قد كان كانت يكون تكون "
        "هو هي هم هن هذا هذه ذلك تلك الذي التي الذين هؤلاء أولئك كل بعض غير بين عند حتى إذا "
        "اذا لكن بل كما مثل أي اي أيضا ذات له لها لهم به بها فيه فيها منه منها عليه عليها إليه "
        "إليها عنه عنها حيث وذلك وفقا وفق حسب ورد جاء نص تنص المادة مادة المواد نظام النظام",
        strip_prefixes=True,
    )
)


@dataclass(frozen=True)
class Verdict:
    model_refused: bool
    reason: str | None
    final: str
    cited: list[str]
    unknown: list[str]
    unparsed: list[str]
    outside: list[str] = field(default_factory=list)
    ungrounded: list[str] = field(default_factory=list)
    support: float | None = None

    @property
    def answered(self) -> bool:
        return self.reason is None


def content_tokens(text: str) -> list[str]:
    return [t for t in analyze(BRACKETS.sub(" ", text), strip_prefixes=True) if t not in STOPWORDS]


def support(answer: str, cited_texts: Sequence[str]) -> float | None:
    tokens = content_tokens(answer)
    if not tokens:
        return None
    found = {t for text in cited_texts for t in analyze(text, strip_prefixes=True)}
    return sum(t in found for t in tokens) / len(tokens)


def ungrounded(answer: str, cited_texts: Sequence[str]) -> list[Quantity]:
    grounded = {q for text in cited_texts for q in quantities(text)}
    return list(dict.fromkeys(q for q in quantities(answer) if q not in grounded))


def check(
    output: str,
    context: Collection[str],
    corpus: Mapping[str, Mapping[str, Any]],
    labels: Mapping[str, str],
) -> Verdict:
    citations = parse_citations(output, labels)
    parsed = {
        "cited": citations.article_ids,
        "unknown": citations.unknown,
        "unparsed": citations.unparsed,
    }
    if is_refusal(output):
        return Verdict(model_refused=True, reason=MODEL_REFUSAL, final=REFUSAL, **parsed)
    cited_texts = [corpus[a]["text"] for a in citations.article_ids]
    outside = [a for a in citations.article_ids if a not in context]
    missing = [str(q) for q in ungrounded(output, cited_texts)]
    share = support(output, cited_texts)
    failures = {
        NO_CITATION: not citations.article_ids,
        UNPARSED_OR_UNKNOWN: bool(citations.unknown or citations.unparsed),
        OUTSIDE_CONTEXT: bool(outside),
        NUMBER_NOT_GROUNDED: bool(missing),
        LOW_SUPPORT: share is None or share < MIN_SUPPORT,
    }
    reason = next((name for name in CHECKS if failures[name]), None)
    return Verdict(
        model_refused=False,
        reason=reason,
        final=output if reason is None else REFUSAL,
        outside=outside,
        ungrounded=missing,
        support=share,
        **parsed,
    )


def verify_gate(verdict: Verdict, verify_score: float | None) -> Verdict:
    """G6: refuse an answer that passed G1-G5 when its verifier score is under MIN_VERIFY."""
    if not verdict.answered or verify_score is None or verify_score >= MIN_VERIFY:
        return verdict
    return replace(verdict, reason=LOW_VERIFY, final=REFUSAL)
