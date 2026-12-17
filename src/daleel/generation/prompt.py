"""The Arabic system prompt and the user message built from retrieved articles.

Each article is headed by its citation, built from the corpus fields number and bis, the way the
law itself writes an added article: art-011-bis is [المادة 11 مكرر]. The answer cites with the
same labels, so citations.py can map them back to article ids.
"""

from collections.abc import Mapping, Sequence
from typing import Any

REFUSAL = "لم أجد نصاً صريحاً في نظام العمل يجيب عن هذا السؤال"
BIS = "مكرر"

SYSTEM = (
    "أنت مساعد يجيب عن أسئلة نظام العمل السعودي.\n"
    "القواعد:\n"
    "1. أجب فقط من نصوص المواد المعطاة في رسالة المستخدم، ولا تستخدم أي معلومة من خارجها.\n"
    "2. وثّق كل معلومة بالمادة التي وردت فيها، بكتابة عنوانها كما يظهر فوق نصها بين القوسين "
    "المربعين، مثل [المادة 12] أو [المادة 11 مكرر].\n"
    "3. لا تكتب كلمة «المادة» قبل القوس؛ يكفي العنوان بين القوسين.\n"
    "4. إذا كانت المواد المعطاة لا تجيب عن السؤال، فاكتب هذه العبارة حرفياً وحدها دون أي إضافة:\n"
    f"{REFUSAL}"
)

Message = dict[str, str]


def make_label(number: int, bis: bool) -> str:
    return f"المادة {number}" + (f" {BIS}" if bis else "")


def label(article: Mapping[str, Any]) -> str:
    return make_label(article["number"], article["bis"])


def citation(article: Mapping[str, Any]) -> str:
    return f"[{label(article)}]"


def user_message(question: str, articles: Sequence[Mapping[str, Any]]) -> str:
    blocks = "\n\n".join(f"{citation(a)}\n{a['text']}" for a in articles)
    return f"المواد:\n\n{blocks}\n\nالسؤال: {question}"


def build_messages(question: str, articles: Sequence[Mapping[str, Any]]) -> list[Message]:
    """System and user messages; articles stay in the order given (retrieval rank)."""
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": user_message(question, articles)},
    ]
