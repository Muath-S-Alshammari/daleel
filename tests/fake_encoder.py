from collections.abc import Sequence

import numpy as np

from daleel.text.normalize import analyze

VOCAB = ("salary", "leave", "annual", "probation", "notice", "fine")


class FakeEncoder:
    """Bag of words over a fixed vocabulary; counts document encodes to observe the cache."""

    def __init__(self, fingerprint: str = "fake-v1") -> None:
        self.fingerprint = fingerprint
        self.position = {t: i for i, t in enumerate(VOCAB)}
        self.document_calls = 0

    def _vectors(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), len(VOCAB)), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in analyze(text):
                if token in self.position:
                    out[row, self.position[token]] += 1
        return out

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray:
        return self._vectors(texts)

    def encode_documents(self, texts: Sequence[str]) -> np.ndarray:
        self.document_calls += 1
        return self._vectors(texts)


def article(aid: str, text: str, status: str = "in_force") -> dict:
    return {"article_id": aid, "status": status, "text": text}


ARTICLES = [
    article("art-001", "salary salary notice"),
    article("art-002", "annual leave\nprobation probation\nfine"),
    article("art-003", "leave salary"),
    article("art-004", "fine fine", status="repealed"),
]
