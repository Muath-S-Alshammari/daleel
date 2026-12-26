"""Sentence-transformers encoders for dense retrieval (needs the embed dependency group and CUDA).

Query and document formats follow each model card. The task sentence is the cards' default
retrieval instruction, kept in English as Qwen advises for multilingual use and not tuned on the
golden set. Revisions are pinned commits.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

TASK = "Given a web search query, retrieve relevant passages that answer the query"


@dataclass(frozen=True)
class ModelSpec:
    name: str
    model_id: str
    revision: str
    license: str
    query_prompt: str
    max_seq_length: int
    left_padding: bool = False


MODELS = (
    # No instruction on either side; CLS pooling.
    ModelSpec(
        name="bge-m3",
        model_id="BAAI/bge-m3",
        revision="5617a9f61b028005a4858fdac845db406aefb181",
        license="mit",
        query_prompt="",
        max_seq_length=8192,
    ),
    # 'Instruct: {task}\nQuery:{query}', no space after 'Query:'; last-token pooling, left padding.
    ModelSpec(
        name="qwen3-emb-0.6b",
        model_id="Qwen/Qwen3-Embedding-0.6B",
        revision="97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",
        license="apache-2.0",
        query_prompt=f"Instruct: {TASK}\nQuery:",
        max_seq_length=8192,
        left_padding=True,
    ),
    # 'Instruct: {task}\nQuery: {query}'; mean pooling; the model card caps input at 512 tokens.
    ModelSpec(
        name="me5-large-instruct",
        model_id="intfloat/multilingual-e5-large-instruct",
        revision="274baa43b0e13e37fafa6428dbc7938e62e5c439",
        license="mit",
        query_prompt=f"Instruct: {TASK}\nQuery: ",
        max_seq_length=512,
    ),
)
MODELS_BY_NAME = {m.name: m for m in MODELS}


def encoder_fingerprint(spec: ModelSpec, precision: str) -> str:
    """What document vectors depend on besides their texts; known without loading the model."""
    return f"{spec.model_id}@{spec.revision} {precision} max_seq_length={spec.max_seq_length}"


class SentenceTransformerEncoder:
    """Encoder on one device; documents get no prompt, as every model card specifies.

    fp16 by default, as in every evaluation. fp32 is for CPU, where fp16 is several times slower.
    """

    def __init__(
        self,
        spec: ModelSpec,
        device: str = "cuda",
        batch_size: int = 16,
        precision: str = "fp16",
    ) -> None:
        import torch
        from sentence_transformers import SentenceTransformer

        dtypes = {"fp16": torch.float16, "fp32": torch.float32}
        if precision not in dtypes:
            raise ValueError(f"precision must be one of {sorted(dtypes)}, got {precision!r}")
        processor_kwargs: dict[str, Any] = {"padding_side": "left"} if spec.left_padding else {}
        self.spec = spec
        self.batch_size = batch_size
        self.precision = precision
        self.model = SentenceTransformer(
            spec.model_id,
            revision=spec.revision,
            device=device,
            model_kwargs={"dtype": dtypes[precision]},
            processor_kwargs=processor_kwargs or None,
        )
        self.model.max_seq_length = spec.max_seq_length

    @property
    def fingerprint(self) -> str:
        return encoder_fingerprint(self.spec, self.precision)

    def _encode(self, texts: Sequence[str], prompt: str | None) -> np.ndarray:
        return self.model.encode(
            list(texts),
            prompt=prompt,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype(np.float32)

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode(texts, self.spec.query_prompt or None)

    def encode_documents(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode(texts, None)

    def token_counts(self, texts: Sequence[str]) -> list[int]:
        encoded = self.model.tokenizer(list(texts), add_special_tokens=True, verbose=False)
        return [len(ids) for ids in encoded["input_ids"]]
