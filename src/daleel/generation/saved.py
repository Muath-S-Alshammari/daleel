"""Generator and verifier loaded from saved NF4 weights, for the live demo.

The evaluation quantizes the original checkpoints while loading them. ZeroGPU cannot do that, so
the same 4-bit weights are stored in two model repos, pinned here by commit. tensor_hashes.json in
each repo names the checkpoint the weights were made from; loading stops when it is not the
revision in daleel.generation.llm, or when the stored quantization differs from the evaluated one.
"""

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from daleel.generation import verify
from daleel.generation.llm import (
    DEFAULT_MODEL,
    MAX_NEW_TOKENS,
    MODELS_BY_ID,
    HFGenerator,
    LLMSpec,
)

SOURCE = "tensor_hashes.json"
FILES = (
    "chat_template.jinja",
    "config.json",
    "generation_config.json",
    "model.safetensors",
    SOURCE,
    "tokenizer.json",
    "tokenizer_config.json",
)
QUANTIZATION = {
    "quant_method": "bitsandbytes",
    "load_in_4bit": True,
    "load_in_8bit": False,
    "bnb_4bit_quant_type": "nf4",
    "bnb_4bit_use_double_quant": True,
    "bnb_4bit_compute_dtype": "bfloat16",
}


@dataclass(frozen=True)
class SavedModel:
    repo_id: str
    revision: str
    spec: LLMSpec


GENERATOR = SavedModel(
    repo_id="Muath-S-Alshammari/daleel-qwen3.5-9b-nf4",
    revision="3d556a29f84d86e3bbe7cb4cc578a1ac4d80c108",
    spec=MODELS_BY_ID[DEFAULT_MODEL],
)
VERIFIER = SavedModel(
    repo_id="Muath-S-Alshammari/daleel-allam-7b-instruct-nf4",
    revision="33449fe4cd2075467a004fb0dcf791b750d934c6",
    spec=MODELS_BY_ID[verify.MODEL_ID],
)


def download(saved: SavedModel) -> Path:
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(saved.repo_id, revision=saved.revision, allow_patterns=list(FILES))
    )


def check_source(source: Mapping[str, Any], spec: LLMSpec) -> None:
    found = (source["model_id"], source["revision"])
    if found != (spec.model_id, spec.revision):
        raise RuntimeError(f"weights made from {found}, expected {spec.model_id}@{spec.revision}")


def check_quantization(found: Mapping[str, Any]) -> None:
    wrong = {k: found.get(k) for k, v in QUANTIZATION.items() if found.get(k) != v}
    if wrong:
        raise RuntimeError(f"unexpected quantization {wrong}")


class SavedGenerator(HFGenerator):
    """HFGenerator with the quantization read from the saved config.json."""

    def __init__(
        self, saved: SavedModel, device: str = "cuda:0", max_new_tokens: int = MAX_NEW_TOKENS
    ) -> None:
        import torch
        import transformers

        # transformers loads pre-quantized weights in worker threads, where ZeroGPU's CUDA
        # emulation is not active: .to("cuda") then fails with "Low-level CUDA init reached".
        os.environ["HF_DEACTIVATE_ASYNC_LOAD"] = "1"
        folder = download(saved)
        check_source(
            json.loads((folder / SOURCE).read_text(encoding="utf-8"))["source"], saved.spec
        )
        tokenizer = transformers.AutoTokenizer.from_pretrained(folder)
        model = getattr(transformers, saved.spec.model_class).from_pretrained(
            folder, device_map=device, dtype=torch.bfloat16, use_kernels=False
        )
        check_quantization(model.config.quantization_config.to_dict())
        self.setup(saved.spec, tokenizer, model, max_new_tokens)
