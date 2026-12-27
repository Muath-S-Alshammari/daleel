"""4-bit causal language models for answer generation (needs the llm dependency group and CUDA).

Loading follows the generation smoke test: NF4 with double quantization, bf16 compute, hub kernels
off, greedy decoding. The prompt is rendered with the model's chat template and tokenized with
add_special_tokens=False, because the template already writes BOS. Revisions are pinned commits.
"""

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from daleel.generation.prompt import Message

MAX_NEW_TOKENS = 300


@dataclass(frozen=True)
class LLMSpec:
    model_id: str
    revision: str
    model_class: str = "AutoModelForCausalLM"
    chat_template_kwargs: Mapping[str, Any] = field(default_factory=dict)
    # Empty means the tokenizer's eos token.
    stop_tokens: tuple[str, ...] = ()


MODELS = (
    LLMSpec(
        model_id="humain-ai/ALLaM-7B-Instruct-preview",
        revision="a28dd1e67420cde72d3629c8633a974cf7d9c366",
    ),
    # The checkpoint ships image and video preprocessors; the text-only class loads just the
    # language model, as in the smoke test. Stops are both chat-turn end tokens.
    LLMSpec(
        model_id="Qwen/Qwen3.5-9B",
        revision="c202236235762e1c871ad0ccb60c8ee5ba337b9a",
        model_class="Qwen3_5ForCausalLM",
        chat_template_kwargs={"enable_thinking": False},
        stop_tokens=("<|im_end|>", "<|endoftext|>"),
    ),
)
MODELS_BY_ID = {m.model_id: m for m in MODELS}
# Switched from ALLaM after the golden run, where Qwen was correct on every discordant question.
# A post-hoc change: configs/final_eval.json still records ALLaM as the pre-registered primary.
# The G6 verifier stays ALLaM (daleel.generation.verify), the model its threshold was tuned with.
DEFAULT_MODEL = "Qwen/Qwen3.5-9B"


@dataclass(frozen=True)
class Generation:
    text: str
    prompt_tokens: int
    new_tokens: int
    hit_max_tokens: bool
    seconds: float


def resolved_revision(spec: LLMSpec) -> str:
    """Commit sha of the hub snapshot the files load from (its directory name in the cache)."""
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(spec.model_id, "config.json", revision=spec.revision)).parent.name


class HFGenerator:
    def __init__(
        self, spec: LLMSpec, device: str = "cuda:0", max_new_tokens: int = MAX_NEW_TOKENS
    ) -> None:
        import torch
        import transformers

        quantization = transformers.BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            spec.model_id, revision=spec.revision
        )
        model_class = getattr(transformers, spec.model_class)
        model = model_class.from_pretrained(
            spec.model_id,
            revision=spec.revision,
            quantization_config=quantization,
            device_map=device,
            dtype=torch.bfloat16,
            use_kernels=False,
        )
        revision = resolved_revision(spec)
        if revision != spec.revision:
            raise RuntimeError(f"loaded revision {revision}, expected {spec.revision}")
        self.setup(spec, tokenizer, model, max_new_tokens)

    def setup(self, spec: LLMSpec, tokenizer: Any, model: Any, max_new_tokens: int) -> None:
        """Everything after loading, shared with daleel.generation.saved."""
        self.spec = spec
        self.revision = spec.revision
        self.max_new_tokens = max_new_tokens
        self.tokenizer = tokenizer
        self.model = model.eval()
        self.context_window = self.model.config.get_text_config().max_position_embeddings
        stops = spec.stop_tokens or (self.tokenizer.eos_token,)
        self.stop_ids = [self.tokenizer.convert_tokens_to_ids(t) for t in stops]
        if self.tokenizer.unk_token_id in self.stop_ids:
            raise ValueError(f"a stop token in {stops} is not in the vocabulary")
        pad = self.tokenizer.pad_token_id
        self.pad_id = pad if pad is not None else self.stop_ids[0]

    def info(self) -> dict[str, Any]:
        return {
            "model_id": self.spec.model_id,
            "revision": self.revision,
            "model_class": self.spec.model_class,
            "quantization": "bitsandbytes nf4, double quant, bf16 compute",
            "context_window": self.context_window,
            "max_new_tokens": self.max_new_tokens,
            "decoding": "greedy",
            "chat_template_kwargs": dict(self.spec.chat_template_kwargs),
            "stop_ids": self.stop_ids,
        }

    def render(self, messages: Sequence[Message]) -> str:
        return self.tokenizer.apply_chat_template(
            list(messages),
            tokenize=False,
            add_generation_prompt=True,
            **self.spec.chat_template_kwargs,
        )

    def encode_text(self, text: str) -> list[int]:
        return self.tokenizer(text, add_special_tokens=False).input_ids

    def encode(self, messages: Sequence[Message]) -> list[int]:
        return self.encode_text(self.render(messages))

    def next_token_logprobs(self, ids: Sequence[int], token_ids: Sequence[int]) -> list[float]:
        """Log probabilities of token_ids as the token after ids, softmax over the vocabulary."""
        import torch

        if len(ids) > self.context_window:
            raise ValueError(f"prompt of {len(ids)} tokens exceeds the context window")
        x = torch.tensor([list(ids)], device=self.model.device)
        with torch.inference_mode():
            logits = self.model(
                input_ids=x, attention_mask=torch.ones_like(x), use_cache=False, logits_to_keep=1
            ).logits[0, -1]
        return torch.log_softmax(logits.float(), dim=-1)[list(token_ids)].tolist()

    def count_tokens(self, messages: Sequence[Message]) -> int:
        return len(self.encode(messages))

    def generate(self, messages: Sequence[Message]) -> Generation:
        import torch

        prompt = self.encode(messages)
        if len(prompt) + self.max_new_tokens > self.context_window:
            raise ValueError(f"prompt of {len(prompt)} tokens leaves no room to generate")
        ids = torch.tensor([prompt], device=self.model.device)
        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.inference_mode():
            out = self.model.generate(
                ids,
                attention_mask=torch.ones_like(ids),
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                max_new_tokens=self.max_new_tokens,
                eos_token_id=self.stop_ids,
                pad_token_id=self.pad_id,
            )
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        new = out[0, len(prompt) :].tolist()
        stopped = bool(new) and new[-1] in self.stop_ids
        return Generation(
            text=self.tokenizer.decode(new, skip_special_tokens=True).strip(),
            prompt_tokens=len(prompt),
            new_tokens=len(new),
            hit_max_tokens=not stopped and len(new) >= self.max_new_tokens,
            seconds=round(seconds, 2),
        )
