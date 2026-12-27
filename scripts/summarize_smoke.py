"""Write docs/zerogpu_smoke.json, a short summary of the full ZeroGPU smoke test report.

uv run python scripts/summarize_smoke.py PATH_TO_zerogpu_report.json

The report itself is not committed. The summary keeps versions, GPU, timings and the comparison of
each case with the local reference run, and the report's sha256. It leaves out the output texts.
The report counts a case where G6 did not run as g6_identical; the summary counts only the cases
with a G6 score and records how many there are as g6_cases.
"""

import argparse
import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

OUTPUT = Path("docs") / "zerogpu_smoke.json"
GPU_KEYS = ("name", "total_memory_gib", "attention")
CASE_KEYS = ("prompt_tokens", "new_tokens", "decision", "reason", "g6_score")
COMPARISON_KEYS = (
    "text_identical",
    "token_counts_identical",
    "citations_identical",
    "decision_identical",
    "verifier_prompt_identical",
    "tensor_hashes_match",
    "g6_reference",
    "g6_abs_diff",
)
TIMING_KEYS = (
    "queue_and_setup_seconds",
    "gpu_function_seconds",
    "first_token_seconds",
    "generation_seconds",
    "decode_tokens_per_second",
    "verify_seconds",
)


def pick(source: Mapping[str, Any], keys: Sequence[str]) -> dict[str, Any]:
    return {k: source[k] for k in keys}


def with_g6_counts(
    summary: Mapping[str, Any], results: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """The report's summary with g6_identical counted over the cases that have a G6 score."""
    scored = [r for r in results if r["g6_score"] is not None]
    identical = sum(r["comparison"]["g6_identical"] for r in scored)
    return {
        **summary,
        "same_as_reference": {**summary["same_as_reference"], "g6_identical": identical},
        "g6_cases": len(scored),
    }


def summarize(raw: bytes) -> dict[str, Any]:
    report = json.loads(raw.decode("utf-8-sig"))
    results = report["results"]
    gpus = [pick(r["gpu"], GPU_KEYS) for r in results]
    if any(g != gpus[0] for g in gpus):
        raise ValueError("cases ran on different GPUs")
    startup = report["startup"]
    return {
        "report_sha256": hashlib.sha256(raw).hexdigest(),
        "question_set": report["reference"]["question_set"],
        "reference": pick(report["reference"], ("gpu", "versions")),
        "zerogpu": {
            "gpu": {
                **gpus[0],
                "peak_reserved_gib": max(r["gpu"]["peak_reserved_gib"] for r in results),
            },
            "versions": startup["versions"],
        },
        "models": {
            role: {
                **pick(startup[role], ("repo_id", "revision", "load_seconds")),
                "weights_sha256": startup[role]["files"]["weights_sha256"],
            }
            for role in ("generator", "verifier")
        },
        "summary": with_g6_counts(report["summary"], results),
        "cases": [
            {
                "id": r["id"],
                **pick(r, CASE_KEYS),
                "comparison": pick(r["comparison"], COMPARISON_KEYS),
                "timing": pick(r["timing"], TIMING_KEYS),
            }
            for r in results
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    data = json.dumps(summarize(args.report.read_bytes()), ensure_ascii=False, indent=2) + "\n"
    OUTPUT.write_text(data, encoding="utf-8", newline="\n")
    print(f"wrote {OUTPUT.as_posix()}")


if __name__ == "__main__":
    main()
