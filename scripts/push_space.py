"""Check the live demo's Space package and upload it to Hugging Face. Dry run by default.

uv run --group demo python scripts/push_space.py               every check, no network
uv run --group demo python scripts/push_space.py --stage DIR   also write the package to DIR
uv run --group demo python scripts/push_space.py --push        real upload, maintainer only
    --push --allow-public                                      also when the Space is public

The package is the explicit allowlist FILES and nothing else. Every mode checks it first: no local
paths or tokens, exact pins that agree with what the ZeroGPU build installs, preloaded models at
the revisions the code loads, the frozen data files, and article vectors made from this corpus by
this encoder revision. The vectors come from .cache/demo, which the demo fills on its first start.

--push needs a clean git tree. It uses the existing local login, which huggingface_hub finds by
itself; this script never reads or prints it. A new Space is always created private. A Space that
exists and is public is refused unless --allow-public is given. Visibility is never changed.
"""

import argparse
import hashlib
import json
import re
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from daleel.eval.compare import cache_path
from daleel.generation import saved
from daleel.generation.pipeline import selected_retriever
from daleel.retrieval.chunks import chunk_articles, select_articles
from daleel.retrieval.dense import vectors_key
from daleel.retrieval.encoders import encoder_fingerprint

ROOT = Path(__file__).resolve().parent.parent
OWNER = "Muath-S-Alshammari"
SPACE_ID = f"{OWNER}/daleel-demo"
HARDWARE = "zero-a10g"
# What the ZeroGPU build adds to `pip install -r requirements.txt`, from its log of 2026-12-26.
# The platform can change these at any time; a new build log is the source to update them from.
PLATFORM_REQUIREMENTS = (
    "torch<=2.13.0",
    "gradio[oauth,mcp]==6.34.0",
    "uvicorn>=0.14.0",
    "websockets>=10.4",
    "spaces==0.52.1",
    "requests",
)

CONFIG = "configs/final_eval.json"
CORPUS = "data/corpus/labor_law.jsonl"
VECTORS_DIR = "data/vectors"  # as in demo/data.py
LOCAL_VECTORS_DIR = Path(".cache") / "demo"
VECTORS_PRECISION = "fp32"  # as in demo/data.py
MODULES = (
    "__init__.py",
    "report.py",
    "corpus/__init__.py",
    "corpus/build.py",
    "corpus/fetch.py",
    "corpus/parse_boe.py",
    "eval/__init__.py",
    "eval/compare.py",
    "eval/final.py",
    "eval/golden.py",
    "eval/perturb.py",
    "eval/retrieval.py",
    "generation/__init__.py",
    "generation/citations.py",
    "generation/gate.py",
    "generation/llm.py",
    "generation/pipeline.py",
    "generation/prompt.py",
    "generation/rescore.py",
    "generation/run.py",
    "generation/saved.py",
    "generation/verify.py",
    "retrieval/__init__.py",
    "retrieval/bm25.py",
    "retrieval/chunks.py",
    "retrieval/dense.py",
    "retrieval/encoders.py",
    "retrieval/fusion.py",
    "text/__init__.py",
    "text/normalize.py",
    "text/numbers.py",
)
SAME_PATH = (
    "demo/app.py",
    "demo/data.py",
    "demo/live.py",
    "demo/style.css",
    CONFIG,
    CORPUS,
    "data/corpus/labor_law.meta.json",
    "data/dev/dev_v1.jsonl",
    "data/dev/dev_v1.meta.json",
    "data/golden/golden_v1.jsonl",
    "data/golden/golden_v1.meta.json",
    "results/generation/final_allam.json",
    "results/generation/final_allam.jsonl",
    "results/generation/final_qwen.json",
    "results/generation/final_qwen.jsonl",
)
# Path in the Space -> path in this repo. The daleel package sits next to app.py, where Python
# finds it without an install step.
FILES = {
    "README.md": "space/README.md",
    "requirements.txt": "space/requirements.txt",
    **{path: path for path in SAME_PATH},
    **{f"demo/daleel/{path}": f"src/daleel/{path}" for path in MODULES},
}
BINARY = ".npz"
FORBIDDEN = {
    "local path": re.compile(r"(?<![A-Za-z])[A-Za-z]:[\\/]|Users[\\/]|/home/|/mnt/[a-z]/", re.I),
    "token": re.compile(
        r"hf_[A-Za-z0-9]{16,}|sk-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9]{16,}|github_pat_\w{16,}"
        r"|AKIA[0-9A-Z]{16}|eyJ[\w-]{10,}\.[\w-]{10,}|PRIVATE KEY|Bearer\s+[\w.-]{16,}"
    ),
}

Package = Mapping[str, bytes]


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def vectors_name(corpus: bytes) -> str:
    spec, chunk_tokens = selected_retriever()
    return cache_path(Path(), spec, chunk_tokens, sha256(corpus)).name


def read_package(root: Path = ROOT) -> dict[str, bytes]:
    """Every allowlisted file and the vectors; text with LF line ends whatever git checked out."""
    package = {
        name: (root / source).read_bytes().replace(b"\r\n", b"\n") for name, source in FILES.items()
    }
    vectors = vectors_name(package[CORPUS])
    package[f"{VECTORS_DIR}/{vectors}"] = (root / LOCAL_VECTORS_DIR / vectors).read_bytes()
    return package


def text_problems(package: Package) -> list[str]:
    out = []
    for name, data in package.items():
        if name.endswith(BINARY):
            continue
        for kind, pattern in FORBIDDEN.items():
            if found := pattern.search(data.decode("utf-8")):
                line = data.decode("utf-8")[: found.start()].count("\n") + 1
                out.append(f"{name} looks like it holds a {kind} (near line {line})")
    return out


def pin_problems(requirements: str, readme: str) -> list[str]:
    """Every line is an exact pin and no pin conflicts with what the platform installs."""
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name

    platform = {canonicalize_name(r.name): r for r in map(Requirement, PLATFORM_REQUIREMENTS)}
    out = []
    for line in filter(None, map(str.strip, requirements.splitlines())):
        pin = re.fullmatch(r"([\w.-]+)==([\w.+-]+)", line)
        if not pin:
            out.append(f"requirements.txt: {line!r} is not an exact pin")
            continue
        wanted = platform.get(canonicalize_name(pin[1]))
        if wanted and not wanted.specifier.contains(pin[2], prereleases=True):
            out.append(f"requirements.txt pins {line}, the ZeroGPU build installs {wanted}")
    sdk = re.findall(r"^sdk_version: (\S+)$", readme, re.M)
    if len(sdk) != 1 or not platform["gradio"].specifier.contains(sdk[0]):
        out.append(f"README sdk_version {sdk} does not match {platform['gradio']}")
    return out


def preload_problems(readme: str) -> list[str]:
    """The README preloads exactly the repos and revisions that the code loads."""
    rows = re.findall(r"^  - ([\w.-]+/[\w.-]+) (\S+) ([0-9a-f]{40})$", readme, re.M)
    found = {repo: (revision, files.split(",")) for repo, files, revision in rows}
    spec, _ = selected_retriever()
    wanted = {m.repo_id: m.revision for m in (saved.GENERATOR, saved.VERIFIER)}
    wanted[spec.model_id] = spec.revision
    out = []
    if {repo: revision for repo, (revision, _) in found.items()} != wanted:
        out.append(f"README preloads {sorted(found)}, not the revisions the code loads")
    for model in (saved.GENERATOR, saved.VERIFIER):
        if model.repo_id in found and set(found[model.repo_id][1]) != set(saved.FILES):
            out.append(f"README preloads other files of {model.repo_id} than the code loads")
    return out


def data_problems(package: Package) -> list[str]:
    """Corpus, golden and dev files have the sha256 that configs/final_eval.json froze."""
    config = json.loads(package[CONFIG])
    wanted = {CORPUS: config["labor_law_sha256"]}
    for folder, entry in config["question_sets"].items():
        wanted[f"data/{folder}/{entry['file']}"] = entry["sha256"]
    return [
        f"{name} does not have the sha256 in {CONFIG}"
        for name, want in wanted.items()
        if sha256(package[name]) != want
    ]


def vector_problems(path: Path, corpus: bytes) -> list[str]:
    """The vectors' sha256 key covers the encoder revision, its precision and every chunk."""
    spec, chunk_tokens = selected_retriever()
    articles = [json.loads(line) for line in corpus.decode("utf-8").splitlines() if line.strip()]
    texts = chunk_articles(select_articles(articles), chunk_tokens).texts
    with np.load(path) as data:
        key, vectors = str(data["fingerprint"]), data["vectors"]
    out = []
    if key != vectors_key(encoder_fingerprint(spec, VECTORS_PRECISION), texts):
        out.append(f"{path.name} was not made from this corpus by {spec.model_id}@{spec.revision}")
    if len(vectors) != len(texts):
        out.append(f"{path.name} has {len(vectors)} vectors for {len(texts)} chunks")
    elif not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-3):
        out.append(f"{path.name} has vectors that are not normalized")
    return out


def package_problems(package: Package, root: Path = ROOT) -> list[str]:
    readme = package["README.md"].decode("utf-8")
    corpus = package[CORPUS]
    return [
        *text_problems(package),
        *pin_problems(package["requirements.txt"].decode("utf-8"), readme),
        *preload_problems(readme),
        *data_problems(package),
        *vector_problems(root / LOCAL_VECTORS_DIR / vectors_name(corpus), corpus),
    ]


def stage(package: Package, folder: Path) -> None:
    if folder.exists() and any(folder.iterdir()):
        raise ValueError(f"{folder} is not empty")
    for name, data in package.items():
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def git(*args: str) -> str:
    done = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True)
    return done.stdout.strip()


def push(package: Package, allow_public: bool = False) -> int:
    from huggingface_hub import CommitOperationAdd, HfApi, SpaceHardware
    from huggingface_hub.errors import RepositoryNotFoundError

    if git("status", "--porcelain"):
        print("REFUSED: the git tree is not clean; commit first")
        return 1
    commit_id = git("rev-parse", "--short", "HEAD")
    api = HfApi()
    user = api.whoami()["name"]
    if user != OWNER:
        print(f"REFUSED: logged in as {user}, expected {OWNER}")
        return 1
    try:
        exists, private = True, api.space_info(SPACE_ID).private
    except RepositoryNotFoundError:
        exists, private = False, None
    if exists and private is not True and not allow_public:
        print(f"REFUSED: {SPACE_ID} exists and is not private; --allow-public updates it as it is")
        return 1
    if not exists:
        api.create_repo(
            SPACE_ID,
            repo_type="space",
            space_sdk="gradio",
            space_hardware=SpaceHardware(HARDWARE),
            private=True,
        )
        if api.space_info(SPACE_ID).private is not True:
            print(f"REFUSED: {SPACE_ID} was created but is not private; nothing uploaded")
            return 1
    commit = api.create_commit(
        SPACE_ID,
        repo_type="space",
        operations=[CommitOperationAdd(name, data) for name, data in package.items()],
        commit_message=f"Daleel demo from {commit_id}",
    )
    print(f"pushed {SPACE_ID}: {commit.commit_url}")
    print(f"private: {api.space_info(SPACE_ID).private}")
    extra = set(api.list_repo_files(SPACE_ID, repo_type="space")) - package.keys()
    print(f"in the Space but not in the package: {sorted(extra - {'.gitattributes'}) or 'none'}")
    requested = api.get_space_runtime(SPACE_ID).requested_hardware
    print(f"requested hardware: {requested}")
    if requested != HARDWARE:
        print("select ZeroGPU under Settings > Space hardware")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--push", action="store_true", help="really upload; default is a dry run")
    mode.add_argument("--stage", type=Path, metavar="DIR", help="write the package to an empty DIR")
    parser.add_argument(
        "--allow-public", action="store_true", help="with --push: update a Space that is public"
    )
    args = parser.parse_args(argv)
    if args.allow_public and not args.push:
        parser.error("--allow-public needs --push")

    print(f"target: https://huggingface.co/spaces/{SPACE_ID} (gradio; private when created)")
    try:
        package = read_package()
    except FileNotFoundError as exc:
        print(f"REFUSED: {Path(exc.filename).relative_to(ROOT).as_posix()} is missing")
        return 1
    for name, data in package.items():
        print(f"  {len(data):>9,}  {sha256(data)[:12]}  {name}")
    print(f"  {sum(map(len, package.values())):>9,}  total, {len(package)} files")
    problems = package_problems(package)
    if problems:
        print("REFUSED:", *problems, sep="\n  ")
        return 1
    print(
        "all checks passed: allowlist, local paths, tokens, exact pins, platform requirements,"
        " model revisions, frozen data, article vectors"
    )
    if args.push:
        return push(package, args.allow_public)
    if args.stage:
        stage(package, args.stage)
        print(f"wrote the package to {args.stage}")
    print("dry run: nothing created or uploaded, no network used; add --push to upload")
    return 0


if __name__ == "__main__":
    sys.exit(main())
