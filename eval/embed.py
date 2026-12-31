"""The small embedding model as a retrieval baseline (multilingual-e5-small, MIT).

Its packages are not dependencies of this project. They are pulled in for one run:

    uv run --with numpy==2.6.0 --with tokenizers==0.23.3 --with onnxruntime==1.32.0 \
        python -m eval.embed run --model int8
    uv run --with ... python -m eval.embed timing

The model files come from huggingface.co/intfloat/multilingual-e5-small at
commit 614241f622f53c4eeff9890bdc4f31cfecc418b3 and stay in data/models/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from eval.bm25 import issue_text
from eval.dataset import DEV_REPOS, load_corpus, load_rows
from eval.run_bm25 import KEEP, OUT, wanted

MODEL_DIR = Path("data") / "models" / "multilingual-e5-small"
SHA256_START = {
    "model_int8.onnx": "dd476dd0c2514e9b",
    "model_fp32.onnx": "ca456c06b3a9505d",
    "tokenizer.json": "0b44a9d7b51c3c62",
}
MAX_TOKENS = 256
BODY_CHARS = 2000


def check_files(models: list[str]) -> None:
    for name in ["tokenizer.json", *(f"model_{m}.onnx" for m in models)]:
        with (MODEL_DIR / name).open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        if not digest.startswith(SHA256_START[name]):
            raise SystemExit(f"{name} is not the pinned file")


class Encoder:
    def __init__(self, model: str, provider: str, threads: int) -> None:
        options = ort.SessionOptions()
        options.log_severity_level = 3
        if threads:
            options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(
            str(MODEL_DIR / f"model_{model}.onnx"), options, providers=[provider]
        )
        self.inputs = {i.name for i in self.session.get_inputs()}
        self.tokenizer = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
        self.tokenizer.enable_truncation(MAX_TOKENS)
        self.tokenizer.enable_padding(pad_id=1, pad_token="<pad>")

    def encode(self, texts: list[str]) -> Any:
        # e5 asks for this prefix on both sides when the task is symmetric.
        batch = self.tokenizer.encode_batch(["query: " + t for t in texts])
        ids = np.array([b.ids for b in batch], dtype=np.int64)
        mask = np.array([b.attention_mask for b in batch], dtype=np.int64)
        feed = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in self.inputs:
            feed["token_type_ids"] = np.zeros_like(ids)
        hidden = self.session.run(None, feed)[0]
        weights = mask[:, :, None].astype(hidden.dtype)
        mean = (hidden * weights).sum(axis=1) / weights.sum(axis=1)
        return (mean / np.linalg.norm(mean, axis=1, keepdims=True)).astype(np.float32)


def texts_of(repo: str) -> tuple[Any, list[str]]:
    corpus = load_corpus(repo, max(r.number for r in load_rows(repo)))
    texts = [
        issue_text(t, b, title_weight=1, body_chars=BODY_CHARS)
        for t, b in zip(corpus.titles, corpus.bodies, strict=True)
    ]
    return corpus, texts


def vectors(repo: str, model: str, encoder: Encoder, texts: list[str], batch: int) -> Any:
    path = OUT / "vectors" / f"{repo.replace('/', '__')}_{model}.npy"
    if path.exists():
        return np.load(path)
    # Similar lengths together, so short issues are not padded to the longest one.
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    result = np.zeros((len(texts), 384), dtype=np.float32)
    for start in range(0, len(order), batch):
        chosen = order[start : start + batch]
        result[chosen] = encoder.encode([texts[i] for i in chosen])
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, result)
    return result


def run(repos: list[str], model: str, provider: str, threads: int, batch: int, full: bool) -> None:
    encoder = Encoder(model, provider, threads)
    lines = []
    for repo in repos:
        started = time.perf_counter()
        corpus, texts = texts_of(repo)
        matrix = vectors(repo, model, encoder, texts, batch)
        print(f"{repo}: {len(texts)} issues, {time.perf_counter() - started:.0f} s", flush=True)
        for row in wanted(load_rows(repo), full):
            at = corpus.position[row.number]
            scores = matrix[:at] @ matrix[at]
            best = np.argsort(-scores, kind="stable")[:KEEP]
            lines.append(
                {
                    "repo": repo,
                    "number": row.number,
                    "candidates": [corpus.numbers[i] for i in best],
                    "scores": [round(float(scores[i]), 4) for i in best],
                }
            )
    part = "" if len(repos) == len(DEV_REPOS) else "_part"
    name = f"e5small_{model}{part}{'_full' if full else ''}.jsonl"
    (OUT / name).write_bytes("".join(json.dumps(r) + "\n" for r in lines).encode("utf-8"))


def timing(models: list[str], threads: int) -> None:
    """What it would cost on a machine with this many CPU threads."""
    _, texts = texts_of("astral-sh/uv")
    sample = texts[:: len(texts) // 320][:320]
    for model in models:
        started = time.perf_counter()
        encoder = Encoder(model, "CPUExecutionProvider", threads)
        loaded = time.perf_counter() - started
        ordered = sorted(sample, key=len)
        started = time.perf_counter()
        for i in range(0, len(ordered), 16):
            encoder.encode(ordered[i : i + 16])
        per_second = len(ordered) / (time.perf_counter() - started)
        single = []
        for text in sample[:40]:
            started = time.perf_counter()
            encoder.encode([text])
            single.append(time.perf_counter() - started)
        print(
            json.dumps(
                {
                    "model": model,
                    "threads": threads,
                    "load_seconds": round(loaded, 2),
                    "issues_per_second": round(per_second, 1),
                    "one_issue_seconds_median": round(sorted(single)[20], 3),
                    "one_issue_seconds_max": round(max(single), 3),
                    "file_bytes": (MODEL_DIR / f"model_{model}.onnx").stat().st_size,
                }
            )
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=["run", "timing"])
    parser.add_argument("--model", choices=["int8", "fp32"], default="fp32")
    parser.add_argument("--provider", default="CPUExecutionProvider")
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--repos", nargs="*", default=list(DEV_REPOS))
    parser.add_argument("--full", action="store_true")
    options = parser.parse_args(argv)
    check_files([options.model])
    if options.what == "timing":
        timing([options.model], options.threads or 4)
    else:
        run(
            options.repos,
            options.model,
            options.provider,
            options.threads,
            options.batch,
            options.full,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
