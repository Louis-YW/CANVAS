#!/usr/bin/env python3
"""Reference H1 runner for parser-aligned, stroke-wise AAA.

The runner starts from the caption/SVG prefix and commits exactly one sampled
parser-complete Path (or legal terminal block) at each boundary. It scores only
the supplied caption and generated SVG, never a sample-specific reference or
label.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType
from typing import Any, Callable, Iterable, Sequence

try:
    from transformers import AutoTokenizer
except ImportError:  # pragma: no cover - optional inference dependency
    AutoTokenizer = None  # type: ignore[assignment,misc]

try:
    from vllm import LLM, SamplingParams
except ImportError:  # pragma: no cover - optional inference dependency
    LLM = None  # type: ignore[assignment,misc]
    SamplingParams = None  # type: ignore[assignment,misc]

try:
    from .core import (
        END_PATH,
        END_STYLE,
        END_SVG,
        IndependentSeedLedger,
        allocate_fresh_rollouts,
        categorical_draw,
        corrected_particle_distribution,
        duplicate_multiplicity,
        future_log_contribution,
        rejection_conditioned_current_log_factor,
        validate_first_hit_block,
    )
except ImportError:  # pragma: no cover - supports direct script execution
    from core import (
        END_PATH,
        END_STYLE,
        END_SVG,
        IndependentSeedLedger,
        allocate_fresh_rollouts,
        categorical_draw,
        corrected_particle_distribution,
        duplicate_multiplicity,
        future_log_contribution,
        rejection_conditioned_current_log_factor,
        validate_first_hit_block,
    )


REWARD_READY_PREFIX = "STRICT_AAA_REWARD_READY\t"
REWARD_RESPONSE_PREFIX = "STRICT_AAA_REWARD_RESPONSE\t"


def future_horizon_spec(args: argparse.Namespace | None = None) -> dict[str, Any]:
    """Return the method's fixed one-stroke (H1) horizon."""
    if args is not None:
        requested = getattr(args, "future_horizon_strokes", None)
        legacy = getattr(args, "future_horizon", None)
        if requested not in (None, 1) or legacy not in (None, 1):
            raise ValueError("the runner supports H1 only")
        if bool(getattr(args, "future_rollout_to_eos", False)):
            raise ValueError("rollout-to-EOS is not part of the public H1 runner")
    return {
        "variant": "H1",
        "future_horizon_strokes": 1,
        "future_rollout_to_eos": False,
        "candidate_stroke_counts_toward_horizon": False,
    }


def normalize_future_horizon_args(args: argparse.Namespace) -> dict[str, Any]:
    spec = future_horizon_spec(args)
    args.future_horizon_strokes = spec["future_horizon_strokes"]
    args.future_rollout_to_eos = spec["future_rollout_to_eos"]
    # The legacy flag is input-only; clear it after normalization so
    # repeated normalization is idempotent.
    args.future_horizon = None
    args.future_horizon_variant = "H1"
    return spec


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument(
        "--model-freeze",
        type=Path,
        default=None,
        help="optional local model metadata/hash manifest",
    )
    parser.add_argument(
        "--adapter",
        type=Path,
        default=Path(__file__).with_name("adapters") / "vhector.py",
        help="adapter module (defaults to the bundled vHector thin adapter)",
    )
    parser.add_argument(
        "--grammar-module",
        type=Path,
        default=Path(__file__).with_name("vhector_grammar.py"),
        help="grammar module (defaults to the bundled DFA)",
    )
    parser.add_argument(
        "--upstream-code",
        type=Path,
        default=None,
        help="path to the compatible upstream serializer code; alternatively set VHECTOR_CODE",
    )
    parser.add_argument("--reward-worker", type=Path, required=True)
    parser.add_argument("--scorer-config", type=Path, required=True)
    parser.add_argument(
        "--metric-python",
        type=Path,
        default=Path(sys.executable),
        help="Python executable used to launch the external reward worker",
    )
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--physical-gpu", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--limit-samples", type=int, default=0)
    parser.add_argument("--candidate-count", type=int, default=2)
    parser.add_argument("--candidate-attempt-multiplier", type=int, default=1)
    parser.add_argument("--full-support-attempt-multiplier", type=int, default=1)
    parser.add_argument("--candidate-support-rounds", type=int, default=8)
    parser.add_argument("--pilot-rollouts", type=int, default=2)
    parser.add_argument("--fresh-cost-budget", type=float, default=8.0)
    parser.add_argument("--fresh-rollouts-min", type=int, default=1)
    parser.add_argument("--fresh-rollouts-max", type=int, default=3)
    parser.set_defaults(
        future_horizon_strokes=1,
        future_rollout_to_eos=False,
        future_horizon=None,
    )
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--beta", type=float, default=64.0)
    parser.add_argument("--failure-epsilon", type=float, default=1e-4)
    parser.add_argument(
        "--candidate-proposal",
        choices=("full_support_rejection", "restricted"),
        default="restricted",
    )
    parser.add_argument("--proposal-temperature", type=float, default=1.0)
    parser.add_argument("--proposal-top-p", type=float, default=1.0)
    parser.add_argument("--proposal-top-k", type=int, default=0)
    parser.add_argument("--grammar-filter", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--candidate-terminal-logit-bias", type=float, default=0.0)
    parser.add_argument(
        "--future-proposal",
        choices=("base_p", "restricted"),
        default="base_p",
    )
    parser.add_argument("--future-proposal-temperature", type=float, default=1.0)
    parser.add_argument("--future-proposal-top-p", type=float, default=1.0)
    parser.add_argument("--future-proposal-top-k", type=int, default=0)
    parser.add_argument(
        "--future-grammar-filter",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument("--max-block-tokens", type=int, default=8192)
    parser.add_argument("--candidate-max-block-tokens", type=int, default=0)
    parser.add_argument("--future-max-block-tokens", type=int, default=0)
    parser.add_argument("--max-model-len", type=int, default=16384)
    parser.add_argument("--max-strokes", type=int, default=64)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.62)
    parser.add_argument("--max-num-seqs", type=int, default=256)
    parser.add_argument("--max-num-batched-tokens", type=int, default=65536)
    parser.add_argument("--reward-render-workers", type=int, default=16)
    parser.add_argument("--reward-render-timeout-seconds", type=float, default=30.0)
    parser.add_argument("--reward-semantic-batch-size", type=int, default=64)
    parser.add_argument("--continue-on-error", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    normalize_future_horizon_args(args)
    return args


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_json(value: Any) -> str:
    return sha256_bytes(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def algorithm_config_identity(frozen: dict[str, Any]) -> dict[str, Any]:
    """Remove task-specific fields from the reproducibility identity."""
    return {
        **frozen,
        "model_audit": {
            key: value
            for key, value in dict(frozen.get("model_audit", {})).items()
            if key != "tasks_sha256"
        },
        "files": {
            key: value
            for key, value in dict(frozen["files"]).items()
            if key != "tasks"
        },
    }


def atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    temporary.write_text(value, encoding="utf-8")
    os.replace(temporary, path)


def atomic_json(path: Path, value: Any) -> None:
    atomic_text(path, json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


def archive_runtime_snapshot(
    args: argparse.Namespace,
    config: dict[str, Any],
    *,
    entrypoint: Path,
) -> dict[str, Any]:
    """Freeze every executable/config/task byte stream named by this run."""
    destination = args.output_root / "code_snapshot"
    if destination.exists():
        receipt = json.loads(
            (destination / "snapshot_receipt.json").read_text(encoding="utf-8")
        )
        if receipt.get("config_hash") != config["config_hash"]:
            raise RuntimeError("code snapshot configuration mismatch on resume")
        for row in receipt["files"]:
            if sha256_file(Path(row["snapshot"])) != row["sha256"]:
                raise RuntimeError("code snapshot hash mismatch on resume")
        return receipt

    sources = {
        "runner": Path(__file__).resolve(),
        "core": Path(__file__).with_name("core.py").resolve(),
        "adapter": args.adapter.resolve(),
        "grammar": args.grammar_module.resolve(),
        "reward_worker": args.reward_worker.resolve(),
        "scorer": args.scorer_config.resolve(),
        "tasks": args.tasks.resolve(),
    }
    if args.model_freeze is not None:
        sources["model_freeze"] = args.model_freeze.resolve()
    expected = dict(config["files"])
    if entrypoint.resolve() != Path(__file__).resolve():
        sources["entrypoint"] = entrypoint.resolve()
        expected["entrypoint"] = config["files"]["entrypoint"]
    temporary = Path(
        tempfile.mkdtemp(prefix="code_snapshot.tmp.", dir=args.output_root)
    )
    try:
        rows = []
        for role, source in sources.items():
            observed = sha256_file(source)
            if observed != expected[role]:
                raise RuntimeError(f"live run source hash mismatch: {role}")
            snapshot_path = temporary / source.name
            shutil.copyfile(source, snapshot_path)
            if sha256_file(snapshot_path) != observed:
                raise RuntimeError(f"copied run source hash mismatch: {role}")
            rows.append(
                {
                    "role": role,
                    "source": str(source),
                    "snapshot": str((destination / source.name).resolve()),
                    "sha256": observed,
                }
            )
        receipt = {
            "schema_version": 1,
            "config_hash": config["config_hash"],
            "files": rows,
        }
        atomic_json(temporary / "snapshot_receipt.json", receipt)
        os.replace(temporary, destination)
        return receipt
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except Exception as exc:
                raise RuntimeError(f"invalid JSON at {path}:{line_number}") from exc


def load_module(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def chosen_logprob(token_id: int, table: Any) -> float:
    if table is None:
        return float("nan")
    entry = table.get(int(token_id))
    return float(entry.logprob) if entry is not None else float("nan")


def engine_seed(record: dict[str, Any]) -> int:
    # vLLM/PyTorch accept signed 64-bit seeds.  Use the ledger's full unique
    # 63-bit value directly; truncating to 31 bits would create birthday
    # collisions at the multi-million-event scale of the full run.
    seed = int(record["seed"])
    if not 0 <= seed < 2**63:
        raise ValueError("engine seed is outside signed 64-bit range")
    return seed


@dataclass
class GeneratedBlock:
    token_ids: list[int]
    proposal_logprobs: list[float]
    event: dict[str, Any]
    finish_reason: str | None
    stop_reason: str | int | None
    allowance: int
    wall_seconds: float
    proposal_first_token_top_logprobs: dict[str, float] = field(
        default_factory=dict
    )

    @property
    def proposal_logq(self) -> float:
        return float(sum(self.proposal_logprobs))


@dataclass
class GeneratedFutureStroke:
    """One parser-first-hit future stroke, possibly continued across dispatches."""

    block: GeneratedBlock
    chunks: list[GeneratedBlock]
    validity: Any
    context_exhausted: bool


def generate_future_strokes_batch(
    llm: LLM,
    prefixes: Sequence[Sequence[int]],
    initial_events: Sequence[dict[str, Any]],
    *,
    generate_batch: Callable[..., list[GeneratedBlock]],
    continuation_event: Callable[[int, int], dict[str, Any]],
    temperature: float,
    top_p: float,
    top_k: int,
    grammar_filter: bool,
    grammar_module: ModuleType,
    dispatch_token_cap: int,
    max_model_len: int,
) -> list[GeneratedFutureStroke]:
    """Generate through the next structural boundary without a short token cap.

    ``dispatch_token_cap`` remains the frozen batching/cost unit.  A length
    finish at that cap is continued from the exact sampled prefix, with a new
    independently receipted stochastic event.  The only length limit that may
    terminate a future stroke is exhaustion of ``max_model_len``.
    """
    if len(prefixes) != len(initial_events):
        raise ValueError("future-stroke generation arrays disagree")
    if dispatch_token_cap < 1 or max_model_len < 1:
        raise ValueError("future-stroke generation limits must be positive")
    states = [
        {
            "prefix": list(map(int, prefix)),
            "tokens": [],
            "logprobs": [],
            "chunks": [],
            "validity": None,
            "context_exhausted": False,
            "done": False,
        }
        for prefix in prefixes
    ]
    pending = list(range(len(states)))
    events_by_index = {
        index: dict(event) for index, event in enumerate(initial_events)
    }
    chunk_index_by_state = {index: 0 for index in pending}
    while pending:
        blocks = generate_batch(
            llm,
            [
                [*states[index]["prefix"], *states[index]["tokens"]]
                for index in pending
            ],
            [events_by_index[index] for index in pending],
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            grammar_filter=grammar_filter,
            grammar_module=grammar_module,
            max_block_tokens=dispatch_token_cap,
            max_model_len=max_model_len,
        )
        next_pending: list[int] = []
        for index, chunk in zip(pending, blocks):
            state = states[index]
            before = len(state["tokens"])
            state["chunks"].append(chunk)
            state["tokens"].extend(chunk.token_ids)
            state["logprobs"].extend(chunk.proposal_logprobs)
            validity = validate_first_hit_block(
                state["tokens"], prefix_has_visible_block=True
            )
            state["validity"] = validity
            if validity.valid:
                state["done"] = True
                continue
            resumable_length = (
                validity.reason == "no_first_hit_boundary"
                and chunk.finish_reason == "length"
            )
            consumed = len(state["prefix"]) + len(state["tokens"])
            if resumable_length and consumed < max_model_len and len(state["tokens"]) > before:
                chunk_index_by_state[index] += 1
                events_by_index[index] = continuation_event(
                    index, chunk_index_by_state[index]
                )
                next_pending.append(index)
                continue
            state["context_exhausted"] = bool(
                resumable_length and consumed >= max_model_len
            )
            state["done"] = True
        pending = next_pending

    results = []
    for state in states:
        chunks = list(state["chunks"])
        if not chunks or state["validity"] is None:
            raise RuntimeError("future-stroke generation produced no auditable chunk")
        first = chunks[0]
        last = chunks[-1]
        aggregate_event = dict(first.event)
        aggregate_event["continuation_events"] = [
            dict(chunk.event) for chunk in chunks[1:]
        ]
        aggregate_event["dispatch_chunk_count"] = len(chunks)
        aggregate = GeneratedBlock(
            token_ids=list(state["tokens"]),
            proposal_logprobs=list(state["logprobs"]),
            event=aggregate_event,
            finish_reason=last.finish_reason,
            stop_reason=last.stop_reason,
            allowance=sum(int(chunk.allowance) for chunk in chunks),
            wall_seconds=sum(float(chunk.wall_seconds) for chunk in chunks),
            proposal_first_token_top_logprobs=dict(
                first.proposal_first_token_top_logprobs
            ),
        )
        results.append(
            GeneratedFutureStroke(
                block=aggregate,
                chunks=chunks,
                validity=state["validity"],
                context_exhausted=bool(state["context_exhausted"]),
            )
        )
    return results


@dataclass
class Candidate:
    identity: int
    draw_index: int
    block: GeneratedBlock
    validity: Any
    base_logp: float
    proposal_logq_without_rejection_normalizer: float
    proposal: dict[str, Any]
    svg_path: Path
    score_row: dict[str, Any]


def make_grammar_processor(
    grammar_module: ModuleType, terminal_logit_bias: float = 0.0
) -> Any:
    return grammar_module.VhectorSvgGrammarLogitsProcessor(
        terminal_logit_bias=float(terminal_logit_bias)
    )


def vllm_v1_enabled() -> bool:
    return os.environ.get("VLLM_USE_V1", "1").strip().lower() not in {
        "0",
        "false",
        "no",
    }


def grammar_sampling_kwargs(
    grammar_filter: bool,
    grammar_module: ModuleType,
    terminal_logit_bias: float = 0.0,
) -> dict[str, Any]:
    if not grammar_filter:
        return {}
    if vllm_v1_enabled():
        return {
            "extra_args": {
                "vhector_svg_grammar": True,
                "vhector_svg_terminal_logit_bias": float(terminal_logit_bias),
            }
        }
    return {
        "logits_processors": [
            make_grammar_processor(grammar_module, terminal_logit_bias)
        ]
    }


def grammar_engine_kwargs(grammar_module: ModuleType) -> dict[str, Any]:
    if not vllm_v1_enabled():
        return {}
    return {
        "logits_processors": [grammar_module.VhectorSvgGrammarV1Adapter],
    }


def generate_blocks_batch(
    llm: LLM,
    prefixes: Sequence[Sequence[int]],
    events: Sequence[dict[str, Any]],
    *,
    temperature: float,
    top_p: float,
    top_k: int,
    grammar_filter: bool,
    grammar_module: ModuleType,
    grammar_terminal_logit_bias: float = 0.0,
    max_block_tokens: int,
    max_model_len: int,
) -> list[GeneratedBlock]:
    if len(prefixes) != len(events):
        raise ValueError("generation arrays disagree")
    prompts = []
    params = []
    allowances = []
    for prefix, event in zip(prefixes, events):
        allowance = min(max_block_tokens, max_model_len - len(prefix))
        allowances.append(allowance)
        if allowance < 1:
            raise RuntimeError("no model context remains for a structural block")
        prompts.append({"prompt_token_ids": list(map(int, prefix))})
        params.append(
            SamplingParams(
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                ignore_eos=True,
                # A legal terminal block is the single END_SVG token.  The DFA
                # prevents it before any visible path; vLLM min_tokens=1 would
                # incorrectly remove terminal from q at every later boundary.
                min_tokens=0,
                max_tokens=allowance,
                stop_token_ids=[END_PATH, END_SVG],
                include_stop_str_in_output=True,
                logprobs=5,
                seed=engine_seed(event),
                detokenize=False,
                skip_special_tokens=False,
                spaces_between_special_tokens=False,
                **grammar_sampling_kwargs(
                    grammar_filter,
                    grammar_module,
                    grammar_terminal_logit_bias,
                ),
            )
        )
    started = time.perf_counter()
    outputs = llm.generate(prompts, params, use_tqdm=False)
    elapsed = time.perf_counter() - started
    if len(outputs) != len(prefixes):
        raise RuntimeError("vLLM generation output count mismatch")
    rows = []
    per_request_seconds = elapsed / max(1, len(outputs))
    for output, event, allowance in zip(outputs, events, allowances):
        result = output.outputs[0]
        tokens = [int(value) for value in result.token_ids]
        tables = result.logprobs or []
        logprobs = [chosen_logprob(token, table) for token, table in zip(tokens, tables)]
        if len(tokens) != len(logprobs) or any(not math.isfinite(value) for value in logprobs):
            raise RuntimeError("processed proposal log q missing for sampled token")
        stop_reason = result.stop_reason
        rows.append(
            GeneratedBlock(
                token_ids=tokens,
                proposal_logprobs=logprobs,
                event=event,
                finish_reason=(str(result.finish_reason) if result.finish_reason is not None else None),
                stop_reason=(
                    stop_reason
                    if isinstance(stop_reason, (str, int)) or stop_reason is None
                    else str(stop_reason)
                ),
                allowance=int(allowance),
                wall_seconds=per_request_seconds,
                proposal_first_token_top_logprobs=(
                    {
                        str(int(token)): float(entry.logprob)
                        for token, entry in tables[0].items()
                    }
                    if tables
                    else {}
                ),
            )
        )
    return rows


def score_raw_base_logp(
    llm: LLM, prefixes: Sequence[Sequence[int]], blocks: Sequence[GeneratedBlock]
) -> tuple[list[float], list[list[float]]]:
    prompts = [
        {"prompt_token_ids": [*map(int, prefix), *block.token_ids]}
        for prefix, block in zip(prefixes, blocks)
    ]
    params = [
        SamplingParams(
            temperature=0.0,
            max_tokens=1,
            prompt_logprobs=1,
            detokenize=False,
            skip_special_tokens=False,
        )
        for _ in prompts
    ]
    outputs = llm.generate(prompts, params, use_tqdm=False)
    sums = []
    per_token = []
    for prefix, block, output in zip(prefixes, blocks, outputs):
        tables = output.prompt_logprobs
        expected = len(prefix) + len(block.token_ids)
        if tables is None or len(tables) != expected:
            raise RuntimeError("raw prompt-logprob coverage mismatch")
        values = []
        for offset, token in enumerate(block.token_ids):
            value = chosen_logprob(token, tables[len(prefix) + offset])
            if not math.isfinite(value):
                raise RuntimeError("raw p missing for sampled token")
            values.append(value)
        sums.append(float(sum(values)))
        per_token.append(values)
    return sums, per_token


class RewardClient:
    def __init__(self, args: argparse.Namespace):
        self.worker_request_counter = 0
        self.worker_input_root = args.output_root / ".reward_inputs"
        self.worker_input_root.mkdir(parents=True, exist_ok=True)
        self.stderr_handle = (args.output_root / "reward_worker_stderr.log").open(
            "a", encoding="utf-8"
        )
        self.process = subprocess.Popen(
            [
                str(args.metric_python),
                str(args.reward_worker),
                "--device",
                "cuda:0",
                "--scorer-config",
                str(args.scorer_config),
                "--render-workers",
                str(args.reward_render_workers),
                "--render-timeout-seconds",
                str(args.reward_render_timeout_seconds),
                "--semantic-batch-size",
                str(args.reward_semantic_batch_size),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.stderr_handle,
            text=True,
            bufsize=1,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": str(args.physical_gpu)},
        )
        self.protocol = self._read(REWARD_READY_PREFIX)
        if not self.protocol.get("ready"):
            raise RuntimeError(f"reward worker failed startup: {self.protocol}")

    def _read(self, prefix: str) -> dict[str, Any]:
        assert self.process.stdout is not None
        while True:
            line = self.process.stdout.readline()
            if not line:
                raise RuntimeError(f"reward worker exited with {self.process.poll()}")
            if line.startswith(prefix):
                return json.loads(line[len(prefix) :])

    def score(self, request_id: str, caption: str, items: Sequence[dict[str, Any]]) -> dict[str, Any]:
        # Deterministic within-request de-duplication is a pure rendering/model
        # cache: duplicate particles remain separate probability particles and
        # receive cloned deterministic scores.  The cache never crosses a
        # pilot/fresh request boundary, so fresh sampling independence and
        # resume behavior are unchanged.
        ordered = list(items)
        keys = []
        representatives: dict[str, dict[str, Any]] = {}
        for item in ordered:
            svg_hash = sha256_file(Path(str(item["svg_path"])))
            key = sha256_json(
                {
                    "svg_sha256": svg_hash,
                    "caption": str(item.get("caption", caption)),
                }
            )
            keys.append(key)
            representatives.setdefault(key, item)

        worker_request_id = f"request-{self.worker_request_counter:08d}"
        self.worker_request_counter += 1
        with tempfile.TemporaryDirectory(
            prefix=f"{worker_request_id}-", dir=self.worker_input_root
        ) as staging_directory:
            staging_root = Path(staging_directory)
            worker_items = []
            for ordinal, item in enumerate(representatives.values()):
                staged_path = staging_root / f"candidate-{ordinal:04d}.svg"
                shutil.copyfile(Path(str(item["svg_path"])), staged_path)
                worker_items.append(
                    {
                        "candidate_index": int(item["candidate_index"]),
                        "output_id": f"candidate-{ordinal}",
                        "svg_path": str(staged_path),
                    }
                )
            request = {
                "op": "score",
                "request_id": worker_request_id,
                "caption": caption,
                "items": worker_items,
            }
            assert self.process.stdin is not None
            self.process.stdin.write(json.dumps(request, ensure_ascii=False) + "\n")
            self.process.stdin.flush()
            response = self._read(REWARD_RESPONSE_PREFIX)
        if response.get("request_id") != worker_request_id or response.get("error"):
            raise RuntimeError(f"reward worker request failed: {response}")
        row_by_key = {}
        representative_by_index = {
            int(item["candidate_index"]): key
            for key, item in representatives.items()
        }
        for row in response["items"]:
            key = representative_by_index[int(row["candidate_index"])]
            row_by_key[key] = row
        seen: set[str] = set()
        expanded = []
        for item, key in zip(ordered, keys):
            row = dict(row_by_key[key])
            row["candidate_index"] = int(item["candidate_index"])
            row["output_id"] = str(item["output_id"])
            row["within_request_cache_hit"] = key in seen
            row["cache_key_sha256"] = key
            expanded.append(row)
            seen.add(key)
        response["items"] = expanded
        response["items_requested"] = len(ordered)
        response["unique_render_scorer_items"] = len(representatives)
        response["within_request_cache_hits"] = len(ordered) - len(representatives)
        response["request_id"] = request_id
        return response

    def close(self) -> None:
        if self.process.poll() is None and self.process.stdin is not None:
            try:
                self.process.stdin.write(json.dumps({"op": "shutdown", "request_id": "shutdown"}) + "\n")
                self.process.stdin.flush()
                self.process.wait(timeout=30)
            except Exception:
                self.process.terminate()
        self.stderr_handle.close()
        try:
            self.worker_input_root.rmdir()
        except OSError:
            pass


def materialize_svg(
    adapter: Any,
    prompt_ids: Sequence[int],
    generated_tokens: Sequence[int],
    *,
    rendering_closure: bool,
    empty_prefix: bool = False,
) -> str:
    tokens = list(map(int, generated_tokens))
    if empty_prefix:
        tokens.extend([END_STYLE, END_SVG])
    elif rendering_closure and (not tokens or tokens[-1] != END_SVG):
        tokens.append(END_SVG)
    decoded = adapter.tokenizer.decode(
        [*map(int, prompt_ids), *tokens],
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )
    svg = adapter.from_prediction(decoded)
    if "</svg>" in svg:
        svg = svg.split("</svg>")[0] + "</svg>"
    return svg


def write_and_score_svgs(
    *,
    reward: RewardClient,
    request_id: str,
    caption: str,
    svgs: Sequence[tuple[int, str, Path]],
) -> dict[int, dict[str, Any]]:
    items = []
    for identity, svg, path in svgs:
        atomic_text(path, svg)
        items.append(
            {
                "candidate_index": int(identity),
                "output_id": f"candidate-{identity}",
                "svg_path": str(path),
            }
        )
    response = reward.score(request_id, caption, items)
    return {int(row["candidate_index"]): row for row in response["items"]}


def proposal_parameters(args: argparse.Namespace, support_round: int) -> dict[str, Any]:
    if args.candidate_proposal == "full_support_rejection" or support_round > 0:
        return {
            "route": "full_support_parser_render_rejection",
            "temperature": 1.0,
            "top_p": 1.0,
            "top_k": 0,
            "grammar_filter": False,
            "terminal_logit_bias": 0.0,
            "support_restricted": False,
            "rejection_conditioning": "parser-valid and renderable stopped block",
            "q_normalizer": "common P(valid|h) cancels exactly across current particles",
        }
    return {
        "route": "restricted_support_parser_render_rejection",
        "temperature": args.proposal_temperature,
        "top_p": args.proposal_top_p,
        "top_k": args.proposal_top_k,
        "grammar_filter": bool(args.grammar_filter),
        "terminal_logit_bias": float(args.candidate_terminal_logit_bias),
        "support_restricted": bool(
            args.grammar_filter
            or args.proposal_temperature != 1.0
            or args.proposal_top_p < 1.0
            or args.proposal_top_k > 0
        ),
        "rejection_conditioning": "parser-valid and renderable stopped block",
        "q_normalizer": "common P(valid|h) cancels exactly within this proposal round",
    }


def future_proposal_parameters(args: argparse.Namespace) -> dict[str, Any]:
    if args.future_proposal == "base_p":
        return {
            "route": "base_p_full_support",
            "temperature": 1.0,
            "top_p": 1.0,
            "top_k": 0,
            "grammar_filter": False,
            "support_restricted": False,
            "likelihood_correction": "p^(alpha-1) because q=p",
        }
    return {
        "route": "restricted_future_proposal",
        "temperature": args.future_proposal_temperature,
        "top_p": args.future_proposal_top_p,
        "top_k": args.future_proposal_top_k,
        "grammar_filter": bool(args.future_grammar_filter),
        "support_restricted": bool(
            args.future_grammar_filter
            or args.future_proposal_temperature != 1.0
            or args.future_proposal_top_p < 1.0
            or args.future_proposal_top_k > 0
        ),
        "likelihood_correction": "full raw p^alpha / processed q",
    }


def candidate_draw_attempts(
    args: argparse.Namespace, *, support_restricted: bool, needed: int
) -> int:
    """Keep the routine DFA round cheap but make rare full-support rescue robust."""
    if needed < 1:
        return 0
    multiplier = (
        int(args.candidate_attempt_multiplier)
        if support_restricted
        else int(args.full_support_attempt_multiplier)
    )
    return max(int(needed), int(needed) * multiplier)


def collect_candidates(
    *,
    args: argparse.Namespace,
    llm: LLM,
    adapter: Any,
    grammar_module: ModuleType,
    reward: RewardClient,
    ledger: IndependentSeedLedger,
    sample_id: str,
    caption: str,
    prompt_ids: Sequence[int],
    committed: Sequence[int],
    stroke_index: int,
    sample_root: Path,
    prefix_has_visible: bool,
) -> tuple[
    list[Candidate], list[dict[str, Any]], dict[str, Any], dict[str, int]
]:
    full_prefix = [*map(int, prompt_ids), *map(int, committed)]
    rejected_audits: list[dict[str, Any]] = []
    stats = {
        "generated_draws": 0,
        "generation_tokens": 0,
        "parser_invalid": 0,
        "materialize_failure": 0,
        "render_items": 0,
        "render_count": 0,
        "render_cache_hits": 0,
        "render_failure": 0,
        "surplus_valid": 0,
        "discarded_short_round": 0,
    }
    draw_cursor = 0
    for support_round in range(args.candidate_support_rounds + 1):
        proposal = proposal_parameters(args, support_round)
        attempt_count = candidate_draw_attempts(
            args,
            support_restricted=bool(proposal["support_restricted"]),
            needed=args.candidate_count,
        )
        events = []
        for local_draw in range(attempt_count):
            event = ledger.event(
                f"{sample_id}/stroke{stroke_index}/candidate/support{support_round}/draw{draw_cursor}",
                id=sample_id,
                stroke_index=stroke_index,
                particle_draw_index=draw_cursor,
                role="candidate",
                support_round=support_round,
                proposal=proposal,
            )
            event["engine_seed"] = engine_seed(event)
            events.append(event)
            draw_cursor += 1
        blocks = generate_blocks_batch(
            llm,
            [full_prefix] * attempt_count,
            events,
            temperature=float(proposal["temperature"]),
            top_p=float(proposal["top_p"]),
            top_k=int(proposal["top_k"]),
            grammar_filter=bool(proposal["grammar_filter"]),
            grammar_module=grammar_module,
            grammar_terminal_logit_bias=float(proposal["terminal_logit_bias"]),
            max_block_tokens=args.candidate_max_block_tokens,
            max_model_len=args.max_model_len,
        )
        stats["generated_draws"] += len(blocks)
        stats["generation_tokens"] += sum(
            len(block.token_ids) for block in blocks
        )
        valid_offsets = []
        validity_rows = []
        svg_rows: list[tuple[int, str, Path]] = []
        materialize_errors: dict[int, str] = {}
        for offset, block in enumerate(blocks):
            validity = validate_first_hit_block(
                block.token_ids, prefix_has_visible_block=prefix_has_visible
            )
            validity_rows.append(validity)
            if not validity.valid:
                stats["parser_invalid"] += 1
                continue
            try:
                svg = materialize_svg(
                    adapter,
                    prompt_ids,
                    [*committed, *block.token_ids],
                    rendering_closure=validity.kind != "terminal",
                )
                path = sample_root / "candidate_svgs" / (
                    f"stroke_{stroke_index:04d}_support_{support_round:02d}_draw_{offset:04d}.svg"
                )
                svg_rows.append((offset, svg, path))
                valid_offsets.append(offset)
            except Exception as exc:
                stats["materialize_failure"] += 1
                materialize_errors[offset] = repr(exc)
        score_rows = (
            write_and_score_svgs(
                reward=reward,
                request_id=f"{sample_id}-stroke-{stroke_index}-support-{support_round}",
                caption=caption,
                svgs=svg_rows,
            )
            if svg_rows
            else {}
        )
        for score_row in score_rows.values():
            stats["render_items"] += 1
            cache_hit = bool(score_row.get("within_request_cache_hit", False))
            stats["render_cache_hits" if cache_hit else "render_count"] += 1
            stats["render_failure"] += int(not score_row.get("render_ok"))
        svg_path_by_offset = {identity: path for identity, _svg, path in svg_rows}
        renderable_offsets = [
            offset
            for offset in valid_offsets
            if score_rows.get(offset, {}).get("render_ok")
        ]
        chosen_offsets = renderable_offsets[: args.candidate_count]
        for offset, (block, validity) in enumerate(zip(blocks, validity_rows)):
            if offset not in chosen_offsets:
                stats["surplus_valid"] += int(offset in renderable_offsets)
                rejected_audits.append(
                    {
                        "support_round": support_round,
                        "draw_offset": offset,
                        "event": block.event,
                        "proposal": proposal,
                        "token_count": len(block.token_ids),
                        "token_sha256": sha256_json(block.token_ids),
                        "proposal_logq": block.proposal_logq,
                        "validity": asdict(validity),
                        "materialize_error": materialize_errors.get(offset),
                        "render_error": score_rows.get(offset, {}).get("render_error"),
                        "reason": (
                            "surplus_valid_draw_not_particle"
                            if offset in renderable_offsets
                            else "invalid_or_unrenderable_draw"
                        ),
                    }
                )
        if len(chosen_offsets) < args.candidate_count:
            # Never mix particles sampled under different proposal supports:
            # discard this round and expand support exactly as Appendix H says.
            for offset in chosen_offsets:
                stats["discarded_short_round"] += 1
                block = blocks[offset]
                rejected_audits.append(
                    {
                        "support_round": support_round,
                        "draw_offset": offset,
                        "event": block.event,
                        "proposal": proposal,
                        "token_count": len(block.token_ids),
                        "token_sha256": sha256_json(block.token_ids),
                        "proposal_logq": block.proposal_logq,
                        "validity": asdict(validity_rows[offset]),
                        "reward_row": score_rows[offset],
                        "reason": "discarded_short_round_before_support_expansion",
                    }
                )
            continue
        selected_blocks = [blocks[offset] for offset in chosen_offsets]
        if proposal["support_restricted"]:
            raw_sums, _ = score_raw_base_logp(
                llm, [full_prefix] * len(selected_blocks), selected_blocks
            )
        else:
            raw_sums = [block.proposal_logq for block in selected_blocks]
        candidates = []
        for identity, (offset, block, raw_logp) in enumerate(
            zip(chosen_offsets, selected_blocks, raw_sums)
        ):
            candidates.append(
                Candidate(
                    identity=identity,
                    draw_index=int(block.event["particle_draw_index"]),
                    block=block,
                    validity=validity_rows[offset],
                    base_logp=float(raw_logp),
                    proposal_logq_without_rejection_normalizer=block.proposal_logq,
                    proposal=proposal,
                    svg_path=svg_path_by_offset[offset],
                    score_row=score_rows[offset],
                )
            )
        return candidates, rejected_audits, proposal, stats
    return (
        [],
        rejected_audits,
        proposal_parameters(args, args.candidate_support_rounds),
        stats,
    )


def run_future_rollouts(
    *,
    args: argparse.Namespace,
    llm: LLM,
    adapter: Any,
    grammar_module: ModuleType,
    reward: RewardClient,
    ledger: IndependentSeedLedger,
    sample_id: str,
    caption: str,
    prompt_ids: Sequence[int],
    committed: Sequence[int],
    stroke_index: int,
    candidates: Sequence[Candidate],
    rollout_counts: Sequence[int],
    phase: str,
    sample_root: Path,
) -> tuple[list[list[float]], list[list[float]], list[list[dict[str, Any]]], dict[str, int]]:
    if phase not in {"pilot", "fresh"}:
        raise ValueError("future phase must be pilot or fresh")
    if len(candidates) != len(rollout_counts) or any(int(value) < 1 for value in rollout_counts):
        raise ValueError("future rollout counts disagree")
    cells: list[list[dict[str, Any]]] = []
    for candidate, count in zip(candidates, rollout_counts):
        row = []
        for rollout_index in range(int(count)):
            row.append(
                {
                    "candidate_index": candidate.identity,
                    "rollout_index": rollout_index,
                    "prefix": [
                        *map(int, prompt_ids),
                        *map(int, committed),
                        *candidate.block.token_ids,
                    ],
                    "generated": [],
                    "base_logp": 0.0,
                    "proposal_logq": 0.0,
                    "terminal": candidate.validity.kind == "terminal",
                    "failure": None,
                    "segments": [],
                    "generation_tokens": 0,
                    "render_count": 0,
                    "render_cache_hit": False,
                    "endpoint_score": float(candidate.score_row["bounded_score"]),
                }
            )
        cells.append(row)

    stats = {
        "generation_tokens": 0,
        "render_count": 0,
        "render_cache_hits": 0,
        "failure_outcomes": 0,
        "future_strokes": 0,
        "true_eos_outcomes": 0,
        "truncated_not_eos_outcomes": 0,
    }
    future_proposal = future_proposal_parameters(args)
    horizon = future_horizon_spec(args)
    for row in cells:
        for cell in row:
            cell["max_future_strokes_before_safety_cap"] = max(
                0, int(args.max_strokes) - (int(stroke_index) + 1)
            )
    iteration_cap = (
        int(horizon["future_horizon_strokes"])
        if not horizon["future_rollout_to_eos"]
        else int(args.max_strokes)
    )
    for horizon_index in range(iteration_cap):
        active = [
            cell
            for row in cells
            for cell in row
            if not cell["terminal"] and cell["failure"] is None
        ]
        for cell in active:
            if (
                horizon["future_rollout_to_eos"]
                and horizon_index
                >= int(cell["max_future_strokes_before_safety_cap"])
            ):
                cell["failure"] = "truncated_not_eos:maximum_stroke_cap"
            elif len(cell["prefix"]) >= args.max_model_len:
                cell["failure"] = "truncated_not_eos:maximum_model_context"
        active = [cell for cell in active if cell["failure"] is None]
        if not active:
            break
        events = []
        for cell in active:
            event = ledger.event(
                f"{sample_id}/stroke{stroke_index}/candidate{cell['candidate_index']}/{phase}{cell['rollout_index']}/future{horizon_index}",
                id=sample_id,
                stroke_index=stroke_index,
                particle_identity=cell["candidate_index"],
                role=f"{phase}_future",
                rollout_index=cell["rollout_index"],
                horizon_index=horizon_index,
                proposal=future_proposal,
            )
            event["engine_seed"] = engine_seed(event)
            events.append(event)
        event_metadata = [
            {
                "sample_id": sample_id,
                "cell": cell,
                "horizon_index": horizon_index,
            }
            for cell in active
        ]

        def continuation_event(
            active_index: int, continuation_index: int
        ) -> dict[str, Any]:
            metadata = event_metadata[active_index]
            cell = metadata["cell"]
            event = ledger.event(
                f"{sample_id}/stroke{stroke_index}/candidate{cell['candidate_index']}/"
                f"{phase}{cell['rollout_index']}/future{horizon_index}/"
                f"continuation{continuation_index}",
                id=sample_id,
                stroke_index=stroke_index,
                particle_identity=cell["candidate_index"],
                role=f"{phase}_future_continuation",
                rollout_index=cell["rollout_index"],
                horizon_index=horizon_index,
                continuation_index=continuation_index,
                proposal=future_proposal,
            )
            event["engine_seed"] = engine_seed(event)
            return event

        generated_strokes = generate_future_strokes_batch(
            llm,
            [cell["prefix"] for cell in active],
            events,
            generate_batch=generate_blocks_batch,
            continuation_event=continuation_event,
            temperature=float(future_proposal["temperature"]),
            top_p=float(future_proposal["top_p"]),
            top_k=int(future_proposal["top_k"]),
            grammar_filter=bool(future_proposal["grammar_filter"]),
            grammar_module=grammar_module,
            dispatch_token_cap=args.future_max_block_tokens,
            max_model_len=args.max_model_len,
        )
        if future_proposal["support_restricted"]:
            raw_sums, _ = score_raw_base_logp(
                llm,
                [cell["prefix"] for cell in active],
                [result.block for result in generated_strokes],
            )
        else:
            raw_sums = [
                result.block.proposal_logq for result in generated_strokes
            ]
        for cell, generated_stroke, raw_logp in zip(
            active, generated_strokes, raw_sums
        ):
            block = generated_stroke.block
            validity = generated_stroke.validity
            cell["base_logp"] += float(raw_logp)
            cell["proposal_logq"] += block.proposal_logq
            cell["generation_tokens"] += len(block.token_ids)
            stats["generation_tokens"] += len(block.token_ids)
            segment = {
                "horizon_index": horizon_index,
                "event": block.event,
                "token_ids": block.token_ids,
                "token_sha256": sha256_json(block.token_ids),
                "token_count": len(block.token_ids),
                "base_logp": float(raw_logp),
                "proposal_logq": block.proposal_logq,
                "p_equals_q": not future_proposal["support_restricted"],
                "proposal": future_proposal,
                "validity": asdict(validity),
                "finish_reason": block.finish_reason,
                "stop_reason": block.stop_reason,
                "dispatch_chunks": [
                    {
                        "dispatch_index": dispatch_index,
                        "event": chunk.event,
                        "token_ids": chunk.token_ids,
                        "token_sha256": sha256_json(chunk.token_ids),
                        "token_count": len(chunk.token_ids),
                        "proposal_logq": chunk.proposal_logq,
                        "finish_reason": chunk.finish_reason,
                        "stop_reason": chunk.stop_reason,
                        "allowance": chunk.allowance,
                    }
                    for dispatch_index, chunk in enumerate(
                        generated_stroke.chunks
                    )
                ],
            }
            if not validity.valid:
                cell["incomplete_future_stroke"] = segment
                if generated_stroke.context_exhausted:
                    cell["failure"] = "truncated_not_eos:maximum_model_context"
                else:
                    cell["failure"] = f"parser_invalid:{validity.reason}"
                continue
            cell["segments"].append(segment)
            cell["generated"].extend(block.token_ids)
            cell["prefix"].extend(block.token_ids)
            cell["terminal"] = validity.kind == "terminal"

    if horizon["future_rollout_to_eos"]:
        for row in cells:
            for cell in row:
                if not cell["terminal"] and cell["failure"] is None:
                    cell["failure"] = "truncated_not_eos:maximum_stroke_cap"

    render_items: list[tuple[int, str, Path]] = []
    render_cells: dict[int, dict[str, Any]] = {}
    render_identity = 0
    for candidate, row in zip(candidates, cells):
        for cell in row:
            if cell["failure"] is not None or candidate.validity.kind == "terminal":
                continue
            try:
                svg = materialize_svg(
                    adapter,
                    prompt_ids,
                    [*committed, *candidate.block.token_ids, *cell["generated"]],
                    rendering_closure=not cell["terminal"],
                )
                path = sample_root / "future_svgs" / (
                    f"stroke_{stroke_index:04d}_{phase}_c{candidate.identity:02d}_"
                    f"r{cell['rollout_index']:03d}.svg"
                )
                render_items.append((render_identity, svg, path))
                render_cells[render_identity] = cell
                render_identity += 1
            except Exception as exc:
                cell["failure"] = f"materialize_failure:{exc!r}"
    if render_items:
        rows = write_and_score_svgs(
            reward=reward,
            request_id=f"{sample_id}-stroke-{stroke_index}-{phase}-future",
            caption=caption,
            svgs=render_items,
        )
        for identity, cell in render_cells.items():
            result = rows.get(identity)
            actual_render = int(
                result is None or not result.get("within_request_cache_hit", False)
            )
            cell["render_cache_hit"] = bool(
                result is not None
                and result.get("within_request_cache_hit", False)
            )
            cell["render_count"] += actual_render
            stats["render_count"] += actual_render
            stats["render_cache_hits"] += int(cell["render_cache_hit"])
            if result is None or not result.get("render_ok"):
                cell["failure"] = "render_failure:" + str(
                    None if result is None else result.get("render_error")
                )
            else:
                cell["endpoint_score"] = float(result["bounded_score"])
                cell["endpoint_reward_row"] = result

    contributions: list[list[float]] = []
    costs: list[list[float]] = []
    audits: list[list[dict[str, Any]]] = []
    for candidate, row in zip(candidates, cells):
        contribution_row = []
        cost_row = []
        audit_row = []
        current_score = float(candidate.score_row["bounded_score"])
        for cell in row:
            failed = cell["failure"] is not None
            if failed:
                stats["failure_outcomes"] += 1
            stats["future_strokes"] += len(cell["segments"])
            stats["true_eos_outcomes"] += int(bool(cell["terminal"]))
            stats["truncated_not_eos_outcomes"] += int(
                str(cell["failure"] or "").startswith("truncated_not_eos:")
            )
            log_value = future_log_contribution(
                base_logp=float(cell["base_logp"]),
                proposal_logq=float(cell["proposal_logq"]),
                alpha=args.alpha,
                beta=args.beta,
                score_current=current_score,
                score_endpoint=None if failed else float(cell["endpoint_score"]),
                failure_epsilon=args.failure_epsilon,
            )
            # Positive actual-operation cost proxy: one dispatch unit, actual
            # generated tokens normalized by the frozen block cap, and actual
            # render count.  Raw counts and phase wall times are also audited.
            cost = (
                1.0
                + float(cell["generation_tokens"])
                / float(args.future_max_block_tokens)
                + float(cell["render_count"])
            )
            contribution_row.append(log_value)
            cost_row.append(cost)
            audit_row.append(
                {
                    "candidate_index": candidate.identity,
                    "rollout_index": cell["rollout_index"],
                    "phase": phase,
                    "segments": cell["segments"],
                    "incomplete_future_stroke": cell.get(
                        "incomplete_future_stroke"
                    ),
                    "base_logp": cell["base_logp"],
                    "proposal_logq": cell["proposal_logq"],
                    "future_log_contribution": log_value,
                    "endpoint_score": None if failed else cell["endpoint_score"],
                    "failure": cell["failure"],
                    "failure_epsilon": args.failure_epsilon if failed else None,
                    "generation_tokens": cell["generation_tokens"],
                    "render_count": cell["render_count"],
                    "render_cache_hit": cell["render_cache_hit"],
                    "observed_cost": cost,
                    "terminal": cell["terminal"],
                    "true_eos": bool(cell["terminal"]),
                    "truncated_not_eos": str(cell["failure"] or "").startswith(
                        "truncated_not_eos:"
                    ),
                    "future_strokes_generated": len(cell["segments"]),
                    "horizon_variant": horizon["variant"],
                    "future_horizon_strokes": horizon["future_horizon_strokes"],
                    "future_rollout_to_eos": horizon["future_rollout_to_eos"],
                    "candidate_stroke_counts_toward_horizon": False,
                }
            )
        contributions.append(contribution_row)
        costs.append(cost_row)
        audits.append(audit_row)
    return contributions, costs, audits, stats


def initial_state(config_hash: str, prompt_ids: Sequence[int]) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "config_hash": config_hash,
        "prompt_ids_sha256": sha256_json(list(prompt_ids)),
        "committed_tokens": [],
        "stroke_index": 0,
        "visible_path_count": 0,
        "terminal": False,
        "current_score": None,
        "current_score_row": None,
        "updated_utc": utc_now(),
    }


def score_empty_prefix(
    *,
    adapter: Any,
    reward: RewardClient,
    prompt_ids: Sequence[int],
    caption: str,
    sample_id: str,
    sample_root: Path,
) -> dict[str, Any]:
    svg = materialize_svg(
        adapter, prompt_ids, [], rendering_closure=False, empty_prefix=True
    )
    rows = write_and_score_svgs(
        reward=reward,
        request_id=f"{sample_id}-empty-prefix",
        caption=caption,
        svgs=[(0, svg, sample_root / "prefix_renders" / "stroke_0000_empty.svg")],
    )
    row = rows[0]
    if not row.get("render_ok"):
        raise RuntimeError(f"empty prefix render failed: {row}")
    return row


def commit_cap_terminal(
    *,
    state: dict[str, Any],
    state_path: Path,
    steps_dir: Path,
    sample_id: str,
    reason: str,
    rejected: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    if int(state["visible_path_count"]) < 1:
        raise RuntimeError("cannot legally terminal-fallback before a visible block")
    stroke_index = int(state["stroke_index"])
    next_state = {
        **state,
        "committed_tokens": [*state["committed_tokens"], END_SVG],
        "stroke_index": stroke_index + 1,
        "terminal": True,
        "terminal_fallback_reason": reason,
        "updated_utc": utc_now(),
    }
    receipt = {
        "schema_version": 1,
        "id": sample_id,
        "stroke_index": stroke_index,
        "kind": "legal_terminal_cap_fallback",
        "reason": reason,
        "selected_action_tokens": [END_SVG],
        "candidate_count_valid": 0,
        "rejected_candidate_draws": list(rejected),
        "pilot_count_triggered": 0,
        "fresh_count_triggered": 0,
        "ratio_correction_triggered": 0,
        "state_after": next_state,
        "updated_utc": utc_now(),
    }
    atomic_json(steps_dir / f"stroke_{stroke_index:04d}.json", receipt)
    atomic_json(state_path, next_state)
    return next_state


def process_sample(
    row: dict[str, Any],
    *,
    args: argparse.Namespace,
    config: dict[str, Any],
    llm: LLM,
    adapter: Any,
    grammar_module: ModuleType,
    reward: RewardClient,
    ledger: IndependentSeedLedger,
) -> dict[str, Any]:
    sample_id = str(row["id"])
    caption = str(row["caption"])
    prompt_ids = adapter.prompt_ids(caption)
    sample_root = args.output_root / "samples" / sample_id
    steps_dir = sample_root / "steps"
    state_path = sample_root / "STATE.json"
    final_path = sample_root / "final.json"
    if final_path.exists():
        final = json.loads(final_path.read_text(encoding="utf-8"))
        if final.get("config_hash") != config["config_hash"]:
            raise RuntimeError("existing final belongs to another configuration")
        return final
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state.get("config_hash") != config["config_hash"]:
            raise RuntimeError("resume state configuration mismatch")
    else:
        state = initial_state(config["config_hash"], prompt_ids)
        empty = score_empty_prefix(
            adapter=adapter,
            reward=reward,
            prompt_ids=prompt_ids,
            caption=caption,
            sample_id=sample_id,
            sample_root=sample_root,
        )
        state["current_score"] = float(empty["bounded_score"])
        state["current_score_row"] = empty
        atomic_json(state_path, state)

    while not state["terminal"]:
        stroke_index = int(state["stroke_index"])
        if stroke_index >= args.max_strokes:
            state = commit_cap_terminal(
                state=state,
                state_path=state_path,
                steps_dir=steps_dir,
                sample_id=sample_id,
                reason="maximum_stroke_cap_reached",
                rejected=[],
            )
            continue
        committed = [int(value) for value in state["committed_tokens"]]
        if len(prompt_ids) + len(committed) >= args.max_model_len:
            state = commit_cap_terminal(
                state=state,
                state_path=state_path,
                steps_dir=steps_dir,
                sample_id=sample_id,
                reason="maximum_model_context_reached",
                rejected=[],
            )
            continue
        prefix_has_visible = int(state["visible_path_count"]) > 0
        step_started = time.perf_counter()
        candidates, rejected, proposal, candidate_stats = collect_candidates(
            args=args,
            llm=llm,
            adapter=adapter,
            grammar_module=grammar_module,
            reward=reward,
            ledger=ledger,
            sample_id=sample_id,
            caption=caption,
            prompt_ids=prompt_ids,
            committed=committed,
            stroke_index=stroke_index,
            sample_root=sample_root,
            prefix_has_visible=prefix_has_visible,
        )
        if not candidates:
            state = commit_cap_terminal(
                state=state,
                state_path=state_path,
                steps_dir=steps_dir,
                sample_id=sample_id,
                reason="no_L_valid_particles_after_support_expansion",
                rejected=rejected,
            )
            continue
        score_before = float(state["current_score"])
        current_log_factors = []
        for candidate in candidates:
            score_after = float(candidate.score_row["bounded_score"])
            if candidate.proposal["support_restricted"]:
                current_log_factors.append(
                    candidate.base_logp * args.alpha
                    - candidate.proposal_logq_without_rejection_normalizer
                    + args.beta * (score_after - score_before)
                )
            else:
                current_log_factors.append(
                    rejection_conditioned_current_log_factor(
                        base_logp=candidate.base_logp,
                        alpha=args.alpha,
                        beta=args.beta,
                        score_before=score_before,
                        score_after=score_after,
                    )
                )
        pilot_counts = [args.pilot_rollouts] * len(candidates)
        pilot_started = time.perf_counter()
        pilot_logs, pilot_costs, pilot_audits, pilot_stats = run_future_rollouts(
            args=args,
            llm=llm,
            adapter=adapter,
            grammar_module=grammar_module,
            reward=reward,
            ledger=ledger,
            sample_id=sample_id,
            caption=caption,
            prompt_ids=prompt_ids,
            committed=committed,
            stroke_index=stroke_index,
            candidates=candidates,
            rollout_counts=pilot_counts,
            phase="pilot",
            sample_root=sample_root,
        )
        pilot_seconds = time.perf_counter() - pilot_started
        allocation_tie_break_events = [
            ledger.event(
                f"{sample_id}/stroke{stroke_index}/candidate{particle_index}/allocation_tie_break",
                id=sample_id,
                stroke_index=stroke_index,
                particle_identity=particle_index,
                role="allocation_exact_tie_break",
            )
            for particle_index in range(len(candidates))
        ]
        allocation_permutation = sorted(
            range(len(candidates)),
            key=lambda particle_index: (
                float(allocation_tie_break_events[particle_index]["uniform_draw"]),
                particle_index,
            ),
        )
        allocation_tie_break_order = [0] * len(candidates)
        for rank, particle_index in enumerate(allocation_permutation):
            allocation_tie_break_order[particle_index] = rank
        allocation = allocate_fresh_rollouts(
            current_log_factors,
            pilot_logs,
            pilot_costs,
            budget=args.fresh_cost_budget,
            minimum_fresh=args.fresh_rollouts_min,
            maximum_fresh=args.fresh_rollouts_max,
            tie_break_order=allocation_tie_break_order,
        )
        # Allocation is now frozen.  No fresh outcome has been generated yet.
        fresh_started = time.perf_counter()
        fresh_logs, fresh_costs, fresh_audits, fresh_stats = run_future_rollouts(
            args=args,
            llm=llm,
            adapter=adapter,
            grammar_module=grammar_module,
            reward=reward,
            ledger=ledger,
            sample_id=sample_id,
            caption=caption,
            prompt_ids=prompt_ids,
            committed=committed,
            stroke_index=stroke_index,
            candidates=candidates,
            rollout_counts=allocation.fresh_counts,
            phase="fresh",
            sample_root=sample_root,
        )
        fresh_seconds = time.perf_counter() - fresh_started
        distribution = corrected_particle_distribution(
            current_log_factors, fresh_logs
        )
        commit_event = ledger.event(
            f"{sample_id}/stroke{stroke_index}/commit",
            id=sample_id,
            stroke_index=stroke_index,
            role="final_commit",
            proposal=proposal,
        )
        selected_index = categorical_draw(
            distribution.probabilities, float(commit_event["uniform_draw"])
        )
        selected = candidates[selected_index]
        next_committed = [*committed, *selected.block.token_ids]
        next_state = {
            **state,
            "committed_tokens": next_committed,
            "stroke_index": stroke_index + 1,
            "visible_path_count": int(state["visible_path_count"])
            + int(selected.validity.kind == "path"),
            "terminal": selected.validity.kind == "terminal",
            "current_score": float(selected.score_row["bounded_score"]),
            "current_score_row": selected.score_row,
            "updated_utc": utc_now(),
        }
        multiplicities = duplicate_multiplicity(
            [candidate.block.token_ids for candidate in candidates]
        )
        candidate_receipts = []
        for index, candidate in enumerate(candidates):
            candidate_receipts.append(
                {
                    "particle_identity": candidate.identity,
                    "draw_index": candidate.draw_index,
                    "event": candidate.block.event,
                    "proposal": candidate.proposal,
                    "token_ids": candidate.block.token_ids,
                    "token_sha256": sha256_json(candidate.block.token_ids),
                    "token_count": len(candidate.block.token_ids),
                    "validity": asdict(candidate.validity),
                    "duplicate_multiplicity": multiplicities[index],
                    "base_logp": candidate.base_logp,
                    "proposal_logq_without_common_rejection_normalizer": candidate.proposal_logq_without_rejection_normalizer,
                    "proposal_token_logprobs": candidate.block.proposal_logprobs,
                    "proposal_first_token_top_logprobs": candidate.block.proposal_first_token_top_logprobs,
                    "common_rejection_normalizer_cancelled": True,
                    "score_before": score_before,
                    "score_after": candidate.score_row["bounded_score"],
                    "log_incremental_potential": args.beta
                    * (float(candidate.score_row["bounded_score"]) - score_before),
                    "current_log_factor": current_log_factors[index],
                    "reward_row": candidate.score_row,
                    "partial_svg_path": str(candidate.svg_path),
                    "pilot_outcomes": pilot_audits[index],
                    "fresh_rollout_count_frozen_before_outcomes": allocation.fresh_counts[index],
                    "fresh_outcomes": fresh_audits[index],
                    "fresh_log_mean": distribution.log_future_means[index],
                    "uncorrected_probability": distribution.uncorrected_probabilities[index],
                    "signed_corrected_coordinate": distribution.signed_corrected_coordinates[index],
                    "observed_ratio_bias_term": distribution.observed_bias_terms[index],
                    "final_selection_probability": distribution.probabilities[index],
                }
            )
        receipt = {
            "schema_version": 1,
            "config_hash": config["config_hash"],
            "id": sample_id,
            "index": int(row["index"]),
            "stroke_index": stroke_index,
            "prefix_token_sha256": sha256_json(committed),
            "prefix_token_count": len(prompt_ids) + len(committed),
            "proposal": proposal,
            "candidate_count_requested": args.candidate_count,
            "candidate_count_valid": len(candidates),
            "duplicate_particles_preserved": True,
            "rejected_candidate_draws": rejected,
            "alpha": args.alpha,
            "beta": args.beta,
            "score_before": score_before,
            "pilot_rollouts_m0": args.pilot_rollouts,
            "pilot_count_triggered": sum(map(len, pilot_logs)),
            "pilot_outcomes_excluded_from_final_mean": True,
            "allocation_frozen_before_fresh": True,
            "allocation": asdict(allocation),
            "allocation_exact_tie_break_events": allocation_tie_break_events,
            "allocation_tie_break_rank_by_particle": allocation_tie_break_order,
            "fresh_rollout_counts": list(allocation.fresh_counts),
            "fresh_count_triggered": sum(map(len, fresh_logs)),
            "future_horizon": future_horizon_spec(args)[
                "future_horizon_strokes"
            ],
            "future_horizon_variant": future_horizon_spec(args)["variant"],
            "future_rollout_to_eos": future_horizon_spec(args)[
                "future_rollout_to_eos"
            ],
            "candidate_stroke_counts_toward_horizon": False,
            "future_proposal": future_proposal_parameters(args),
            "failure_epsilon": args.failure_epsilon,
            "distribution": asdict(distribution),
            "ratio_correction_triggered": 1,
            "commit_event": commit_event,
            "selected_particle_identity": selected_index,
            "selected_action_kind": selected.validity.kind,
            "selected_action_tokens": selected.block.token_ids,
            "selection_is_categorical_not_argmax": True,
            "candidates": candidate_receipts,
            "counts": {
                "candidate_generation_tokens": int(
                    candidate_stats["generation_tokens"]
                ),
                "selected_candidate_generation_tokens": sum(
                    len(candidate.block.token_ids) for candidate in candidates
                ),
                "candidate_generated_draws": int(
                    candidate_stats["generated_draws"]
                ),
                "pilot": pilot_stats,
                "fresh": fresh_stats,
                "candidate_render_count": int(
                    candidate_stats["render_count"]
                ),
                "candidate_render_cache_hits": int(
                    candidate_stats["render_cache_hits"]
                ),
                "candidate_phase": candidate_stats,
                "scorer_calls": int(candidate_stats["render_count"])
                + pilot_stats["render_count"]
                + fresh_stats["render_count"],
            },
            "wall_seconds": {
                "pilot": pilot_seconds,
                "fresh": fresh_seconds,
                "stroke_total": time.perf_counter() - step_started,
            },
            "uses_sample_reference": False,
            "uses_source_svg": False,
            "uses_complete_svg_candidate_pool": False,
            "uses_postprocessing": False,
            "state_after": next_state,
            "updated_utc": utc_now(),
        }
        atomic_json(steps_dir / f"stroke_{stroke_index:04d}.json", receipt)
        atomic_json(state_path, next_state)
        state = next_state

    committed = [int(value) for value in state["committed_tokens"]]
    svg = materialize_svg(
        adapter, prompt_ids, committed, rendering_closure=False
    )
    decoded = adapter.tokenizer.decode(
        [*prompt_ids, *committed],
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )
    atomic_text(sample_root / "final.svg", svg)
    atomic_text(sample_root / "final_raw.txt", decoded)
    final = {
        "schema_version": 1,
        "config_hash": config["config_hash"],
        "id": sample_id,
        "index": int(row["index"]),
        "caption": caption,
        "status": "ok",
        "generated_token_ids": committed,
        "generated_token_sha256": sha256_json(committed),
        "generated_token_count": len(committed),
        "stroke_count": int(state["stroke_index"]),
        "visible_path_count": int(state["visible_path_count"]),
        "terminal_is_END_SVG": bool(committed and committed[-1] == END_SVG),
        "terminal_fallback_reason": state.get("terminal_fallback_reason"),
        "svg_path": str((sample_root / "final.svg").resolve()),
        "raw_path": str((sample_root / "final_raw.txt").resolve()),
        "first_successful_h1_output": True,
        "uses_sample_reference": False,
        "uses_source_svg": False,
        "uses_complete_svg_candidate_pool": False,
        "uses_postprocessing": False,
        "physical_gpu": args.physical_gpu,
        "completed_utc": utc_now(),
    }
    atomic_json(final_path, final)
    return final


def verify_model_and_prompt(args: argparse.Namespace) -> dict[str, Any]:
    config_path = args.model / "config.json"
    model_config = {}
    if config_path.is_file():
        model_config = json.loads(config_path.read_text(encoding="utf-8"))
    observed = {}
    if args.model_freeze is not None:
        # A caller may provide an independently prepared local freeze file;
        # the public runner does not require or ship one.
        freeze = json.loads(args.model_freeze.read_text(encoding="utf-8"))
        for name, expected_hash in freeze.get("sha256", {}).items():
            path = args.model / name
            if not path.is_file():
                raise FileNotFoundError(path)
            actual = sha256_file(path)
            if actual != expected_hash:
                raise RuntimeError(f"checkpoint SHA256 mismatch: {name}")
            observed[name] = {"expected": expected_hash, "observed": actual}
    return {
        "model": args.model.name,
        "model_id": args.model.name,
        "upstream_serializer_configured": bool(
            args.upstream_code is not None or os.environ.get("VHECTOR_CODE")
        ),
        "architecture": {
            key: model_config.get(key)
            for key in (
                "architectures",
                "model_type",
                "hidden_size",
                "num_hidden_layers",
                "num_attention_heads",
                "vocab_size",
            )
            if key in model_config
        },
        "files": observed,
        "tasks_sha256": sha256_file(args.tasks),
    }


def gpu_receipt(physical_gpu: int) -> dict[str, Any]:
    if shutil.which("nvidia-smi") is None:
        return {
            "physical_gpu": physical_gpu,
            "name": None,
            "uuid": None,
            "memory_total_mib": None,
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        }
    output = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,name,uuid,memory.total",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    rows = [line.strip().split(", ") for line in output.splitlines() if line.strip()]
    match = [row for row in rows if int(row[0]) == physical_gpu]
    if len(match) != 1:
        raise RuntimeError("physical GPU not found")
    row = match[0]
    return {
        "physical_gpu": physical_gpu,
        "name": row[1],
        "uuid": row[2],
        "memory_total_mib": int(row[3]),
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }


def build_config(args: argparse.Namespace, model_audit: dict[str, Any]) -> dict[str, Any]:
    """Build a portable H1 configuration."""
    scorer = json.loads(args.scorer_config.read_text(encoding="utf-8"))
    candidate_route = proposal_parameters(args, 0)
    future_route = future_proposal_parameters(args)
    horizon = future_horizon_spec(args)
    files = {
        "runner": sha256_file(Path(__file__)),
        "core": sha256_file(Path(__file__).with_name("core.py")),
        "adapter": sha256_file(args.adapter),
        "grammar": sha256_file(args.grammar_module),
        "reward_worker": sha256_file(args.reward_worker),
        "scorer": sha256_file(args.scorer_config),
        "tasks": sha256_file(args.tasks),
    }
    if args.model_freeze is not None:
        files["model_freeze"] = sha256_file(args.model_freeze)
    frozen = {
        "schema_version": 1,
        "algorithm": "CANVAS strict online parser-first-hit stroke-wise AAA (H1)",
        "target": "p_theta(Y|q)^alpha * exp(beta*s(R(Y),q))",
        "target_support": "parser- and renderer-valid stopped blocks",
        "restricted_support_disclosed": bool(
            candidate_route["support_restricted"] or future_route["support_restricted"]
        ),
        "candidate_count_L": args.candidate_count,
        "candidate_attempt_multiplier": args.candidate_attempt_multiplier,
        "full_support_attempt_multiplier": args.full_support_attempt_multiplier,
        "candidate_support_rounds": args.candidate_support_rounds,
        "pilot_rollouts_m0": args.pilot_rollouts,
        "fresh_cost_budget": args.fresh_cost_budget,
        "fresh_rollouts_min": args.fresh_rollouts_min,
        "fresh_rollouts_max": args.fresh_rollouts_max,
        "future_horizon_variant": "H1",
        "future_horizon_H_strokes": 1,
        "future_rollout_to_eos": False,
        "candidate_stroke_counts_toward_horizon": False,
        "future_suffix_commit_policy": "discard suffix; commit current candidate stroke only",
        "alpha": args.alpha,
        "beta": args.beta,
        "failure_epsilon": args.failure_epsilon,
        "candidate_proposal": args.candidate_proposal,
        "proposal_temperature": args.proposal_temperature,
        "proposal_top_p": args.proposal_top_p,
        "proposal_top_k": args.proposal_top_k,
        "grammar_filter": args.grammar_filter,
        "candidate_terminal_logit_bias": args.candidate_terminal_logit_bias,
        "proposal_logprobs_returned": 5,
        "single_token_terminal_enabled": True,
        "candidate_proposal_parameters": candidate_route,
        "future_proposal": future_route,
        "max_block_tokens": args.max_block_tokens,
        "candidate_max_block_tokens": args.candidate_max_block_tokens,
        "future_max_block_tokens": args.future_max_block_tokens,
        "future_boundary_completion_policy": "continue from the exact sampled prefix until a parser boundary or context limit",
        "max_model_len": args.max_model_len,
        "max_strokes": args.max_strokes,
        "reward_range": [0.0, 1.0],
        "incremental_potential": "beta*(s(current)-s(previous)); telescoping",
        "allocation": "pilot influence/cost allocation with integer and box constraints",
        "pilot_fresh_independent": True,
        "pilot_enters_final_mean": False,
        "ratio_bias": "leading observed ratio-bias correction",
        "fallback_order": [
            "expand candidate support on shortfall",
            "uncorrected distribution if correction is invalid",
            "uniform valid particles if total weight is invalid",
            "legal END_SVG only at a cap or after no valid candidates",
        ],
        "selection": "categorical random commit, never argmax",
        "rng": "independent event seeds plus a recorded categorical draw",
        "uses_sample_reference": False,
        "uses_source_svg": False,
        "uses_complete_svg_candidate_pool": False,
        "uses_postprocessing": False,
        "scorer_id": scorer.get("scorer_id", "user_supplied_reward"),
        "scorer_normalization": scorer.get("normalization_policy", "user-defined [0,1] score"),
        "model_audit": model_audit,
        "files": files,
    }
    frozen["algorithm_config_hash"] = sha256_json(algorithm_config_identity(frozen))
    return {**frozen, "config_hash": sha256_json(frozen)}


def main() -> None:
    args = parse_args()
    if AutoTokenizer is None or LLM is None or SamplingParams is None:
        raise ImportError(
            "The H1 runner requires the optional 'inference' dependencies; "
            "install transformers and vllm first."
        )
    horizon = normalize_future_horizon_args(args)
    args.full_support_attempt_multiplier = (
        args.full_support_attempt_multiplier or args.candidate_attempt_multiplier
    )
    args.candidate_max_block_tokens = (
        args.candidate_max_block_tokens or args.max_block_tokens
    )
    args.future_max_block_tokens = (
        args.future_max_block_tokens or args.max_block_tokens
    )
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        raise ValueError("shard-index must be in [0, num-shards)")
    if args.upstream_code is not None and not args.upstream_code.is_dir():
        raise FileNotFoundError(
            f"upstream-code directory does not exist: {args.upstream_code}"
        )
    if not (
        args.candidate_count in {2, 4, 8}
        and args.candidate_attempt_multiplier >= 1
        and args.full_support_attempt_multiplier >= 1
        and args.candidate_support_rounds >= 1
        and args.pilot_rollouts >= 2
        and 1 <= args.fresh_rollouts_min <= args.fresh_rollouts_max
        and args.fresh_cost_budget > 0.0
        and horizon["future_horizon_strokes"] == 1
        and args.alpha >= 1.0
        and args.beta >= 0.0
        and 0.0 < args.failure_epsilon < 1.0
        and args.proposal_temperature > 0.0
        and 0.0 < args.proposal_top_p <= 1.0
        and args.proposal_top_k >= 0
        and 0.0 <= args.candidate_terminal_logit_bias <= 20.0
        and (
            args.candidate_terminal_logit_bias == 0.0 or args.grammar_filter
        )
        and args.future_proposal_temperature > 0.0
        and 0.0 < args.future_proposal_top_p <= 1.0
        and args.future_proposal_top_k >= 0
        and args.candidate_max_block_tokens >= 512
        and args.future_max_block_tokens >= 512
        and args.max_model_len
        > max(args.candidate_max_block_tokens, args.future_max_block_tokens)
        and args.max_strokes >= 1
        and args.reward_render_workers >= 1
        and args.reward_render_timeout_seconds > 0.0
        and args.reward_semantic_batch_size >= 1
    ):
        raise ValueError("invalid strict AAA configuration")
    required = [
        args.tasks,
        args.model / "config.json",
        args.adapter,
        args.grammar_module,
        args.reward_worker,
        args.scorer_config,
        args.metric_python,
        Path(__file__).with_name("core.py"),
    ]
    if args.model_freeze is not None:
        required.append(args.model_freeze)
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(missing)
    if args.output_root.exists() and not args.resume:
        raise FileExistsError(args.output_root)
    args.output_root.mkdir(parents=True, exist_ok=True)

    model_audit = verify_model_and_prompt(args)
    config = build_config(args, model_audit)
    config_path = args.output_root / "configuration.json"
    if config_path.exists():
        prior = json.loads(config_path.read_text(encoding="utf-8"))
        if prior.get("config_hash") != config["config_hash"]:
            raise RuntimeError("output root configuration mismatch")
    else:
        atomic_json(config_path, config)
    archive_runtime_snapshot(args, config, entrypoint=Path(__file__))
    atomic_json(args.output_root / "gpu_receipt.json", gpu_receipt(args.physical_gpu))

    adapter_module = load_module("canvas_runtime_adapter", args.adapter)
    grammar_module = load_module("canvas_runtime_grammar", args.grammar_module)
    adapter_kwargs = {}
    if args.upstream_code is not None:
        adapter_kwargs["upstream_path"] = str(args.upstream_code)
    adapter = adapter_module.FrozenVhectorAdapter(
        str(args.model), **adapter_kwargs
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    expected_tokens = {
        "<|begin_of_path|><|M|>": 128259,
        "<|M|>": 128260,
        "<|end_of_path|>": END_PATH,
        "<|end_of_svg|>": END_SVG,
    }
    for token, expected in expected_tokens.items():
        observed = int(tokenizer.convert_tokens_to_ids(token))
        if observed != expected:
            raise RuntimeError(f"tokenizer boundary mismatch for {token}: {observed}")

    load_started = time.perf_counter()
    llm = LLM(
        model=str(args.model),
        tokenizer=str(args.model),
        dtype="bfloat16",
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_num_seqs=args.max_num_seqs,
        max_num_batched_tokens=args.max_num_batched_tokens,
        enable_prefix_caching=True,
        generation_config="vllm",
        seed=0,
        logprobs_mode="processed_logprobs",
        **grammar_engine_kwargs(grammar_module),
    )
    load_seconds = time.perf_counter() - load_started
    reward = RewardClient(args)
    atomic_json(args.output_root / "reward_protocol.json", reward.protocol)
    ledger = IndependentSeedLedger(args.output_root / "randomization_manifest.jsonl")
    tasks = [
        row
        for row in iter_jsonl(args.tasks)
        if int(row["index"]) % args.num_shards == args.shard_index
    ]
    tasks.sort(key=lambda row: int(row["index"]))
    if args.limit_samples > 0:
        tasks = tasks[: args.limit_samples]

    started = time.perf_counter()
    results = []
    failures = []
    try:
        for task_number, row in enumerate(tasks, 1):
            try:
                result = process_sample(
                    row,
                    args=args,
                    config=config,
                    llm=llm,
                    adapter=adapter,
                    grammar_module=grammar_module,
                    reward=reward,
                    ledger=ledger,
                )
                results.append(result)
            except Exception as exc:
                failure = {
                    "id": str(row["id"]),
                    "index": int(row["index"]),
                    "error": repr(exc),
                    "physical_gpu": args.physical_gpu,
                    "utc": utc_now(),
                }
                failures.append(failure)
                atomic_json(args.output_root / "failures" / f"{row['id']}.json", failure)
                if not args.continue_on_error:
                    raise
            elapsed = time.perf_counter() - started
            status = {
                "schema_version": 1,
                "phase": "strict_online_stroke_aaa",
                "updated_utc": utc_now(),
                "shard_index": args.shard_index,
                "physical_gpu": args.physical_gpu,
                "completed": task_number,
                "total": len(tasks),
                "successful": len(results),
                "failed": len(failures),
                "samples_per_second": task_number / max(elapsed, 1e-9),
                "randomization": ledger.audit(),
            }
            atomic_json(args.output_root / "status.json", status)
            print(json.dumps(status, sort_keys=True), flush=True)
    finally:
        reward.close()

    manifest_path = args.output_root / "final_manifest.jsonl"
    atomic_text(
        manifest_path,
        "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
            for row in sorted(results, key=lambda value: int(value["index"]))
        ),
    )
    summary = {
        "schema_version": 1,
        "config_hash": config["config_hash"],
        "shard_index": args.shard_index,
        "physical_gpu": args.physical_gpu,
        "samples": len(tasks),
        "successful": len(results),
        "failed": len(failures),
        "failures": failures,
        "model_load_seconds": load_seconds,
        "inference_seconds": time.perf_counter() - started,
        "randomization": ledger.audit(),
        "manifest": str(manifest_path.resolve()),
        "manifest_sha256": sha256_file(manifest_path),
        "completed_utc": utc_now(),
    }
    atomic_json(args.output_root / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True), flush=True)
    if failures:
        raise RuntimeError(f"strict AAA shard has {len(failures)} failures")


if __name__ == "__main__":
    main()
