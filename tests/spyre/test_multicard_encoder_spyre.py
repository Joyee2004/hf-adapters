# Copyright 2025 The Torch-Spyre Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Multicard smoke test for encoder (embedding) models on Spyre AIU cards.

The encoder counterpart of ``test_multicard_spyre.py``.  Instead of
``generate()`` it runs the backbone forward that ``backend="spyre"`` in
sentence-transformers uses (``prefill_encoder`` for encoder-only adapters such
as BERT / XLM-R / ModernBERT, ``prefill_embed`` for decoder-based embedders
such as Qwen3-Embedding) and verifies that every rank:

  - Loads the model (tensor-parallel with ``tp_plan="auto"``, or a full
    replica per card with ``tp_plan=None``)
  - Produces a finite, non-zero ``last_hidden_state`` of the expected shape
  - Produces the same hidden state on every timed run as on the warmup run
    (cosine >= ``_CONSISTENCY_COSINE``)
  - Reports per-forward latency (there is no TTFT / ITL for an encoder)

Each timed run does ``forwards_per_run`` forward passes of the same batch,
so one run is long enough for a profiler to see steady state, like one
``generate()`` of many tokens is for a decoder.

Launch multi-card runs with torchrun (one process per card) through
``scripts/run_multicard_encoder_smoke.py``::

    export SPYRE_DEVICES=0,1
    export PYTHONPATH=/path/to/hf-adapters
    torchrun --nproc-per-node=2 --master-port=29500 \\
        scripts/run_multicard_encoder_smoke.py --dtype float16

pytest (single-card only)::

    pytest -s -vvv tests/spyre/test_multicard_encoder_spyre.py
"""

import contextlib
import os
import statistics
import time
import traceback
from typing import Any, Callable

import pytest
import torch

pytestmark = pytest.mark.model_harness("embedding")

_DEFAULT_MODEL = "ibm-granite/granite-embedding-278m-multilingual"
_DEFAULT_PROMPT = "The capital of France is Paris."
_DEFAULT_BATCH_SIZE = 1
_DEFAULT_FORWARDS_PER_RUN = 16
# Timed runs must reproduce the warmup run's hidden state this closely.
_CONSISTENCY_COSINE = 0.999


def _check_hidden(
    h: torch.Tensor,
    reference: torch.Tensor | None,
    expected_shape: tuple[int, ...],
    attention_mask: torch.Tensor,
) -> dict[str, bool]:
    """Sanity checks on one [B, L, H] CPU hidden state (real tokens only)."""
    mask = attention_mask.bool()
    real = h.float()[mask]  # [n_real, H]
    checks = {
        "shape": tuple(h.shape) == expected_shape,
        "finite": bool(torch.isfinite(real).all().item()),
        "not_all_zero": bool(real.abs().sum().item() > 0),
    }
    if reference is not None:
        ref = reference.float()[mask]
        cos = torch.nn.functional.cosine_similarity(real, ref, dim=-1)
        checks["consistent"] = bool(cos.min().item() >= _CONSISTENCY_COSINE)
    return checks


def run_multicard_encoder_smoke_test(
    model_path: str,
    dtype: "torch.dtype | None" = None,
    batch_size: int = _DEFAULT_BATCH_SIZE,
    prompts: list[str] | None = None,
    max_length: int | None = None,
    tp_plan: str | None = "default",
    trust_remote_code: bool | None = None,
    num_iterations: int = 1,
    forwards_per_run: int = _DEFAULT_FORWARDS_PER_RUN,
    run_ctx: "Callable[[], contextlib.AbstractContextManager] | None" = None,
    on_warmup_start: "Callable[[], None] | None" = None,
) -> dict[str, Any]:
    """Load an encoder and run timed forwards; return a diagnostics dict.

    Args:
        model_path:       HuggingFace repo ID or local directory.
        dtype:            Torch dtype passed to from_pretrained (None = model default).
        batch_size:       Rows per forward.  Row i is ``prompts[i % len(prompts)]``.
        prompts:          Input texts (default: one fixed sentence).
        max_length:       Truncate (not pad) inputs to this many tokens.
        tp_plan:          ``"auto"`` shards across ranks; ``None`` loads a full
                          replica per card.  ``"default"`` = ``"auto"`` when
                          WORLD_SIZE > 1, else ``None``.
        num_iterations:   Timed runs after the untimed warmup run.
        forwards_per_run: Forward passes per run (warmup included).
        run_ctx:          Optional factory for a context manager wrapped around
                          each timed run only (e.g. profiler stepping).
        on_warmup_start:  Optional callback right before the warmup run.

    Returns a dict with keys:
        model, spyre_devices_env, local_rank, world_size, batch_size, tp_plan,
        seq_len (padded batch length), hidden_size,
        status             - "PASS" | "FAIL" | "ERROR"
        load_s             - seconds in from_pretrained
        gen_s              - seconds for all forwards of the last timed run
        fwd_ms             - mean per-forward latency of the last timed run
        fwd_first_ms       - first forward of the last timed run
        iterations         - one dict per timed run that started: status,
                             gen_s, fwd_ms, fwd_first_ms, fwd_steady_ms
        checks             - the last run's output checks
        error              - "PHASE FAILED\\n<traceback>" or None
    """
    import torch  # noqa: F401  — must precede any torch_spyre import
    import torch.distributed as dist
    from transformers import AutoTokenizer

    from hf_adapters import AutoSpyreModel
    from hf_adapters.auto_spyre_model import resolve_adapter_module
    from hf_adapters.hf_common import prefill_embed, prefill_encoder
    from tests.spyre.test_multicard_spyre import _steady_state_itl

    spyre_devices_env = os.environ.get("SPYRE_DEVICES")
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if tp_plan == "default":
        tp_plan = "auto" if world_size > 1 else None
    prompts = prompts or [_DEFAULT_PROMPT]
    batch_prompts = [prompts[i % len(prompts)] for i in range(batch_size)]

    print(f"\n{'=' * 70}")
    print(f"  Multicard encoder smoke test  [rank {local_rank}/{world_size}]")
    print(f"  Model           : {model_path}")
    print(f"  SPYRE_DEVICES   : {spyre_devices_env!r}")
    print(f"  WORLD_SIZE      : {world_size}")
    print(f"  tp_plan         : {tp_plan!r}")
    print(f"  batch_size      : {batch_size}")
    print(f"  forwards_per_run: {forwards_per_run}")
    print(f"  Datatype        : {dtype}")
    print(f"{'=' * 70}")

    result: dict[str, Any] = {
        "model": model_path,
        "spyre_devices_env": spyre_devices_env,
        "local_rank": local_rank,
        "world_size": world_size,
        "batch_size": batch_size,
        "tp_plan": tp_plan,
        "seq_len": None,
        "hidden_size": None,
        "status": "ERROR",
        "load_s": None,
        "gen_s": None,
        "fwd_ms": None,
        "fwd_first_ms": None,
        "iterations": [],
        "checks": {},
        "error": None,
    }

    # ── Phase 1: model load ────────────────────────────────────────────────
    print(f"\n{'=' * 20} Loading Model...")
    if trust_remote_code is None:
        from tests.model_registry import REMOTE_CODE_PATHS

        trust_remote_code = model_path in REMOTE_CODE_PATHS

    # TP loading creates the process group itself; a replica per card does
    # not, so create one here for the per-run barriers.
    if (
        tp_plan is None
        and world_size > 1
        and dist.is_available()
        and not dist.is_initialized()
    ):
        import torch_spyre  # noqa: F401

        dist.init_process_group(backend="cpu:gloo,spyre:spyreccl")

    load_t0 = time.perf_counter()
    try:
        kwargs: dict[str, Any] = {
            "tp_plan": tp_plan,
            "trust_remote_code": trust_remote_code,
        }
        if dtype is not None:
            kwargs["dtype"] = dtype
        model = AutoSpyreModel.from_pretrained(model_path, **kwargs)
        result["load_s"] = time.perf_counter() - load_t0
        tokenizer = AutoTokenizer.from_pretrained(
            model_path, trust_remote_code=trust_remote_code
        )
        adapter = resolve_adapter_module(
            model_path, trust_remote_code=trust_remote_code
        )
        print(f"  Load time  : {result['load_s']:.1f}s  [OK]")
    except Exception:
        result["load_s"] = time.perf_counter() - load_t0
        result["error"] = "LOAD FAILED\n" + traceback.format_exc()
        print(f"  [rank {local_rank}] Load FAILED:\n{result['error']}")
        return result

    # Same routing as hf_adapters.st_backend's backend="spyre" forward.
    backbone = adapter._run_backbone_forward
    is_encoder_only = getattr(adapter, "_is_encoder_only", False)

    tok_kwargs: dict[str, Any] = {"padding": True, "return_tensors": "pt"}
    if max_length is not None:
        tok_kwargs.update(truncation=True, max_length=max_length)
    tokenizer.padding_side = "right"
    encoded = tokenizer(batch_prompts, **tok_kwargs)
    input_ids = encoded["input_ids"]
    attention_mask = encoded["attention_mask"]
    token_type_ids = encoded.get("token_type_ids")
    result["seq_len"] = int(input_ids.shape[1])
    print(
        f"  Input shape   : {list(input_ids.shape)}  "
        f"(batch={batch_size}, tokens={input_ids.shape[1]}, "
        f"{'encoder-only' if is_encoder_only else 'decoder embedder'})"
    )

    def _forward() -> torch.Tensor:
        """One backbone forward; the .to('cpu') waits for the device."""
        if is_encoder_only:
            h = prefill_encoder(
                backbone,
                model,
                input_ids,
                attention_mask,
                token_type_ids=token_type_ids,
            )
        else:
            h = prefill_embed(backbone, model, input_ids, attention_mask)
        return h.to("cpu")

    def _run() -> tuple[torch.Tensor, list[float]]:
        """``forwards_per_run`` forwards; return (last output, per-forward ms)."""
        times: list[float] = []
        h = None
        for _ in range(forwards_per_run):
            t0 = time.perf_counter()
            h = _forward()
            times.append((time.perf_counter() - t0) * 1000.0)
        assert h is not None
        return h, times

    # ── Phase 2: warmup (compiles every graph) ─────────────────────────────
    print(f"\n{'=' * 20} Warmup Model...")
    if on_warmup_start is not None:
        on_warmup_start()
    try:
        reference, warm_times = _run()
        result["hidden_size"] = int(reference.shape[-1])
        print(
            f"  Warmup forwards: first {warm_times[0]:.1f} ms, "
            f"last {warm_times[-1]:.1f} ms"
        )
    except Exception:
        result["error"] = "FORWARD FAILED\n" + traceback.format_exc()
        print(f"  [rank {local_rank}] Warmup FAILED:\n{result['error']}")
        return result
    expected_shape = (batch_size, result["seq_len"], result["hidden_size"])
    warm_checks = _check_hidden(reference, None, expected_shape, attention_mask)
    if not all(warm_checks.values()):
        result["checks"] = warm_checks
        result["status"] = "FAIL"
        result["error"] = f"WARMUP OUTPUT FAILED checks: {warm_checks}"
        print(f"  [rank {local_rank}] {result['error']}")
        return result

    # ── Phase 3: timed runs ────────────────────────────────────────────────
    for run_idx in range(num_iterations):
        print(f"\n{'=' * 20} Run Model... (run {run_idx + 1}/{num_iterations})")
        gen_t0 = time.perf_counter()  # replaced below once run_ctx is entered
        try:
            with run_ctx() if run_ctx is not None else contextlib.nullcontext():
                # Start after run_ctx's gc.collect() and barrier, so gen_s is
                # the forwards only (like wall_s, which starts there too).
                gen_t0 = time.perf_counter()
                h, times = _run()
                # Inside the ctx so gen_s excludes e.g. the profiler step.
                result["gen_s"] = time.perf_counter() - gen_t0

            result["fwd_ms"] = statistics.fmean(times)
            result["fwd_first_ms"] = times[0]
            # Same outlier filter as the decoder's steady ITL; its first
            # element is dropped, so prepend the first forward twice.
            steady = _steady_state_itl([times[0], *times])
            checks = _check_hidden(h, reference, expected_shape, attention_mask)
            result["checks"] = checks
            ok = all(checks.values())
            result["status"] = "PASS" if ok else "FAIL"
            result["iterations"].append(
                {
                    "status": result["status"],
                    "gen_s": result["gen_s"],
                    "fwd_ms": result["fwd_ms"],
                    "fwd_first_ms": result["fwd_first_ms"],
                    "fwd_steady_ms": steady,
                }
            )
            print(
                f"  Gen time   : {result['gen_s']:.3f}s  "
                f"fwd mean {result['fwd_ms']:.2f} ms  "
                f"first {times[0]:.2f} ms  [{result['status']}]"
            )
            if not ok:
                print(f"  FAIL checks: {[k for k, v in checks.items() if not v]}")
                break
        except Exception:
            result["gen_s"] = time.perf_counter() - gen_t0
            result["error"] = "FORWARD FAILED\n" + traceback.format_exc()
            result["status"] = "ERROR"
            result["iterations"].append(
                {
                    "status": "ERROR",
                    "gen_s": result["gen_s"],
                    "fwd_ms": None,
                    "fwd_first_ms": None,
                    "fwd_steady_ms": None,
                }
            )
            print(f"  [rank {local_rank}] Forward FAILED:\n{result['error']}")
            break

    return result


# ---------------------------------------------------------------------------
# pytest entry point (single process; multi-card needs torchrun, see above)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("model_path", [_DEFAULT_MODEL])
def test_multicard_encoder_smoke_single_card(
    model_path: str, trust_remote_code: bool | None
) -> None:
    """Single-card encoder smoke test: load, forward, verify output checks."""
    result = run_multicard_encoder_smoke_test(
        model_path,
        trust_remote_code=trust_remote_code,
        num_iterations=2,
        forwards_per_run=4,
    )
    assert result["status"] == "PASS", (
        f"Encoder smoke test failed with status {result['status']}.\n"
        f"Checks: {result['checks']}\n"
        f"Error: {result['error']}"
    )
