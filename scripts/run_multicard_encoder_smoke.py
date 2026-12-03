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

"""Run the multicard encoder smoke test and print a human-readable summary.

The encoder (embedding model) counterpart of ``run_multicard_smoke.py``: same
launch, profiling and ``--results-json`` format, but each timed run is
``--forwards-per-run`` backbone forwards of one batch instead of a
``generate()``.  Encoders have no TTFT / ITL; each run records its mean
per-forward latency (``fwd_ms``), its first forward (``fwd_first_ms``) and
the mean with compile-spike outliers excluded (``fwd_steady_ms``).

1-card / 2-card examples (valid indices are node-specific)::

    export SPYRE_DEVICES=0
    torchrun --nproc-per-node=1 --master-port=29500 \\
        scripts/run_multicard_encoder_smoke.py --dtype float16

    export SPYRE_DEVICES=0,1
    torchrun --nproc-per-node=2 --master-port=29500 \\
        scripts/run_multicard_encoder_smoke.py --dtype float16

With several ranks the model is sharded with ``tp_plan="auto"``; pass
``--tp-plan none`` to load a full replica on every card instead (each rank
then runs the whole batch on its own card).

For the profiling-overhead analysis run it through the runner, exactly like
the decoder smoke test, and compare the same way::

    SPYRE_DEVICES=0,1 python3 scripts/run_profiling_modes.py --encoder \\
        --out enc_tp2.jsonl --rounds 2
    python3 scripts/compare_multicard_runs.py enc_tp2.jsonl

``--with-profiling`` profiles the timed runs on a ``torch.profiler.schedule``
(``--profile-warmup`` discarded, then ``--profile-active`` recorded into one
trace per rank); load, compile and the untimed warmup run are excluded.
The ``prof.step()`` that closes the window (profiler stop, event parsing and
trace write) is timed as the run's ``export_s``.  Each timed run starts with
``gc.collect()`` + ``gc.disable()`` and, on multi-card runs, a
``dist.barrier()``, all outside every measured time.

Exits 0 on PASS, 1 on FAIL or ERROR.
"""

import argparse
import contextlib
import gc
import json
import os
import sys
import time

import torch
import torch.distributed as dist

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from tests.spyre.test_multicard_encoder_spyre import (  # noqa: E402
    run_multicard_encoder_smoke_test,
)

DEFAULT_MODEL = "ibm-granite/granite-embedding-278m-multilingual"
DEFAULT_PROMPT = "The capital of France is Paris."
DEFAULT_FORWARDS_PER_RUN = 16
DEFAULT_TRACE_DIR = "./spyre_traces"
DEFAULT_PROFILE_ROWS = 30
DEFAULT_PROFILE_WARMUP = 1
DEFAULT_PROFILE_ACTIVE = 5

_DTYPE_MAP: dict[str, torch.dtype] = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"HF model path or local dir (default: {DEFAULT_MODEL}).",
    )
    p.add_argument("--dtype", default=None, choices=list(_DTYPE_MAP))
    p.add_argument(
        "--batch", type=int, default=1, metavar="N", help="Rows per forward."
    )
    p.add_argument(
        "--forwards-per-run",
        type=int,
        default=DEFAULT_FORWARDS_PER_RUN,
        metavar="N",
        help=f"Forward passes per timed run (default: {DEFAULT_FORWARDS_PER_RUN}).",
    )
    p.add_argument(
        "--max-length",
        type=int,
        default=None,
        metavar="N",
        help="Truncate inputs to N tokens (default: no truncation).",
    )
    p.add_argument(
        "--tp-plan",
        choices=["auto", "none"],
        default=None,
        help="auto = shard across ranks, none = full replica per card "
        "(default: auto with several ranks, none with one).",
    )
    p.add_argument("--iterations", type=int, default=1, metavar="N")
    p.add_argument(
        "--prompt-file",
        default=None,
        help="One prompt per line; batch row i uses line i (cycling).",
    )
    p.add_argument("--with-profiling", action="store_true")
    p.add_argument("--profile-warmup", type=int, default=DEFAULT_PROFILE_WARMUP)
    p.add_argument("--profile-active", type=int, default=DEFAULT_PROFILE_ACTIVE)
    p.add_argument("--trace-dir", default=DEFAULT_TRACE_DIR)
    p.add_argument("--profile-rows", type=int, default=DEFAULT_PROFILE_ROWS)
    p.add_argument(
        "--results-json",
        default=None,
        metavar="PATH",
        help="Append one JSON line per rank per timed run (compare_multicard_runs.py).",
    )
    p.add_argument("--label", default=None)
    return p


def _fmt(value: float | None, unit: str = "", digits: int = 1) -> str:
    return "N/A" if value is None else f"{value:.{digits}f}{unit}"


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.with_profiling:
        if args.profile_warmup < 0 or args.profile_active < 1:
            parser.error("--profile-warmup must be >= 0 and --profile-active >= 1")
        if args.iterations < args.profile_warmup + args.profile_active:
            parser.error(
                f"--with-profiling needs --iterations >= "
                f"{args.profile_warmup + args.profile_active} (got {args.iterations})"
            )
    if args.forwards_per_run < 1:
        parser.error("--forwards-per-run must be >= 1")
    dtype = _DTYPE_MAP.get(args.dtype) if args.dtype else None

    spyre_devices = os.environ.get("SPYRE_DEVICES")
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    profile_level = os.environ.get("PROFILE_LEVEL")
    if args.tp_plan is None:
        tp_plan = "auto" if world_size > 1 else None
    else:
        tp_plan = None if args.tp_plan == "none" else "auto"

    if args.prompt_file is not None:
        with open(args.prompt_file) as f:
            prompts = [line.strip() for line in f if line.strip()]
        if not prompts:
            raise RuntimeError(f"Prompt file {args.prompt_file!r} has no prompts")
    else:
        prompts = [DEFAULT_PROMPT]

    if local_rank == 0:
        print()
        print("=" * 70)
        print("  run_multicard_encoder_smoke")
        print("=" * 70)
        print(f"  SPYRE_DEVICES    : {spyre_devices!r}")
        print(f"  Model            : {args.model}")
        print(f"  tp_plan          : {tp_plan!r}")
        print(f"  batch            : {args.batch}")
        print(f"  forwards_per_run : {args.forwards_per_run}")
        print(f"  iterations       : {args.iterations}")
        print(f"  dtype            : {args.dtype or '(model default)'}")
        print(f"  Prompt File      : {args.prompt_file}")
        print(
            f"  Profiling        : {args.trace_dir if args.with_profiling else 'off'}"
            + (
                f"  (warmup={args.profile_warmup}, active={args.profile_active})"
                if args.with_profiling
                else ""
            )
        )
        print(f"  PROFILE_LEVEL    : {profile_level!r}")
        print("=" * 70)

    # ── Profiler + per-run wall clock (same scheme as run_multicard_smoke.py) ──
    phase_t: dict[str, float] = {}
    prof = None
    prof_started = False
    distributed = world_size > 1 and dist.is_available()
    run_starts: list[float] = []
    run_ends: list[float] = []
    run_steps: list[float] = []
    run_exports: list[float] = []
    export_s: float | None = None
    trace_ready = False
    if args.with_profiling:
        write_trace = torch.profiler.tensorboard_trace_handler(args.trace_dir)

        def on_trace_ready(p) -> None:
            nonlocal trace_ready
            trace_ready = True
            write_trace(p)

        from torch.profiler import ProfilerActivity, profile, schedule

        prof = profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.PrivateUse1],
            schedule=schedule(
                wait=0,
                warmup=args.profile_warmup,
                active=args.profile_active,
                repeat=1,
            ),
            record_shapes=True,
            profile_memory=True,
            on_trace_ready=on_trace_ready,
        )

    def _end_run() -> None:
        if len(run_ends) < len(run_starts):
            run_ends.append(time.perf_counter())

    @contextlib.contextmanager
    def run_ctx():
        # A run's wall clock lasts until the next run is entered (or the test
        # returns): forwards, profiler step incl. any export, output checks.
        nonlocal prof_started, trace_ready, export_s
        _end_run()
        phase_t.setdefault("warmup_end", time.perf_counter())
        gc.collect()
        gc.disable()
        try:
            if distributed and dist.is_initialized():
                dist.barrier()
            run_starts.append(time.perf_counter())
            run_steps.append(0.0)
            run_exports.append(0.0)
            if prof is not None and not prof_started:
                prof.start()
                prof_started = True
            yield
            if prof is not None:
                trace_ready = False
                t0 = time.perf_counter()
                prof.step()
                dt = time.perf_counter() - t0
                run_steps[-1] = dt
                if trace_ready:
                    run_exports[-1] = dt
                    export_s = (export_s or 0.0) + dt
        finally:
            gc.enable()

    def _warmup_start() -> None:
        phase_t["warmup_start"] = time.perf_counter()

    result = run_multicard_encoder_smoke_test(
        args.model,
        dtype=dtype,
        batch_size=args.batch,
        prompts=prompts,
        max_length=args.max_length,
        tp_plan=tp_plan,
        num_iterations=args.iterations,
        forwards_per_run=args.forwards_per_run,
        run_ctx=run_ctx,
        on_warmup_start=_warmup_start,
    )
    _end_run()
    run_walls = [end - start for start, end in zip(run_starts, run_ends)]
    if prof_started:
        trace_ready = False
        t0 = time.perf_counter()
        prof.stop()
        if trace_ready:
            export_s = (export_s or 0.0) + time.perf_counter() - t0
    for it, wall, step, exp in zip(
        result["iterations"], run_walls, run_steps, run_exports
    ):
        it["wall_s"] = wall
        it["prof_step_s"] = step if args.with_profiling else None
        it["export_s"] = exp if args.with_profiling else None
        it["wall_noexport_s"] = wall - exp

    warmup_s = None
    if "warmup_start" in phase_t and "warmup_end" in phase_t:
        warmup_s = phase_t["warmup_end"] - phase_t["warmup_start"]

    # ── Summary ──────────────────────────────────────────────────────────────
    def _summary(r: dict) -> str:
        its = r["iterations"]
        lines = [
            "",
            "=" * 70,
            f"  RESULTS SUMMARY  [rank {r['local_rank']}/{r['world_size']}]",
            "=" * 70,
            f"  SPYRE_DEVICES : {r['spyre_devices_env']!r}",
            f"  Model         : {r['model']}",
            f"  tp_plan       : {r['tp_plan']!r}",
            f"  Batch         : {r['batch_size']}  (seq_len {r['seq_len']})",
            f"  Status        : {r['status']}",
            f"  Load          : {_fmt(r['load_s'], 's')}",
            f"  Warmup        : {_fmt(warmup_s, 's')}  (untimed run, incl. compile)",
            f"  Run           : {_fmt(r['gen_s'], 's', 3)}"
            f"  ({args.forwards_per_run} forwards)",
            f"  Fwd mean      : {_fmt(r['fwd_ms'], ' ms', 2)}",
            f"  Checks        : {r['checks']}",
        ]
        if len(its) > 1:
            lines.append(f"  Timed runs    : {len(its)}/{args.iterations}")
            for i, it in enumerate(its):
                tag = ""
                if args.with_profiling:
                    if i < args.profile_warmup:
                        tag = "  (profiler warmup)"
                    elif i < args.profile_warmup + args.profile_active:
                        tag = "  (profiled)"
                lines.append(
                    f"    [{i}] {it['status']:<5} run {_fmt(it['gen_s'], 's', 3)}"
                    f"  wall {_fmt(it.get('wall_s'), 's', 3)}"
                    f"  wall-exp {_fmt(it.get('wall_noexport_s'), 's', 3)}"
                    + (
                        f"  export {_fmt(it.get('export_s'), 's', 3)}"
                        if args.with_profiling
                        else ""
                    )
                    + f"  fwd {_fmt(it['fwd_ms'], ' ms', 2)}"
                    f"  first {_fmt(it['fwd_first_ms'], ' ms', 2)}{tag}"
                )
        if args.with_profiling and r["gen_s"] is not None:
            lines.append(f"  Trace dir     : {args.trace_dir}")
            lines.append(f"  Export        : {_fmt(export_s, 's', 3)}  (all runs)")
        if r["error"]:
            lines += ["", "  ERROR DETAIL:"]
            lines += [f"    {line}" for line in r["error"].splitlines()]
        lines += ["=" * 70, ""]
        return "\n".join(lines)

    def _profile_table(prof) -> str:
        try:
            averages = prof.key_averages()
        except Exception:
            return ""
        for sort_by in ("self_device_time_total", "self_cpu_time_total"):
            try:
                table = averages.table(sort_by=sort_by, row_limit=args.profile_rows)
                break
            except (AttributeError, KeyError, ValueError):
                continue
        else:
            return ""
        header = (
            f"  PROFILE  [rank {local_rank}/{world_size}]  top {args.profile_rows} "
            f"ops by {sort_by}, over {args.profile_active} profiled run(s)"
        )
        return "\n".join(["", "=" * 70, header, "=" * 70, table, ""])

    profile_table = ""
    if prof_started and args.profile_rows > 0:
        profile_table = _profile_table(prof)
    time.sleep(local_rank * 0.3)
    sys.stdout.write(profile_table)
    sys.stdout.write(_summary(result))
    sys.stdout.flush()

    # ── JSONL (same shape as run_multicard_smoke.py, encoder metric keys) ───
    if args.results_json:
        label = args.label or (
            f"enc {args.dtype or 'default'} b{args.batch} "
            f"f{args.forwards_per_run} ws{world_size}"
            + (" replica" if world_size > 1 and tp_plan is None else "")
            + (" prof" if args.with_profiling else "")
            + (f" PROFILE_LEVEL={profile_level}" if profile_level else "")
        )
        base = {
            "label": label,
            "kind": "encoder",
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "model": args.model,
            "dtype": args.dtype,
            "batch": args.batch,
            "seq_len": result["seq_len"],
            "forwards_per_run": args.forwards_per_run,
            "max_length": args.max_length,
            "tp_plan": tp_plan,
            "prompt_file": args.prompt_file,
            "with_profiling": args.with_profiling,
            "profile_level": profile_level,
            "world_size": world_size,
            "rank": local_rank,
            "spyre_devices": spyre_devices,
            "iterations": args.iterations,
            "round": (
                int(os.environ["PROFILING_ROUND"])
                if os.environ.get("PROFILING_ROUND", "").isdigit()
                else None
            ),
            "profile_warmup": args.profile_warmup if args.with_profiling else None,
            "profile_active": args.profile_active if args.with_profiling else None,
            "load_s": result["load_s"],
            "warmup_s": warmup_s,
        }
        no_run = {
            "status": result["status"],
            "gen_s": None,
            "wall_s": None,
            "wall_noexport_s": None,
            "export_s": None,
            "prof_step_s": None,
            "fwd_ms": None,
            "fwd_first_ms": None,
            "fwd_steady_ms": None,
        }
        records = [
            {**base, "iteration": i, **it} for i, it in enumerate(result["iterations"])
        ] or [{**base, "iteration": None, **no_run}]
        try:
            with open(args.results_json, "a") as f:
                for record in records:
                    f.write(json.dumps(record) + "\n")
        except OSError as e:
            sys.stdout.write(
                f"\nCould not write --results-json {args.results_json!r}: {e}\n"
            )
        sys.stdout.flush()

    failed = result["status"] != "PASS"
    if failed and local_rank == 0:
        sys.stdout.write(
            f"\nmulticard encoder smoke FAILED (status={result['status']!r}); "
            "exiting rank 0 with code 1.  Any torchrun SIGTERM / "
            "ChildFailedError below is the teardown that follows, not the cause.\n"
        )
        sys.stdout.flush()

    # Same teardown as run_multicard_smoke.py: exit together, then release the
    # process group before interpreter teardown; skip both if a peer is gone.
    barrier_ok = True
    if world_size > 1 and dist.is_available() and dist.is_initialized():
        try:
            dist.barrier()
        except Exception as e:  # pragma: no cover - teardown best effort
            barrier_ok = False
            sys.stdout.write(f"\n[rank {local_rank}] exit barrier skipped: {e}\n")
    if not barrier_ok:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1 if failed else 0)
    if dist.is_available() and dist.is_initialized():
        try:
            dist.destroy_process_group()
        except Exception as e:  # pragma: no cover - teardown best effort
            sys.stdout.write(
                f"\n[rank {local_rank}] destroy_process_group failed: {e}\n"
            )
            sys.stdout.flush()

    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
