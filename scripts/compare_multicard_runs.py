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

"""Compare runs recorded by ``run_multicard_smoke.py --results-json``.

Each JSON line is one timed iteration of one rank.  Lines with the same label
(and, on multi-card runs, the same rank) are repeats of one config; each is
reduced to the mean of its runs after dropping:

- iterations below ``--skip-first`` (default 1) in every process.  On a
  profiled run that is the profiler's warmup run (``--profile-warmup 1``); on
  an unprofiled one it is the first timed run, dropped too so both modes are
  measured over the same iterations;
- on a profiled run, iterations after the profiler's active window, which
  ran unprofiled.

Older files without an ``iteration`` field had one line per process; there
the first ``--skip-first`` lines of each label are dropped instead.

With one file, each label is compared against the first label (or
``--baseline LABEL``)::

    python3 scripts/compare_multicard_runs.py runs.jsonl
    python3 scripts/compare_multicard_runs.py runs.jsonl --baseline "float16 b8 t64 ws1"

With several files, each file is one code version (e.g. before and after a
profiling change) and every label is compared against the same label in the
first file.  Record each version with ``scripts/run_profiling_modes.py``,
which runs every iteration of one profiling mode before moving to the next::

    python3 scripts/run_profiling_modes.py --out before.jsonl   # old code
    python3 scripts/run_profiling_modes.py --out after.jsonl    # new code
    python3 scripts/compare_multicard_runs.py before.jsonl after.jsonl

On multi-card runs every rank writes its own lines, so each card gets its own
row (e.g. ``float16 b16 t128 ws2 prof rank0`` and ``... rank1``) and is
compared against the same card in the baseline.  A ``... max`` row follows
them: for every timed run it takes the slowest rank's value of each metric,
since a tensor-parallel run is only done when its last card is.

``Export s`` is the profiler's export per trace: the whole ``prof.step()``
that closes the active window (profiler stop, event parsing and trace write).
It is summed over a process's kept runs, so it counts one trace and doesn't
shrink with the number of profiled runs, and then averaged over processes
(rounds).  ``Wall s`` stays a per-run mean, so on a profiled mode it carries
the export divided by the number of profiled runs; ``Wall-exp s`` leaves it
out.

With ``run_profiling_modes.py --rounds N`` every line records its round.
When a file has two or more rounds, a second table follows the main one:
each round in which a label and its baseline both ran is one paired sample,
and the table shows the mean difference across rounds with a 95% interval
(Student's t) and whether it is above, below or within noise of zero::

    python3 scripts/run_profiling_modes.py --out before.jsonl --rounds 4
    python3 scripts/compare_multicard_runs.py before.jsonl

``--per-round`` also prints one table per round, with each mode's mean
durations in that round and their % against the baseline in the same round,
to spot a round that is off from the others::

    python3 scripts/compare_multicard_runs.py before.jsonl --per-round

Encoder runs (``run_profiling_modes.py --encoder``) are compared the same
way; their tables show ``First fwd ms``, ``Fwd ms`` and ``Seq/s`` in place of
TTFT, ITL and Tok/s (columns with no value in any row are left out).

``--side-by-side`` puts every label of every file into one table per card,
each against one baseline: the first file's first label, or ``--baseline``
(e.g. an off run recorded without the profiler installed, next to another
build's off / prof / light runs)::

    python3 scripts/compare_multicard_runs.py enc_off.jsonl enc_tp2.jsonl --side-by-side

Needs no torch; it can run on a laptop after copying the JSONL off the pod.
"""

import argparse
import json
import os
import statistics
import sys

# (record key, column header, format)
_METRICS = [
    ("ttft_ms", "TTFT ms", "{:.3f}"),
    ("steady_itl_ms", "ITL ms", "{:.3f}"),
    ("gen_s", "Gen s", "{:.3f}"),
    ("wall_s", "Wall s", "{:.3f}"),
    ("wall_noexport_s", "Wall-exp s", "{:.3f}"),
    ("export_s", "Export s", "{:.3f}"),
    ("tok_s", "Tok/s", "{:.3f}"),
    # Encoder runs (run_multicard_encoder_smoke.py): no TTFT / ITL; Gen s is
    # the run's --forwards-per-run forwards.
    ("fwd_first_ms", "First fwd ms", "{:.3f}"),
    ("fwd_ms", "Fwd ms", "{:.3f}"),
    ("seq_s", "Seq/s", "{:.3f}"),
]

# Computed per line from other metrics, never taken as a max across ranks.
_DERIVED = {"tok_s", "seq_s"}


def _shown(rows: list[dict]) -> list[tuple[str, str, str]]:
    """The metrics with a value in at least one row (drops decoder-only or
    encoder-only columns from the other kind's tables)."""
    return [m for m in _METRICS if any(r.get(m[0]) is not None for r in rows)]


# Summed over each process's kept runs (one trace per process), then averaged
# over processes; every other metric is a mean over the kept runs.
_PER_TRACE = {"export_s"}


def _load(path: str) -> list[dict]:
    records = []
    with open(path) as f:
        for n, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as e:
                print(f"skipping {path}:{n}: {e}", file=sys.stderr)
    return records


def _suffix(r: dict) -> str:
    """`` rankN`` (or `` max``) on multi-card runs, else empty.

    Records written before ranks were recorded came from rank 0 only.
    """
    if r.get("world_size", 1) <= 1:
        return ""
    rank = r.get("rank", 0)
    return " max" if rank == "max" else f" rank{rank}"


def _key(r: dict) -> str:
    """Label, plus the rank on multi-card runs so each card gets its own row."""
    return r["label"] + _suffix(r)


def _process(r: dict) -> tuple:
    """Which process wrote a line: each process stamps all its lines alike."""
    return (r.get("round"), r.get("timestamp"))


def _add_rank_max(records: list[dict]) -> list[dict]:
    """Append, per multi-card label, one ``max`` line per timed run.

    Each rank writes its lines in the same order (process by process, run by
    run), so the n-th line of every rank is the same run; its ``max`` line
    takes the slowest rank's value of every metric.  A label whose ranks
    don't line up (a rank missing lines) gets no ``max`` lines.
    """
    by_label: dict[str, dict[int, list[dict]]] = {}
    for r in records:
        if r.get("world_size", 1) > 1 and r.get("rank") != "max":
            by_label.setdefault(r["label"], {}).setdefault(r.get("rank", 0), []).append(
                r
            )
    out = list(records)
    for label, ranks in by_label.items():
        lines = list(ranks.values())
        if len(lines) < 2:
            continue
        aligned = len({len(ls) for ls in lines}) == 1 and all(
            len({(x.get("iteration"), x.get("round")) for x in run}) == 1
            for run in zip(*lines)
        )
        if not aligned:
            print(f"label {label!r}: ranks don't line up; no max row", file=sys.stderr)
            continue
        for run in zip(*lines):
            m = dict(run[0], rank="max")
            statuses = {x["status"] for x in run}
            m["status"] = (
                "PASS"
                if statuses == {"PASS"}
                else "/".join(sorted(statuses - {"PASS"}))
            )
            for key in [k for k, _, _ in _METRICS if k not in _DERIVED]:
                vals = [x[key] for x in run if x.get(key) is not None]
                m[key] = max(vals) if vals else None
            out.append(m)
    return out


def _aggregate(kept: list[dict]) -> dict:
    """Each metric over the kept lines of one row (see ``_PER_TRACE``)."""
    agg = {}
    for key, _, _ in _METRICS:
        if key in _PER_TRACE:
            per_proc: dict[tuple, float] = {}
            for r in kept:
                if r.get(key) is not None:
                    per_proc[_process(r)] = per_proc.get(_process(r), 0.0) + r[key]
            agg[key] = statistics.fmean(per_proc.values()) if per_proc else None
        else:
            vals = [r[key] for r in kept if r.get(key) is not None]
            agg[key] = statistics.fmean(vals) if vals else None
    return agg


def _measured(r: dict, skip_first: int) -> bool:
    """Whether a per-iteration line is kept (see the module docstring)."""
    i = r["iteration"]
    if i is None:  # load or warmup failed; keep it so the failure shows
        return True
    if i < skip_first:
        return False
    if r.get("with_profiling") and r.get("profile_active") is not None:
        return i < (r.get("profile_warmup") or 0) + r["profile_active"]
    return True


def _group(records: list[dict], skip_first: int) -> dict[str, dict]:
    """Mean of each metric per label and rank, after dropping skipped runs.

    Returns rows keyed by label (plus `` rankN`` on multi-card runs), in
    first-seen order.
    """
    groups: dict[str, list[dict]] = {}
    for r in records:
        itl = r.get("steady_itl_ms")
        r["tok_s"] = r["batch"] * 1000.0 / itl if itl else None
        fwd = r.get("fwd_ms")
        r["seq_s"] = r["batch"] * 1000.0 / fwd if fwd else None
        groups.setdefault(_key(r), []).append(r)

    rows = {}
    for label, runs in groups.items():
        if all("iteration" in r for r in runs):
            kept = [r for r in runs if _measured(r, skip_first)]
        else:
            kept = runs[skip_first:]
        if not kept:
            print(
                f"label {label!r}: only {len(runs)} run(s), all dropped by "
                f"--skip-first {skip_first}",
                file=sys.stderr,
            )
            continue
        row = {
            "label": label,
            "name": runs[0]["label"],
            "suffix": _suffix(runs[0]),
            "runs": f"{len(kept)}/{len(runs)}",
            "status": "/".join(sorted({r["status"] for r in kept})),
        }
        row.update(_aggregate(kept))
        rows[label] = row
    return rows


# Two-sided 95% Student's t by degrees of freedom; 1.96 beyond the table.
_T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
        8: 2.306, 9: 2.262, 10: 2.228, 12: 2.179, 15: 2.131, 20: 2.086, 30: 2.042}  # fmt: skip


def _t95(df: int) -> float:
    known = [d for d in _T95 if d <= df]
    return _T95[max(known)] if known else _T95[1]


def _by_round(records: list[dict], skip_first: int) -> dict[str, dict[int, dict]]:
    """Each metric per label and round: {label: {round: {key: value}}}."""
    kept: dict[str, dict[int, list[dict]]] = {}
    for r in records:
        rnd = r.get("round")
        if rnd is None or r.get("iteration") is None or not _measured(r, skip_first):
            continue
        if r["status"] != "PASS":
            continue
        kept.setdefault(_key(r), {}).setdefault(rnd, []).append(r)
    return {
        label: {
            rnd: {k: v for k, v in _aggregate(rs).items() if v is not None}
            for rnd, rs in rounds.items()
        }
        for label, rounds in kept.items()
    }


def _base_name(rows: dict[str, dict], base_label: str) -> str:
    """The baseline's label without its rank, so each card has its own baseline."""
    row = rows.get(base_label)
    return row["name"] if row else base_label


def _vs_base(
    rows: dict[str, dict], base_name: str
) -> list[tuple[str, dict, dict | None]]:
    """(name, row, baseline row) per row; the baseline is the same card's row."""
    out = []
    for label, row in rows.items():
        is_base = row["name"] == base_name
        base = None if is_base else rows.get(base_name + row["suffix"])
        out.append((label + (" *" if is_base else ""), row, base))
    return out


def _print_paired(records: list[dict], skip_first: int, base_name: str) -> None:
    """Paired per-round differences against ``base_name``, if rounds were recorded."""
    rounds = _by_round(records, skip_first)
    if len({r for rs in rounds.values() for r in rs}) < 2:
        return
    suffix_of = {_key(r): _suffix(r) for r in records}
    # Each label is compared against the baseline row for the same card.
    pairs = []
    for k in rounds:
        base_key = base_name + suffix_of[k]
        if k != base_key and base_key in rounds:
            pairs.append((k, rounds[base_key]))
    if not pairs:
        return
    present = [m for rs in rounds.values() for m in rs.values()]
    keys = [k for k, _, _ in _shown(present) if k not in _DERIVED]
    headers = ["Run vs baseline", "Rounds"] + [h for k, h, _ in _METRICS if k in keys]
    table = [headers]
    for label, base in pairs:
        cells = [label]
        common = sorted(set(rounds[label]) & set(base))
        cells.append(str(len(common)))
        for key in keys:
            diffs = [
                (rounds[label][r][key] / base[r][key] - 1) * 100
                for r in common
                if key in rounds[label][r] and base[r].get(key)
            ]
            if len(diffs) < 2:
                cells.append("N/A")
                continue
            mean = statistics.fmean(diffs)
            ci = _t95(len(diffs) - 1) * statistics.stdev(diffs) / len(diffs) ** 0.5
            verdict = (
                "higher" if mean - ci > 0 else "lower" if mean + ci < 0 else "noise"
            )
            cells.append(f"{mean:+.2f}% ±{ci:.2f} {verdict}")
        table.append(cells)
    print(
        f"\nPer-round paired difference vs {base_name} on the same card "
        "(mean ± 95% interval):"
    )
    widths = [max(len(t[i]) for t in table) for i in range(len(headers))]
    for i, cells in enumerate(table):
        print("  ".join(c.ljust(w) for c, w in zip(cells, widths)))
        if i == 0:
            print("  ".join("-" * w for w in widths))
    print(
        "higher / lower = the whole interval is above / below the baseline; "
        "noise = the interval includes 0."
    )


def _print_per_round(records: list[dict], skip_first: int, base_name: str) -> None:
    """One table per recorded round: each label's means, vs the same round's baseline."""
    rounds = sorted({r["round"] for r in records if r.get("round") is not None})
    if not rounds:
        print("\n--per-round: no round recorded in this file (needs --rounds).")
        return
    for rnd in rounds:
        rows = _group([r for r in records if r.get("round") == rnd], skip_first)
        if not rows:
            continue
        has_base = any(row["name"] == base_name for row in rows.values())
        print(
            f"\n== round {rnd}"
            + ("" if has_base else f"  ({base_name!r} missing; no %)")
        )
        _print_table(_vs_base(rows, base_name))


def _cell(value, fmt: str, base) -> str:
    if value is None:
        return "N/A"
    text = fmt.format(value)
    if base:
        text += f" ({(value - base) / base * 100:+.2f}%)"
    return text


def _print_table(rows: list[tuple[str, dict, dict | None]]) -> None:
    """Print (run name, row, baseline row or None) tuples as an aligned table."""
    metrics = _shown([row for _, row, _ in rows])
    headers = ["Run", "N", "Status"] + [h for _, h, _ in metrics]
    table = [headers]
    for name, row, base in rows:
        cells = [name, row["runs"], row["status"]]
        cells += [
            _cell(row[key], fmt, base[key] if base else None) for key, _, fmt in metrics
        ]
        table.append(cells)

    widths = [max(len(t[i]) for t in table) for i in range(len(headers))]
    for i, cells in enumerate(table):
        print("  ".join(c.ljust(w) for c, w in zip(cells, widths)))
        if i == 0:
            print("  ".join("-" * w for w in widths))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "results",
        nargs="+",
        help="JSONL file(s) from --results-json; several files = several code versions.",
    )
    parser.add_argument(
        "--baseline",
        default=None,
        help="With one file: label to compare against (default: the first label).",
    )
    parser.add_argument(
        "--skip-first",
        type=int,
        default=1,
        metavar="N",
        help=(
            "Drop iterations below N in every process, or each label's first N "
            "lines in older files without iterations, before taking the mean "
            "(default: 1; 0 keeps every run)."
        ),
    )
    parser.add_argument(
        "--per-round",
        action="store_true",
        help=(
            "With one file recorded with --rounds: also print each round's own "
            "table of mean durations per mode."
        ),
    )
    parser.add_argument(
        "--side-by-side",
        action="store_true",
        help=(
            "With several files: one table per card holding every label of "
            "every file, all compared against one baseline (--baseline LABEL "
            "from the first file; default: its first label)."
        ),
    )
    args = parser.parse_args(argv)

    loaded = {path: _add_rank_max(_load(path)) for path in args.results}
    versions = {path: _group(recs, args.skip_first) for path, recs in loaded.items()}
    if not any(versions.values()):
        sys.exit("no runs found")

    if args.side_by_side:
        if len(versions) < 2:
            sys.exit("--side-by-side needs two or more files")
        if args.per_round:
            sys.exit("--per-round applies to a single file")
        first = versions[args.results[0]]
        if not first:
            sys.exit(f"{args.results[0]}: no runs found")
        base_name = _base_name(first, args.baseline or next(iter(first)))
        if not any(row["name"] == base_name for row in first.values()):
            sys.exit(f"baseline {base_name!r} not found in {args.results[0]}")
        names = {path: os.path.basename(path) for path in args.results}
        # One table per card (rank0, rank1, max; "" on single-card runs).
        suffixes = list(
            dict.fromkeys(
                row["suffix"] for rows in versions.values() for row in rows.values()
            )
        )
        for suffix in suffixes:
            base = first.get(base_name + suffix)
            print(f"\n== {suffix.strip() or 'single card'}")
            table = []
            for path, rows in versions.items():
                for row in rows.values():
                    if row["suffix"] != suffix:
                        continue
                    is_base = row is base
                    table.append(
                        (
                            f"{names[path]}: {row['name']}" + (" *" if is_base else ""),
                            row,
                            None if is_base else base,
                        )
                    )
            _print_table(table)
        print(f"\n* baseline ({names[args.results[0]]}: {base_name}).", end="  ")
    elif len(versions) == 1:
        rows = next(iter(versions.values()))
        # --baseline may name the label with or without a card (`` rank0``).
        base_name = _base_name(rows, args.baseline or next(iter(rows)))
        if not any(row["name"] == base_name for row in rows.values()):
            sys.exit(f"baseline {base_name!r} not found; labels: {list(rows)}")
        _print_table(_vs_base(rows, base_name))
        _print_paired(next(iter(loaded.values())), args.skip_first, base_name)
        if args.per_round:
            _print_per_round(next(iter(loaded.values())), args.skip_first, base_name)
        print("\n* baseline.", end="  ")
    else:
        if args.baseline is not None:
            sys.exit(
                "--baseline applies to a single file; with several, the first is the baseline"
            )
        if args.per_round:
            sys.exit("--per-round applies to a single file")
        base_rows = versions[args.results[0]]
        labels = list(
            dict.fromkeys(label for rows in versions.values() for label in rows)
        )
        names = {path: os.path.basename(path) for path in args.results}
        for label in labels:
            print(f"\n== {label}")
            base = base_rows.get(label)
            table = []
            for path, rows in versions.items():
                if label not in rows:
                    continue
                is_base = path == args.results[0]
                table.append(
                    (
                        names[path] + (" *" if is_base else ""),
                        rows[label],
                        None if is_base else base,
                    )
                )
            _print_table(table)
        print(f"\n* baseline ({names[args.results[0]]}).", end="  ")

    print(
        f"Means after dropping iterations below {args.skip_first} (and unprofiled "
        "ones on profiled runs); N = kept/total lines."
    )
    print(
        "Tok/s = batch / steady ITL (decode throughput); encoder runs: Fwd ms "
        "= mean forward, Seq/s = batch / Fwd ms, Gen s = all forwards of a run.  "
        "Wall s = per-run wall "
        "clock (generate, profiler step incl. any export, output checks); "
        "Wall-exp s = Wall s minus the export.  Export s = profiler stop, event "
        "parsing and trace write, once per trace (summed over a process's runs).  "
        "On multi-card runs, `max` = the slowest card per run."
    )


if __name__ == "__main__":
    main()
