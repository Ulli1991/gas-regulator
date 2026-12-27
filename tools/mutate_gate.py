#!/usr/bin/env python3
"""Targeted mutation gate for the gas-regulator right-hand side.

Taken from `CC85_turbulence/tools/mutate_gate.py` (itself adopted from
`pfhopkins/gizmo_dev_shared_test_tools`), with the mutation rules replaced by ones
for the regulator model's JAX code.

A test suite that only re-runs the solver, or mirrors its formulas, passes when the
physics is broken. This tool breaks the physics on purpose, one line at a time, and
requires the tests to notice.

Workflow:
  1. Verifies that --cmd passes and records the SHA-256 of --file.
  2. Generates mutants within --lines START-END of --file:
       - a sink that becomes a source (`- f["dM_out"]` -> `+ f["dM_out"]`)
       - a complement that flips (`1.0 - x` -> `1.0 + x`)
       - a removed floor or cap (`jnp.maximum(x, 0.0)` -> `x`), and a cap that
         becomes a floor (`jnp.minimum` <-> `jnp.maximum`)
       - a dropped model parameter (`theta["eta_Z"] *` -> `1.0 *`)
       - a changed numerical factor or power (`2.0 *` -> `1.0 *`, `** 2` -> `** 3`)
       - a swapped energy reservoir (`E_th` <-> `E_kin`), relational flips
  3. Runs --cmd on up to --max-mutants of them and restores the original bytes in a
     `finally` block (checked by SHA-256). A mutant that exceeds the time limit is
     reported as TIMEOUT, not as killed, and the gate fails (exit 3) unless
     --timeout-kills is given. --cmd runs in its own process group, which is stopped
     as a whole on a timeout.
  4. Exits non-zero if the kill score is below --min-score (default 0.80).

The region is given as --lines START-END or, so that it follows the code when lines
move, as --functions FIRST,LAST: from the first line of the first named top-level
function to the last line of the last.

Usage:
  python tools/mutate_gate.py --file gas_regulator/physics.py \\
      --functions derivatives,floor_state \\
      --cmd "pytest -q -x tests/test_equations.py" --timeout 120
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import os
import re
import signal
import subprocess
import sys
import time

PHYSICS_MUTATION_RULES = [
    # a sink becomes a source in the assembled derivatives
    ("flux_sink_to_source", re.compile(r"-\s*f\[\"d"), '+ f["d'),
    ("flux_source_to_sink", re.compile(r"\+\s*f\[\"d"), '- f["d'),
    # complement flips: (1 - f_rec), (1 - eta_Z), (1 - f_thermal)
    ("one_minus_to_one_plus", re.compile(r"\b1\.0\s*-\s*(?=[A-Za-z_(])"), "1.0 + "),
    # floors and caps
    ("drop_floor_at_zero", re.compile(r"\bjnp\.maximum\(\s*([^,()]+)\s*,\s*0\.0\s*\)"), r"\1"),
    ("cap_to_floor", re.compile(r"\bjnp\.minimum\("), "jnp.maximum("),
    # a model parameter that silently stops mattering
    ("drop_parameter", re.compile(r"\btheta\[\"[A-Za-z_]+\"\]\s*\*(?!\*)"), "1.0 *"),
    ("drop_loading", re.compile(r"\b(eta_M|eta_E|f_acc|f_wind|f_th|f_kin|f_CR)\s*\*(?!\*)"),
     "1.0 *"),
    # numerical factors and powers
    ("factor_to_one", re.compile(r"(?<![\w.])([2-9])\.0\s*\*(?!\*)"), "1.0 *"),
    ("square_to_cube", re.compile(r"\*\*\s*2\b"), "** 3"),
    ("cube_to_square", re.compile(r"\*\*\s*3\b"), "** 2"),
    # the wrong energy reservoir
    ("thermal_for_kinetic", re.compile(r"\bE_kin\b(?!\s*=)"), "E_th"),
    ("total_for_thermal", re.compile(r"\bE_total\b(?!\s*=)"), "E_th"),
]

MUTATION_RULES = [
    ("rel_eq_to_neq", re.compile(r"(?<![=!<>])==(?!=)"), "!="),
    ("rel_neq_to_eq", re.compile(r"!=(?!=)"), "=="),
    ("rel_le_to_gt", re.compile(r"<="), ">"),
    ("rel_ge_to_lt", re.compile(r">="), "<"),
    ("rel_gt_to_lt", re.compile(r"(?<![=!<>A-Za-z0-9_-])>(?![=>])"), "<"),
    ("rel_lt_to_gt", re.compile(r"(?<![=!<>A-Za-z0-9_])<(?![=<A-Za-z_])"), ">"),
]


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def strip_comments_and_docstrings(text: str, is_python: bool = False) -> str:
    """Blank comments and Python multi-line strings while preserving all line/column offsets."""
    cleaned = re.sub(
        r"/\*.*?\*/",
        lambda m: "".join("\n" if ch == "\n" else " " for ch in m.group(0)),
        text,
        flags=re.S,
    )
    if is_python:
        cleaned = re.sub(
            r'("""[\s\S]*?"""|\'\'\'[\s\S]*?\'\'\')',
            lambda m: "".join("\n" if ch == "\n" else " " for ch in m.group(0)),
            cleaned,
        )
    return cleaned


def discover_mutants(
    full_text: str,
    start_line: int,
    end_line: int,
    max_mutants: int,
    include_physics: bool = True,
    is_python: bool = False,
) -> list[tuple[int, str, str, str]]:
    lines = full_text.splitlines(keepends=True)
    clean_lines = strip_comments_and_docstrings(full_text, is_python=is_python).splitlines(
        keepends=True
    )
    mutants: list[tuple[int, str, str, str]] = []
    rules = (PHYSICS_MUTATION_RULES + MUTATION_RULES) if include_physics else MUTATION_RULES
    lo = max(1, start_line) - 1
    hi = min(len(lines), end_line)
    skip_prefixes = ("#", "//", '"""', "'''", "assert", "check(", "for(", "for (")
    for idx in range(lo, hi):
        orig = lines[idx]
        clean = clean_lines[idx]
        stripped = clean.strip()
        if not stripped or stripped.startswith(skip_prefixes):
            continue
        code_part = clean.split("#", 1)[0].split("//", 1)[0]
        for rule_name, pat, repl in rules:
            for m in pat.finditer(code_part):
                s, e = m.start(), m.end()
                mutated_line = orig[:s] + m.expand(repl) + orig[e:]
                if mutated_line != orig:
                    mutants.append((idx + 1, rule_name, orig, mutated_line))
                    if len(mutants) >= max_mutants:
                        return mutants
    return mutants


def drop_bytecode(fpath: str) -> None:
    """Remove cached `.pyc` files so same-second single-char mutations are never masked."""
    if not fpath.endswith(".py"):
        return
    d, stem = os.path.dirname(fpath), os.path.splitext(os.path.basename(fpath))[0]
    candidates = [*glob.glob(os.path.join(d, "__pycache__", f"{stem}.*.pyc")),
                  os.path.join(d, f"{stem}.pyc")]
    for c in candidates:
        if os.path.exists(c):
            os.remove(c)


TIMEOUT_RC = 124


def stop_group(proc: subprocess.Popen) -> None:
    """Stop the whole process group of --cmd, so that nothing started by the shell outlives it."""
    # macOS answers EPERM for a group that holds only an unreaped process
    gone = (ProcessLookupError, PermissionError)
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(proc.pid, sig)
        except gone:
            return
        t_end = time.monotonic() + 5.0
        while time.monotonic() < t_end:
            proc.poll()
            try:
                os.killpg(proc.pid, 0)
            except gone:
                return
            time.sleep(0.05)


def run_cmd(cmd: str, cwd: str, timeout_s: float) -> tuple[int, float, str]:
    """(return code, seconds, output); the code is TIMEOUT_RC past the time limit."""
    t0 = time.monotonic()
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    proc = subprocess.Popen(
        ["bash", "-c", cmd],
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env=env,
        text=True,
        start_new_session=True,
    )
    try:
        out, _ = proc.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        stop_group(proc)
        proc.wait()
        return TIMEOUT_RC, time.monotonic() - t0, "TIMEOUT"
    except BaseException:
        stop_group(proc)
        raise
    return proc.returncode, time.monotonic() - t0, out


def function_range(source: str, names: list[str]) -> tuple[int, int]:
    """(first line, last line) spanned by the named top-level functions."""
    import ast
    found = {node.name: (node.lineno, node.end_lineno) for node in ast.parse(source).body
             if isinstance(node, ast.FunctionDef)}
    missing = [n for n in names if n not in found]
    if missing:
        sys.exit(f"ERROR: no top-level function(s) {missing} in the target file")
    return min(found[n][0] for n in names), max(found[n][1] for n in names)


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--file", required=True, help="Target source file to mutate temporarily")
    region = ap.add_mutually_exclusive_group(required=True)
    region.add_argument("--lines", help="1-indexed inclusive line range START-END")
    region.add_argument("--functions", help="Comma-separated top-level function names; "
                        "the region runs from the first of them to the end of the last")
    ap.add_argument("--cmd", required=True, help="Fast verification command (must exit 0)")
    ap.add_argument("--cwd", default=".", help="Working directory for --cmd")
    ap.add_argument("--max-mutants", type=int, default=8)
    ap.add_argument("--min-score", type=float, default=0.80)
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--timeout-kills", action="store_true",
                    help="Count a mutant that exceeds the time limit as killed")
    ap.add_argument("--no-physics", action="store_true", help="Disable domain physics mutators")
    args = ap.parse_args()

    fpath = os.path.abspath(args.file)
    cwd = os.path.abspath(args.cwd)
    with open(fpath, "rb") as fh:
        orig_bytes = fh.read()
    if args.functions:
        start_l, end_l = function_range(orig_bytes.decode("utf-8"), args.functions.split(","))
    else:
        m_rng = re.match(r"^(\d+)-(\d+)$", args.lines)
        if not m_rng:
            sys.exit("ERROR: --lines must be START-END (e.g. 118-240)")
        start_l, end_l = int(m_rng.group(1)), int(m_rng.group(2))
    orig_sha = sha256_bytes(orig_bytes)

    drop_bytecode(fpath)
    rc0, dt0, out0 = run_cmd(args.cmd, cwd, args.timeout)
    if rc0 != 0:
        sys.stderr.write(f"BASELINE FAILED (rc={rc0} in {dt0:.2f}s):\n{out0}\n")
        return 2

    full_text = orig_bytes.decode("utf-8")
    lines = full_text.splitlines(keepends=True)
    mutants = discover_mutants(
        full_text,
        start_l,
        end_l,
        args.max_mutants,
        include_physics=not args.no_physics,
        is_python=fpath.endswith(".py"),
    )
    base = os.path.basename(fpath)
    if not mutants:
        print(f"No candidate mutation sites in {base}:{start_l}-{end_l}")
        return 0

    print(
        f"Baseline PASS ({dt0:.2f}s). Running {len(mutants)} targeted mutants on "
        f"{base}:{start_l}-{end_l}..."
    )
    killed = timed_out = 0
    limit = max(args.timeout, 3.0 * dt0 + 2.0)
    try:
        for i, (lineno, rule, before, after) in enumerate(mutants, 1):
            mut_lines = list(lines)
            mut_lines[lineno - 1] = after
            with open(fpath, "wb") as fh:
                fh.write("".join(mut_lines).encode("utf-8"))
            drop_bytecode(fpath)
            rc, dt, _ = run_cmd(args.cmd, cwd, limit)
            if rc == TIMEOUT_RC and not args.timeout_kills:
                timed_out += 1
                status = "TIMEOUT"
            elif rc != 0:
                killed += 1
                status = "KILLED"
            else:
                status = "SURVIVED"
            b_snip = before.strip()[:40]
            a_snip = after.strip()[:40]
            print(
                f"  [{i}/{len(mutants)}] {status:<8} L{lineno:<4} {rule:<26} "
                f"({dt:.2f}s): {b_snip} -> {a_snip}"
            )
    finally:
        with open(fpath, "wb") as fh:
            fh.write(orig_bytes)
        drop_bytecode(fpath)
        with open(fpath, "rb") as fh:
            restored_sha = sha256_bytes(fh.read())
        assert restored_sha == orig_sha, "FATAL: file restore hash mismatch!"

    score = killed / len(mutants)
    print(
        f"Mutation score: {killed}/{len(mutants)} ({100.0 * score:.1f}%, "
        f"bar {100.0 * args.min_score:.1f}%) — original SHA-256 verified intact."
    )
    if timed_out:
        print(f"NOT TESTED: {timed_out} mutant(s) exceeded the limit of {limit:.0f} s; raise "
              "--timeout, or pass --timeout-kills if a hang is the expected failure.")
        return 3
    return 0 if score >= args.min_score else 1


if __name__ == "__main__":
    sys.exit(main())
