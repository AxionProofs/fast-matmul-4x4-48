#!/usr/bin/env python3
"""
Standalone Exhaustive GL_9(Z) Unimodular Optimality Verifier for <3x3x3 : 23>
=============================================================================
Compiles the bundled C11/OpenMP exact coordinate-free unimodular search engines
(`altbasis_full_c.c` for all 9-row bases at h=0,1,2 and `altbasis_helper_c.c`
for all exact 8+1 bases at h=0) and independently verifies the Theorem 5
GL_9(Z) optimality proofs on `certs/cert_3x3_23_alt51_i12w219c23ci.json`.
"""

from __future__ import annotations
import json
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", ".."))
CERTS = os.path.join(REPO, "certs")


def compile_c(src: str, exe: str) -> None:
    cc = os.environ.get("CC", "gcc")
    cmd = [cc, "-O3", "-fopenmp", src, "-o", exe]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"Compilation failed ({' '.join(cmd)}):\n{r.stderr}")


def run_side(exe: str, mat_rows: list[list[int]], arg: str | None = None) -> str:
    payload = f"{len(mat_rows)}\n" + "\n".join(" ".join(str(int(x)) for x in row) for row in mat_rows) + "\n"
    cmd = [exe] + ([arg] if arg is not None else [])
    r = subprocess.run(cmd, input=payload, capture_output=True, text=True, check=True)
    return r.stdout


def main() -> None:
    ext = ".exe" if os.name == "nt" else ""
    with tempfile.TemporaryDirectory(prefix="gl9_verify_") as tmpdir:
        exe_full = os.path.join(tmpdir, f"altbasis_full_c{ext}")
        exe_help = os.path.join(tmpdir, f"altbasis_helper_c{ext}")

        print("[1/3] Compiling exact C11/OpenMP GL_9(Z) unimodular verifiers...")
        compile_c(os.path.join(HERE, "altbasis_full_c.c"), exe_full)
        compile_c(os.path.join(HERE, "altbasis_helper_c.c"), exe_help)

        with open(os.path.join(CERTS, "cert_3x3_23_alt51_i12w219c23ci.json"), encoding="utf-8") as f:
            c51 = json.load(f)
        U = c51["original_matrices"]["U"]          # 23 x 9
        V = c51["original_matrices"]["V"]          # 23 x 9
        W = c51["original_matrices"]["W"]          # 9 x 23
        WT = [[W[r][c] for r in range(9)] for c in range(23)]  # 23 x 9

        print("[2/3] Running exhaustive 9-row GL_9(Z) search (h=0,1,2) on i12w219c23ci...")
        min_inner = {}
        for name, M in [("U", U), ("V", V), ("W^T", WT)]:
            out = run_side(exe_full, M, "2")
            m_stats = re.search(r"n_dist=(\d+)\s+f2_indep=(\d+)\s+hits_h0=(\d+)\s+hits_h1=(\d+)\s+found_h=(-?\d+)", out)
            m_best = re.search(r"BEST:\s+inner=(\d+)\s+\(h=(\d+)\)\s+conv=(\d+)", out)
            assert m_stats and m_best, f"Unexpected output for {name}:\n{out}"
            n_dist, f2_ind, h0, h1, fh = map(int, m_stats.groups())
            inner, hh, conv = map(int, m_best.groups())
            min_inner[name] = inner
            print(f"  {name:3s}: n_dist={n_dist}, f2_indep={f2_ind}, hits_h0={h0}, hits_h1={h1}, min_inner={inner} (h={hh}, best_conv={conv})")

        print("[3/3] Running exact 8+1 helper-basis h=0 exhaustion on U, V, W^T...")
        for name, M in [("U", U), ("V", V), ("W^T", WT)]:
            out = run_side(exe_help, M)
            m_help = re.search(r"8\+1 SEARCH:[^\r\n]*", out)
            assert m_help, f"Unexpected 8+1 output for {name}:\n{out}"
            line = m_help.group(0)
            print(f"  {name:3s}: {line}")
            if name == "V":
                assert "unimod_h0_hits=0" in line, f"Expected 0 hits on V: {line}"
                assert min_inner[name] == 13

        tot = min_inner["U"] + min_inner["V"] + (min_inner["W^T"] + 14)
        assert (min_inner["U"], min_inner["V"], min_inner["W^T"] + 14) == (12, 13, 26)
        assert tot == 51
        print(f"\n[PASS] Exhaustive GL_9(Z) verification complete: U={min_inner['U']}, V={min_inner['V']}, W={min_inner['W^T']+14} -> global 9-row optimum = {tot}!")


if __name__ == "__main__":
    main()
