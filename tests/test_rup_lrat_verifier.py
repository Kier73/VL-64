"""Comprehensive verification suite for VL-64's <4 KB RUP/LRAT UNSAT verifier."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

import vld
import vld64
from experiments.model_fabric.model_seed import build_model_seed
from experiments.seed_fabric.build import ROOT, SEED_CEILING, build
from experiments.seed_fabric.build_model import build_model
from vld64 import (
    parse_dimacs_cnf,
    verify_bundle_standalone,
    verify_lrat,
    verify_rup,
    verify_unsat_proof,
)


def _cnf_str(nv: int, clauses: list[list[int]]) -> str:
    body = "".join(" ".join(map(str, cl)) + " 0\n" for cl in clauses)
    return f"p cnf {nv} {len(clauses)}\n{body}"


def _php(pigeons: int, holes: int) -> tuple[int, list[list[int]]]:
    def var(i: int, j: int) -> int:
        return i * holes + j + 1

    clauses = [[var(i, j) for j in range(holes)] for i in range(pigeons)]
    for j in range(holes):
        for i in range(pigeons):
            for k in range(i + 1, pigeons):
                clauses.append([-var(i, j), -var(k, j)])
    return pigeons * holes, clauses


def _schur(n: int, colors: int) -> tuple[int, list[list[int]]]:
    def var(x: int, c: int) -> int:
        return (x - 1) * colors + c + 1

    clauses = [[var(x, c) for c in range(colors)] for x in range(1, n + 1)]
    for x in range(1, n + 1):
        for y in range(x, n + 1):
            if x + y <= n:
                for c in range(colors):
                    if x == y:
                        clauses.append([-var(x, c), -var(2 * x, c)])
                    else:
                        clauses.append([-var(x, c), -var(y, c), -var(x + y, c)])
    return n * colors, clauses


def _tseitin(
    n_verts: int, edges: list[tuple[int, int]], charges: list[int]
) -> tuple[int, list[list[int]]]:
    clauses: list[list[int]] = []
    for u in range(n_verts):
        inc = [idx + 1 for idx, (a, b) in enumerate(edges) if a == u or b == u]
        for mask in range(1 << len(inc)):
            if mask.bit_count() % 2 != charges[u]:
                clauses.append(
                    [inc[i] if ((mask >> i) & 1) == 0 else -inc[i] for i in range(len(inc))]
                )
    return len(edges), clauses


def _prove_unsat(nv: int, clauses: list[list[int]]) -> tuple[str, str]:
    """Small test-only 1-UIP CDCL solver emitting exact RUP and LRAT certificates."""
    db: dict[int, list[int]] = {i + 1: list(c) for i, c in enumerate(clauses)}
    nid = len(clauses)
    rup_lines: list[str] = []
    lrat_lines: list[str] = []
    val = [0] * (nv + 1)
    level = [0] * (nv + 1)
    reason = [0] * (nv + 1)
    trail: list[int] = []
    dec_pos: list[int] = []

    def lval(lit: int) -> int:
        return val[lit] if lit > 0 else -val[-lit]

    def assign(lit: int, r: int) -> None:
        v = abs(lit)
        val[v] = 1 if lit > 0 else -1
        level[v] = len(dec_pos)
        reason[v] = r
        trail.append(lit)

    def propagate() -> int:
        changed = True
        while changed:
            changed = False
            for cid, cl in db.items():
                unit = 0
                sat = False
                for lit in cl:
                    lv = lval(lit)
                    if lv == 1:
                        sat = True
                        break
                    if lv == 0:
                        if unit:
                            sat = True
                            break
                        unit = lit
                if sat:
                    continue
                if unit == 0:
                    return cid
                assign(unit, cid)
                changed = True
        return 0

    def analyze(conf_cid: int) -> tuple[list[int], list[int]]:
        cur_lvl = len(dec_pos)
        learned = set(db[conf_cid])
        hints = [conf_cid]
        idx = len(trail) - 1
        while True:
            if sum(1 for lit in learned if level[abs(lit)] == cur_lvl) <= 1:
                break
            while -trail[idx] not in learned:
                idx -= 1
            p = trail[idx]
            idx -= 1
            r = reason[abs(p)]
            hints.append(r)
            learned.discard(-p)
            for lit in db[r]:
                if lit != p:
                    learned.add(lit)
        lvl0 = {abs(lit) for lit in learned if level[abs(lit)] == 0}
        seen = set(hints)
        for p in reversed(trail):
            if level[abs(p)] == 0 and abs(p) in lvl0:
                r = reason[abs(p)]
                if r not in seen:
                    seen.add(r)
                    hints.append(r)
                learned.discard(-p)
                for lit in db[r]:
                    if lit != p:
                        lvl0.add(abs(lit))
        pos = {reason[abs(p)]: k for k, p in enumerate(trail) if reason[abs(p)]}
        ordered = sorted((h for h in hints if h != conf_cid), key=pos.__getitem__) + [conf_cid]
        return sorted(learned), ordered

    def backtrack(lvl: int) -> None:
        while len(dec_pos) > lvl:
            mark = dec_pos.pop()
            while len(trail) > mark:
                lit = trail.pop()
                v = abs(lit)
                val[v] = level[v] = reason[v] = 0

    while True:
        conf = propagate()
        if conf:
            if not dec_pos:
                used = {conf}
                need = {abs(lit) for lit in db[conf]}
                for p in reversed(trail):
                    if abs(p) in need:
                        r = reason[abs(p)]
                        used.add(r)
                        for lit in db[r]:
                            if lit != p:
                                need.add(abs(lit))
                pos = {reason[abs(p)]: k for k, p in enumerate(trail) if reason[abs(p)]}
                ordered = sorted((h for h in used if h != conf), key=pos.__getitem__) + [conf]
                nid += 1
                rup_lines.append("0")
                lrat_lines.append(f"{nid} 0 " + " ".join(map(str, ordered)) + " 0")
                return "\n".join(rup_lines) + "\n", "\n".join(lrat_lines) + "\n"
            cl, ordered = analyze(conf)
            nid += 1
            db[nid] = cl
            rup_lines.append((" ".join(map(str, cl)) + " 0").strip())
            body = " ".join(map(str, cl))
            lrat_lines.append(
                f"{nid} {body + ' ' if body else ''}0 " + " ".join(map(str, ordered)) + " 0"
            )
            bt = max((level[abs(lit)] for lit in cl if level[abs(lit)] < len(dec_pos)), default=0)
            backtrack(bt)
        else:
            pick = next((x for x in range(1, nv + 1) if val[x] == 0), 0)
            if pick == 0:
                raise RuntimeError("Formula is SAT")
            dec_pos.append(len(trail))
            assign(pick, 0)


# --- 1. Budget, Namespace & Packaging Invariants ---


def test_verifier_module_under_4kb_and_all_vl64_bundles_under_64kib() -> None:
    src_dir = Path(vld64.__file__).resolve().parent
    proof_mod = src_dir / "micro_proof.py"
    raw_mod_bytes = proof_mod.stat().st_size
    assert raw_mod_bytes < 4096, f"micro_proof.py is {raw_mod_bytes} B >= 4096 B!"
    assert raw_mod_bytes < 4000, f"micro_proof.py is {raw_mod_bytes} B >= 4000 B!"

    total_core = sum(p.stat().st_size for p in src_dir.glob("*.py"))
    assert total_core <= SEED_CEILING, f"Core {total_core} B exceeds 64 KiB!"

    seed_blob, _, seed_rep = build(ROOT)
    assert len(seed_blob) <= SEED_CEILING
    assert seed_rep["source_bytes"] == total_core

    mseed_blob, _ = build_model_seed(ROOT)
    assert len(mseed_blob) <= SEED_CEILING

    bm_blob, _, _ = build_model(ROOT, external=False)
    be_blob, _, _ = build_model(ROOT, external=True)
    assert len(bm_blob) <= SEED_CEILING
    assert len(be_blob) <= SEED_CEILING


def test_public_api_and_legacy_namespace_parity() -> None:
    for name in ("parse_dimacs_cnf", "verify_rup", "verify_lrat", "verify_unsat_proof"):
        assert name in vld64.__all__
        assert getattr(vld, name) is getattr(vld64, name)


# --- 2. Real Combinatorial UNSAT Benchmarks (RUP & LRAT) ---


@pytest.mark.parametrize(
    ("label", "nv", "clauses"),
    [
        ("PHP(3,2)", *_php(3, 2)),
        ("PHP(4,3)", *_php(4, 3)),
        (
            "Tseitin_K4",
            *_tseitin(4, [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)], [1, 0, 0, 0]),
        ),
        (
            "Tseitin_W4",
            *_tseitin(
                5,
                [(0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (2, 3), (3, 4), (4, 1)],
                [1, 0, 0, 0, 0],
            ),
        ),
        ("Schur_S2", *_schur(5, 2)),
        ("Schur_S3", *_schur(14, 3)),
    ],
)
def test_real_combinatorial_unsat_rup_and_lrat(
    label: str, nv: int, clauses: list[list[int]]
) -> None:
    cnf = _cnf_str(nv, clauses)
    rup_proof, lrat_proof = _prove_unsat(nv, clauses)

    r_rup = verify_rup(cnf, rup_proof)
    assert r_rup["verified"] is True, (label, r_rup)
    assert r_rup["status"] == "VERIFIED"
    assert r_rup["format"] == "rup"
    assert r_rup["derived_empty"] is True
    assert r_rup["num_vars"] == nv
    assert r_rup["num_clauses"] == len(clauses)
    assert r_rup["steps"] >= 1
    assert r_rup["reason"] is None
    assert len(r_rup["cnf_digest"]) == 64
    assert len(r_rup["proof_digest"]) == 64
    assert len(r_rup["receipt_digest"]) == 64

    r_lrat = verify_lrat(cnf, lrat_proof)
    assert r_lrat["verified"] is True, (label, r_lrat)
    assert r_lrat["status"] == "VERIFIED"
    assert r_lrat["format"] == "lrat"
    assert r_lrat["derived_empty"] is True
    assert r_lrat["steps"] == r_rup["steps"]
    assert r_lrat["cnf_digest"] == r_rup["cnf_digest"]

    # Auto-detection matches explicit format checks.
    assert verify_unsat_proof(cnf, rup_proof)["format"] == "rup"
    assert verify_unsat_proof(cnf, rup_proof)["verified"] is True
    assert verify_unsat_proof(cnf, lrat_proof)["format"] == "lrat"
    assert verify_unsat_proof(cnf, lrat_proof)["verified"] is True


# --- 3. Clause Deletions, Tautologies, Duplicates, Extension Vars & LRAT RAT ---


def test_clause_deletions_multiset_and_lrat_deletions() -> None:
    # Duplicate unit clause (1) appears twice: deleting once preserves UNSAT; deleting twice breaks it.
    cnf = "p cnf 1 3\n1 0\n1 0\n-1 0\n"
    res_one_del = verify_rup(cnf, "d 1 0\n0\n")
    assert res_one_del["verified"] is True
    assert res_one_del["deletions"] == 1

    res_two_del = verify_rup(cnf, "d 1 0\nd 1 0\n0\n")
    assert res_two_del["verified"] is False
    assert res_two_del["status"] == "REJECTED"

    # Order-insensitive RUP deletion: deleting `d 2 1 0` removes CNF clause `1 2 0`.
    cnf_ord = "p cnf 2 3\n1 2 0\n-1 0\n-2 0\n"
    assert verify_rup(cnf_ord, "0\n")["verified"] is True
    assert verify_rup(cnf_ord, "d 2 1 0\n0\n")["verified"] is False

    # LRAT deletion of unused clause succeeds, but referencing or reusing a deleted ID fails closed.
    lrat_ok = "3 d 1 0\n4 0 2 3 0\n"
    r_ok = verify_lrat(cnf, lrat_ok)
    assert r_ok["verified"] is True
    assert r_ok["deletions"] == 1

    assert verify_lrat(cnf, "3 d 1 0\n4 0 1 3 0\n")["verified"] is False
    assert verify_lrat(cnf, "3 d 1 0\n1 0 2 3 0\n")["verified"] is False


def test_tautologies_duplicates_comments_bytes_and_extension_vars() -> None:
    cnf = (
        "c comment line\r\n"
        "p cnf 2 4\r\n"
        "1 -1 0\r\n"  # ID 1: tautology in CNF
        "1 1 2 0\r\n"  # ID 2: duplicate literal -> (1, 2)
        "-1 2 0\r\n"  # ID 3
        "-2 -2 0\r\n"  # ID 4: duplicate unit -> (-2,)
    )
    rup = "c RUP proof\r\n1 -1 0\r\n2 2 99 0\r\n2 2 0\r\n0\r\n"
    r1 = verify_rup(cnf.encode("utf-8"), rup.encode("utf-8"))
    assert r1["verified"] is True
    assert r1["steps"] == 4

    # In LRAT, CNF ID 1 is the tautology; IDs 2, 3, 4 must remain aligned!
    lrat = "c LRAT proof\r\n5 1 -1 0 0\r\n6 2 2 0 2 3 0\r\n7 0 6 4 0\r\n"
    r2 = verify_lrat(cnf, lrat)
    assert r2["verified"] is True

    # Referencing CNF tautology ID 1 as a hint must fail closed.
    r_taut_hint = verify_lrat(cnf, "5 2 0 1 2 3 0\n6 0 5 4 0\n")
    assert r_taut_hint["verified"] is False

    # Tautology addition with bogus hints must fail closed.
    r_taut_bogus = verify_lrat(cnf, "5 1 -1 0 2 0\n6 2 0 2 3 0\n7 0 6 4 0\n")
    assert r_taut_bogus["verified"] is False


def test_cnf_with_explicit_empty_clause() -> None:
    cnf = "p cnf 0 1\n0\n"
    assert verify_rup(cnf, "0\n")["verified"] is True
    assert verify_lrat(cnf, "2 0 1 0\n")["verified"] is True
    # Proof must still explicitly derive empty clause; empty proof is rejected.
    assert verify_rup(cnf, "")["verified"] is False
    assert verify_lrat(cnf, "")["verified"] is False


def test_lrat_rat_extended_resolution_and_two_phase_rat() -> None:
    # 1. Pure Tseitin extension variable 3 <-> (1 & 2) via LRAT RAT on PHP-like UNSAT CNF:
    #    1:(1,2)  2:(-1,2)  3:(1,-2)  4:(-1,-2)
    cnf = "p cnf 2 4\n1 2 0\n-1 2 0\n1 -2 0\n-1 -2 0\n"
    # Step 5: (3 -1 -2) pivot 3 (fresh, 0 clauses with -3 -> empty hints valid RAT)
    # Step 6: (-3 1) pivot -3 (only clause 5 has +3; resolvent (-3,1,-1,-2) blocked by 1/-1!)
    # Step 7: (-3 2) pivot -3 (only clause 5 has +3; resolvent (-3,2,-1,-2) blocked by 2/-2!)
    # Step 8: (-3) RUP from 6, 7, 4 (under 3=T: 6->1, 7->2, 4->conflict!)
    # Step 9: (1) RUP from 1, 3? Wait: (1 2) & (1 -2) -> 1!
    # Step 10: (2) RUP from 1, 2? (-1 2) & (1 2) -> 2!
    # Step 11: 0 from 9, 10, 4 (or using 5, 8, 9, 10 -> 5 gives 3, 8 conflicts!)
    lrat_ext = (
        "5 3 -1 -2 0 0\n"
        "6 -3 1 0 0\n"
        "7 -3 2 0 0\n"
        "8 -3 0 6 7 4 0\n"
        "9 1 0 1 3 0\n"
        "10 2 0 1 2 0\n"
        "10 d 4 0\n"
        "11 0 9 10 5 8 0\n"
    )
    res = verify_lrat(cnf, lrat_ext)
    assert res["verified"] is True, res
    assert res["deletions"] == 1

    # 2. Non-tautological two-phase LRAT RAT (strictly non-RUP):
    #    Under 1=F: UP sets 4=T, 3=F, 2=T; clauses 6..9 over (5,6) have no units so [1] is NOT RUP.
    #    Phase-1 hint 1=(1,4) propagates 4=T, blocking clauses 2=(-1,4,3) & 10=(-1,4),
    #    and feeding unblocked clause 3=(-1,-4,2) with RAT sub-hints [4, 5].
    cnf_rat = (
        "p cnf 6 10\n"
        "1 4 0\n"  # 1
        "-1 4 3 0\n"  # 2: blocked by Phase-1 4=T
        "-1 -4 2 0\n"  # 3: unblocked -> RAT sub-hints [4, 5]
        "2 3 0\n"  # 4
        "-3 -4 0\n"  # 5
        "-4 5 6 0\n"  # 6
        "-4 5 -6 0\n"  # 7
        "-4 -5 6 0\n"  # 8
        "-4 -5 -6 0\n"  # 9
        "-1 4 0\n"  # 10: blocked by Phase-1 4=T
    )
    # Confirm [1] is strictly NOT RUP!
    assert verify_rup(cnf_rat, "1 0\n0\n")["verified"] is False
    # Confirm two-phase LRAT RAT certifies UNSAT!
    lrat_rat = (
        "11 1 0 1 -3 4 5 0\n"  # Two-phase RAT: Phase-1 [1], RAT -3 [4, 5]; clauses 2 & 10 blocked by Phase-1!
        "12 4 0 11 10 0\n"
        "13 5 0 12 6 7 0\n"
        "14 0 12 13 8 9 0\n"
    )
    res_rat = verify_lrat(cnf_rat, lrat_rat)
    assert res_rat["verified"] is True, res_rat
    assert res_rat["steps"] == 4

    # Adversarial LRAT RAT tampering must ALL fail closed:
    # (a) Missing RAT hint for unblocked clause 3
    assert verify_lrat(cnf_rat, "11 1 0 1 0\n12 4 0 11 10 0\n13 5 0 12 6 7 0\n14 0 12 13 8 9 0\n")["verified"] is False
    # (b) Duplicate negative RAT target -3
    assert verify_lrat(cnf_rat, "11 1 0 1 -3 4 5 -3 4 5 0\n12 4 0 11 10 0\n13 5 0 12 6 7 0\n14 0 12 13 8 9 0\n")["verified"] is False
    # (c) Bogus negative RAT target -6 (does not contain -1)
    assert verify_lrat(cnf_rat, "11 1 0 1 -3 4 5 -6 0\n12 4 0 11 10 0\n13 5 0 12 6 7 0\n14 0 12 13 8 9 0\n")["verified"] is False
    # (d) Unexpected hints on Phase-1 blocked clause -2
    assert verify_lrat(cnf_rat, "11 1 0 1 -2 4 -3 4 5 0\n12 4 0 11 10 0\n13 5 0 12 6 7 0\n14 0 12 13 8 9 0\n")["verified"] is False
    # (e) Empty clause attempting RAT with empty hints
    assert verify_lrat(cnf_rat, "11 0 0\n")["verified"] is False
    # (f) Blocked clause -2 listed with empty sub-hints IS valid
    lrat_rat_explicit_blk = lrat_rat.replace("11 1 0 1 -3 4 5 0", "11 1 0 1 -2 -3 4 5 0")
    assert verify_lrat(cnf_rat, lrat_rat_explicit_blk)["verified"] is True
    # (g) Phase-1 conflict before negative RAT hints must fail closed
    cnf_p1_cf = "p cnf 2 3\n1 0\n-1 2 0\n-2 0\n"
    assert verify_lrat(cnf_p1_cf, "4 1 0 1 -2 3 0\n5 0 4 2 3 0\n")["verified"] is False


# --- 4. Satisfiable CNF Rejection ---


def test_satisfiable_cnfs_strictly_rejected() -> None:
    sat_cases = [
        ("empty_cnf", "p cnf 0 0\n", "0\n", "1 0 0\n"),
        ("tautology_only", "p cnf 1 1\n1 -1 0\n", "0\n", "2 0 1 0\n"),
        ("php_3_3_sat", _cnf_str(*_php(3, 3)), "1 0\n0\n", "13 1 0 1 2 0\n14 0 13 0\n"),
        ("schur_s2_n4_sat", _cnf_str(*_schur(4, 2)), "0\n", "100 0 1 0\n"),
        (
            "tseitin_k4_even_sat",
            _cnf_str(*_tseitin(4, [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)], [1, 1, 0, 0])),
            "0\n",
            "17 0 1 2 0\n",
        ),
    ]
    for label, cnf, rup, lrat in sat_cases:
        r1 = verify_rup(cnf, rup)
        r2 = verify_lrat(cnf, lrat)
        assert r1["verified"] is False and r1["status"] == "REJECTED", label
        assert r2["verified"] is False and r2["status"] == "REJECTED", label


# --- 5. Tampered & Incomplete Proof Rejection ---


def test_tampered_and_incomplete_php43_proofs_rejected() -> None:
    nv, cls = _php(4, 3)
    cnf = _cnf_str(nv, cls)
    rup_ok, lrat_ok = _prove_unsat(nv, cls)
    assert verify_rup(cnf, rup_ok)["verified"] is True
    assert verify_lrat(cnf, lrat_ok)["verified"] is True

    rup_lines = rup_ok.strip().splitlines()
    lrat_lines = lrat_ok.strip().splitlines()

    # 1. Missing empty clause (drop final line)
    assert verify_rup(cnf, "\n".join(rup_lines[:-1]) + "\n")["verified"] is False
    assert verify_lrat(cnf, "\n".join(lrat_lines[:-1]) + "\n")["verified"] is False

    # 2. Premature empty clause
    assert verify_rup(cnf, "0\n")["verified"] is False
    assert verify_lrat(cnf, f"{len(cls) + 1} 0 1 2 0\n")["verified"] is False

    # 3. Empty / comment-only proofs
    for empty_p in ("", "   \n", "c only comments\nc nothing here\n"):
        assert verify_rup(cnf, empty_p)["verified"] is False
        assert verify_lrat(cnf, empty_p)["verified"] is False
        assert verify_unsat_proof(cnf, empty_p)["verified"] is False

    # 4. Tamper a literal sign in a learned RUP clause
    tampered_rup = list(rup_lines)
    toks = tampered_rup[0].split()
    toks[0] = str(-int(toks[0]))
    tampered_rup[0] = " ".join(toks)
    assert verify_rup(cnf, "\n".join(tampered_rup) + "\n")["verified"] is False

    # 5. Tamper LRAT hints: drop last conflict hint, add extra trailing hint, wrong ID, future ID, non-monotonic ID
    last = lrat_lines[-1].split()
    # Drop final conflict hint
    bad_drop = lrat_lines[:-1] + [" ".join(last[:-2] + ["0"])]
    assert verify_lrat(cnf, "\n".join(bad_drop) + "\n")["verified"] is False

    # Extra trailing hint after conflict
    bad_extra = lrat_lines[:-1] + [" ".join(last[:-1] + ["1", "0"])]
    assert verify_lrat(cnf, "\n".join(bad_extra) + "\n")["verified"] is False

    # Nonexistent hint ID
    bad_id = lrat_lines[:-1] + [" ".join(last[:-2] + ["999999", "0"])]
    assert verify_lrat(cnf, "\n".join(bad_id) + "\n")["verified"] is False

    # Non-monotonic clause ID (reuse CNF ID 1)
    first_lrat = lrat_lines[0].split()
    bad_mono = [" ".join(["1"] + first_lrat[1:])] + lrat_lines[1:]
    assert verify_lrat(cnf, "\n".join(bad_mono) + "\n")["verified"] is False

    # Self-referencing hint on first step
    bad_self = [
        " ".join(first_lrat[:-1] + [first_lrat[0], "0"])
    ] + lrat_lines[1:]
    assert verify_lrat(cnf, "\n".join(bad_self) + "\n")["verified"] is False

    # Satisfied hint & non-unit hint checks on tiny UNSAT CNF
    tiny = "p cnf 3 4\n1 2 0\n-1 2 0\n-2 0\n2 3 0\n"
    # Valid LRAT: 5 2 0 1 2 0 ; 6 0 5 3 0
    assert verify_lrat(tiny, "5 2 0 1 2 0\n6 0 5 3 0\n")["verified"] is True
    # Satisfied hint (clause 3 is (-2,) which is ALREADY satisfied under ~[2] where -2=T!)
    assert verify_lrat(tiny, "5 2 0 3 1 2 0\n6 0 5 3 0\n")["verified"] is False
    # Non-unit hint (clause 4 is (2, 3); under ~[1, 2], wait: under empty clause (), clause 1=(1,2) has 2 unassigned lits!)
    assert verify_lrat(tiny, "5 0 1 2 3 0\n")["verified"] is False

    # Cross-format rejection: RUP fed to verify_lrat and LRAT fed to verify_rup
    assert verify_lrat(cnf, rup_ok)["verified"] is False
    assert verify_rup(cnf, lrat_ok)["verified"] is False


# --- 6. Malformed Syntax & Adversarial Input Rejection ---


@pytest.mark.parametrize(
    "bad_cnf",
    [
        "",
        "1 0\n-1 0\n",  # missing header
        "p sat 1 2\n1 0\n-1 0\n",  # wrong format tag
        "p cnf 1 2 extra\n1 0\n-1 0\n",  # extra header token
        "p cnf 1 2\np cnf 1 2\n1 0\n-1 0\n",  # duplicate header
        "1 0\np cnf 1 1\n",  # clause before header
        "p cnf -1 0\n",  # negative var count
        "p cnf 2000000 0\n",  # exceeds _MAX_VAR bound
        "p cnf 1 2\n1 0\n",  # clause count mismatch (too few)
        "p cnf 1 1\n1 0\n-1 0\n",  # clause count mismatch (too many)
        "p cnf 1 1\n1\n",  # unterminated clause
        "p cnf 1 1\n2 0\n",  # literal exceeds declared vars
        "p cnf 1 1\n+1 0\n",  # plus sign
        "p cnf 1 1\n-0\n",  # negative zero
        "p cnf 1 1\n1_0 0\n",  # underscore int
        "p cnf 1 1\n1.0 0\n",  # float
        "p cnf 1 1\n\u0665 0\n",  # non-ASCII digit
        "p cnf 1 1\n\u00b2 0\n",  # superscript digit
        "clause 1 0\np cnf 1 1\n1 0\n",  # non-comment word starting with c
    ],
)
def test_malformed_dimacs_cnf_rejected(bad_cnf: str) -> None:
    with pytest.raises(ValueError):
        parse_dimacs_cnf(bad_cnf)
    r = verify_rup(bad_cnf, "0\n")
    assert r["verified"] is False
    assert r["status"] == "REJECTED"
    assert r["reason"]


@pytest.mark.parametrize(
    ("fmt", "bad_proof"),
    [
        ("rup", "1 2\n0\n"),  # missing terminating 0
        ("rup", "1 0 2 0\n0\n"),  # internal 0
        ("rup", "d\n0\n"),  # bare d
        ("rup", "d 1 2\n0\n"),  # deletion missing 0
        ("rup", "d 1 0 2 0\n0\n"),  # deletion internal 0
        ("rup", "x 1 0\n0\n"),  # unknown prefix
        ("rup", "+1 0\n0\n"),  # plus token
        ("rup", "-0\n"),  # negative zero
        ("rup", "2000000 0\n0\n"),  # exceeds max var bound
        ("rup", "0\ngarbage\n"),  # trailing malformed line after 0
        ("lrat", "3 0 1 2\n"),  # missing trailing 0
        ("lrat", "3 0 1 0 2 0\n"),  # three 0s
        ("lrat", "0 0 1 2 0\n"),  # zero clause ID
        ("lrat", "-3 0 1 2 0\n"),  # negative clause ID
        ("lrat", "3 d -1 0\n4 0 1 2 0\n"),  # negative deletion ID
        ("lrat", "3 d 1 0 2 0\n4 0 1 2 0\n"),  # internal 0 in deletion
        ("lrat", "3 0 1 2 0\n4 bad\n"),  # trailing malformed line after 0
    ],
)
def test_malformed_proof_syntax_rejected(fmt: str, bad_proof: str) -> None:
    cnf = "p cnf 1 2\n1 0\n-1 0\n"
    res = verify_unsat_proof(cnf, bad_proof, fmt=fmt)
    assert res["verified"] is False
    assert res["status"] == "REJECTED"
    assert res["reason"]


def test_invalid_types_encoding_and_format_fail_closed() -> None:
    cnf = "p cnf 1 2\n1 0\n-1 0\n"
    for bad in (None, 123, ["1 0"], b"\xff\xfe"):
        r1 = verify_rup(bad, "0\n")  # type: ignore[arg-type]
        r2 = verify_rup(cnf, bad)  # type: ignore[arg-type]
        assert r1["verified"] is False and r1["reason"]
        assert r2["verified"] is False and r2["reason"]
    for bad_fmt in ("drat", "", None, object()):
        r = verify_unsat_proof(cnf, "0\n", fmt=bad_fmt)  # type: ignore[arg-type]
        assert r["verified"] is False and r["status"] == "REJECTED" and r["reason"]


# --- 7. Standalone Auditor, CLI & Isolated Portable 64 KiB Zipapp Integration ---


def test_standalone_bundle_auditor_and_receipt_digests() -> None:
    nv, cls = _php(3, 2)
    cnf = _cnf_str(nv, cls)
    rup_p, lrat_p = _prove_unsat(nv, cls)

    b_rup = verify_bundle_standalone({"kind": "rup_proof", "cnf": cnf, "proof": rup_p})
    b_lrat = verify_bundle_standalone({"kind": "lrat_proof", "cnf": cnf, "proof": lrat_p})
    b_auto = verify_bundle_standalone({"kind": "unsat_proof", "cnf": cnf, "proof": lrat_p})
    assert b_rup["status"] == "VERIFIED" and b_rup["verified"] is True
    assert b_lrat["status"] == "VERIFIED" and b_lrat["verified"] is True
    assert b_auto["status"] == "VERIFIED" and b_auto["format"] == "lrat"
    assert b_lrat["receipt_digest"] == b_auto["receipt_digest"]

    # Missing fields or tampered proof fail closed.
    assert verify_bundle_standalone({"kind": "rup_proof"})["status"] == "REJECTED"
    assert (
        verify_bundle_standalone({"kind": "rup_proof", "cnf": cnf, "proof": "0\n"})["status"]
        == "REJECTED"
    )


def test_cli_and_isolated_64kib_zipapp_verify_proof(tmp_path: Path) -> None:
    nv, cls = _php(4, 3)
    cnf_file = tmp_path / "php43.cnf"
    rup_file = tmp_path / "php43.rup"
    lrat_file = tmp_path / "php43.lrat"
    bad_file = tmp_path / "tampered.rup"
    rup_p, lrat_p = _prove_unsat(nv, cls)
    cnf_file.write_text(_cnf_str(nv, cls), encoding="utf-8")
    rup_file.write_text(rup_p, encoding="utf-8")
    lrat_file.write_text(lrat_p, encoding="utf-8")
    bad_file.write_text("0\n", encoding="utf-8")

    # 1. Build portable monolithic 64 KiB seed and execute completely isolated (`python -I`).
    seed_blob, _, _ = build(ROOT)
    seed_path = tmp_path / "VL64.pyz"
    seed_path.write_bytes(seed_blob)

    for proof_file, expected_fmt in ((rup_file, "rup"), (lrat_file, "lrat")):
        run = subprocess.run(
            [
                sys.executable,
                "-I",
                str(seed_path),
                "verify-proof",
                "--cnf",
                str(cnf_file),
                "--proof",
                str(proof_file),
            ],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=25,
            check=False,
        )
        assert run.returncode == 0, run.stderr
        rec = json.loads(run.stdout)
        assert rec["verified"] is True
        assert rec["status"] == "VERIFIED"
        assert rec["format"] == expected_fmt

    # 2. Tampered proof must exit nonzero with REJECTED receipt from isolated 64 KiB seed.
    bad_run = subprocess.run(
        [
            sys.executable,
            "-I",
            str(seed_path),
            "verify-proof",
            "--cnf",
            str(cnf_file),
            "--proof",
            str(bad_file),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=25,
        check=False,
    )
    assert bad_run.returncode == 1
    bad_rec = json.loads(bad_run.stdout)
    assert bad_rec["verified"] is False
    assert bad_rec["status"] == "REJECTED"

    # 3. Missing file must fail closed cleanly with exit code 1.
    miss_run = subprocess.run(
        [
            sys.executable,
            "-I",
            str(seed_path),
            "verify-proof",
            "--cnf",
            str(tmp_path / "missing.cnf"),
            "--proof",
            str(rup_file),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=25,
        check=False,
    )
    assert miss_run.returncode == 1
    assert json.loads(miss_run.stdout)["status"] == "REJECTED"

    # 4. Canonical `python -m vld64 verify-proof` and legacy `python -m vld verify-proof` work.
    for mod in ("vld64", "vld"):
        mod_run = subprocess.run(
            [
                sys.executable,
                "-m",
                mod,
                "verify-proof",
                "--cnf",
                str(cnf_file),
                "--proof",
                str(lrat_file),
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=25,
            check=False,
        )
        assert mod_run.returncode == 0, mod_run.stderr
        assert json.loads(mod_run.stdout)["verified"] is True
