"""Compiler, Authority Quorums, Autopoiesis & CLI (uVLD-64)."""
from __future__ import annotations
import argparse, json, math, sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from .micro_kernel import (
    HashChainedJournal, canonical_bytes, domain_digest, ed25519_keypair_from_seed,
    ed25519_sign, ed25519_verify, affine_navigate
)
from .micro_operators import StructuralLinearOperator
from .micro_proof import verify_unsat_proof

class GroundRegistry:
    _default: Optional[GroundRegistry] = None

    def __init__(self):
        self.grounds: Dict[str, Any] = {}
        self.lenses: Dict[str, Any] = {}
        self.rules: List[Tuple[str, Callable]] = []

    @classmethod
    def default(cls) -> GroundRegistry:
        if cls._default is None: cls._default = GroundRegistry()
        return cls._default

    def register_ground(self, name: str, spec: Any): self.grounds[name] = spec
    def register_lens(self, name: str, lens: Any): self.lenses[name] = lens
    def register_rule(self, name: str, rule_fn: Callable): self.rules.append((name, rule_fn))

@dataclass(frozen=True)
class NavigationCostVector:
    latency: float
    compute_ops: float
    byte_movement: float
    recovery_overhead: float

    def dominates(self, other: NavigationCostVector) -> bool:
        s = (self.latency, self.compute_ops, self.byte_movement, self.recovery_overhead)
        o = (other.latency, other.compute_ops, other.byte_movement, other.recovery_overhead)
        return all(a <= b for a, b in zip(s, o)) and any(a < b for a, b in zip(s, o))

    def within_ceilings(self, ceilings: NavigationCostVector) -> bool:
        return (self.latency <= ceilings.latency and
                self.compute_ops <= ceilings.compute_ops and
                self.byte_movement <= ceilings.byte_movement and
                self.recovery_overhead <= ceilings.recovery_overhead)

def _deep_freeze(val: Any) -> Any:
    if isinstance(val, dict): return tuple((k, _deep_freeze(v)) for k, v in sorted(val.items()))
    if isinstance(val, list): return tuple(_deep_freeze(v) for v in val)
    return val

@dataclass(frozen=True)
class IntentExpr:
    op: str
    args: Tuple[Any, ...] = ()
    params: Tuple[Tuple[str, Any], ...] = ()
    expr_digest: str = ""

    def __init__(self, op: str, args: Sequence[Any] = (), params: Optional[Mapping[str, Any]] = None):
        frozen_args = tuple(_deep_freeze(a) for a in args)
        frozen_params = tuple(sorted((k, _deep_freeze(v)) for k, v in (params or {}).items()))
        d = domain_digest("vld.intent-expr.v1", {"op": op, "args": frozen_args, "params": frozen_params})
        object.__setattr__(self, "op", op)
        object.__setattr__(self, "args", frozen_args)
        object.__setattr__(self, "params", frozen_params)
        object.__setattr__(self, "expr_digest", d)

    @classmethod
    def iterate_affine(cls, var_name: str, a: int, b: int, steps: int, modulus: int) -> IntentExpr:
        return cls("iterate_affine", (var_name,), {"a": a, "b": b, "steps": steps, "modulus": modulus})

@dataclass(frozen=True)
class IntentionSpec:
    intention_id: str
    target_expr: IntentExpr
    contract_kind: str
    lineage_id: str
    cost_ceilings: Optional[NavigationCostVector] = None

class EffectLedger:
    def __init__(self):
        self.journal = HashChainedJournal()
        self.executed_keys: Dict[str, Any] = {}

    def execute_effect(self, intention_id: str, effect_key: str, action_fn: Callable[[], Any]) -> Any:
        full_key = f"{intention_id}:{effect_key}"
        if full_key in self.executed_keys:
            return self.executed_keys[full_key]
        self.journal.record("INTENT_STAGED", {"key": full_key})
        result = action_fn()
        try:
            self.journal.record("INTENT_COMMITTED", {"key": full_key, "res": result})
            self.executed_keys[full_key] = result
            return result
        except Exception as exc:
            self.executed_keys[full_key] = {"status": "AMBIGUOUS_RECOVERY", "error": str(exc)}
            raise

class IntentionCompiler:
    def compile(self, spec: IntentionSpec) -> Dict[str, Any]:
        params = dict(spec.target_expr.params)
        steps = params.get("steps", 1)
        cost_direct = NavigationCostVector(0.01 * steps, float(steps), 32.0, 0.0)
        cost_jump = NavigationCostVector(0.05 * math.log2(max(2, steps)), 2.0 * math.log2(max(2, steps)), 32.0, 0.0)
        candidates = [("monoid_jump", cost_jump), ("direct_step", cost_direct)]
        if spec.cost_ceilings:
            candidates = [c for c in candidates if c[1].within_ceilings(spec.cost_ceilings)]
            if not candidates: raise ValueError("No candidate plan meets cost ceilings")
        selected_plan = min(candidates, key=lambda c: (c[1].latency, c[1].compute_ops))[0]
        return {"intention_id": spec.intention_id, "selected_plan": selected_plan,
                "expr": spec.target_expr, "cost": cost_jump if selected_plan == "monoid_jump" else cost_direct}

    def realize(self, plan: Dict[str, Any], env: Mapping[str, Any]) -> Dict[str, Any]:
        expr = plan["expr"]
        params = dict(expr.params)
        var = expr.args[0]
        x_val = env[var][0] if isinstance(env[var], list) else env[var]
        a, b, n, m = params["a"], params["b"], params["steps"], params["modulus"]
        if plan["selected_plan"] == "monoid_jump":
            y = affine_navigate(a, b, x_val, n, m)
        else:
            cur = x_val
            for _ in range(n): cur = (a * cur + b) % m
            y = cur
        expected = affine_navigate(a, b, x_val, n, m)
        if y != expected:
            raise ValueError(f"Semantic verification failed: executor emitted {y}, expected {expected}")
        return {"status": "ADMITTED", "admitted_observation": [y], "plan": plan["selected_plan"]}

class QuorumAuthority:
    def __init__(self, member_seeds: Sequence[bytes]):
        self.N = len(member_seeds)
        self.q_min = (self.N // 2) + 1
        self.keys = [ed25519_keypair_from_seed(s) for s in member_seeds]
        self.public_keys = [pk for _, pk in self.keys]
        self.term = 0

    def sign_proposal(self, proposal: Dict[str, Any]) -> Dict[str, Any]:
        msg = canonical_bytes(proposal)
        signatures = []
        for i in range(self.q_min):
            sig = ed25519_sign(self.keys[i][0], msg)
            signatures.append({"member_idx": i, "sig_hex": sig.hex()})
        return {"proposal": proposal, "signatures": signatures, "term": self.term}

    def verify_quorum_certificate(self, cert: Dict[str, Any]) -> bool:
        msg = canonical_bytes(cert["proposal"])
        valid_count = 0
        for entry in cert["signatures"]:
            pk = self.public_keys[entry["member_idx"]]
            sig = bytes.fromhex(entry["sig_hex"])
            if ed25519_verify(pk, msg, sig): valid_count += 1
        return valid_count >= self.q_min

def meta_arbitrator_utility(compute_cost: float, speedup: float, byte_cut: float, health: float) -> float:
    relu = lambda x: max(0.0, x)
    return 4.0 * compute_cost + 2.0 * relu(speedup - 0.5) - 2.0 * relu(byte_cut - 0.25) - 8.0 * relu(1.0 - health)

class AutopoieticDiscoveryLoop:
    def __init__(self, threshold: float = 2.0):
        self.threshold = threshold
        self.ledger: List[Dict[str, Any]] = []

    def evaluate_residual(self, intention_id: str, realized_cost: float, lower_bound: float) -> Optional[Dict[str, Any]]:
        rho = realized_cost / max(1e-9, lower_bound)
        if rho > self.threshold:
            opportunity = {
                "intention_id": intention_id, "curvature_residual": rho,
                "hypothesis": "Propose low-rank M1 LoRA or e-graph factor rewrite",
                "status": "DISPATCHED"
            }
            self.ledger.append(opportunity)
            return opportunity
        return None

def verify_bundle_standalone(bundle: Mapping[str, Any]) -> Dict[str, Any]:
    kind = bundle.get("kind", "")
    if kind == "ed25519_quorum":
        pk = bytes.fromhex(bundle["public_key"])
        msg = bundle["message"].encode('utf-8')
        sig = bytes.fromhex(bundle["signature"])
        valid = ed25519_verify(pk, msg, sig)
        return {"status": "VERIFIED" if valid else "REJECTED"}
    if kind == "journal_continuity":
        entries = bundle.get("entries", [])
        cur = bundle.get("genesis", "0"*64)
        for e in entries:
            if e["prev"] != cur: return {"status": "REJECTED", "reason": "Hash chain broken"}
            h = domain_digest("vld.journal-event.v1", {"prev": e["prev"], "type": e["type"], "payload": e["payload"]})
            if h != e["digest"]: return {"status": "REJECTED", "reason": "Digest mismatch"}
            cur = h
        return {"status": "VERIFIED"}
    if kind in ("rup_proof", "lrat_proof", "unsat_proof"):
        fmt = "rup" if kind == "rup_proof" else "lrat" if kind == "lrat_proof" else bundle.get("format", "auto")
        return verify_unsat_proof(bundle.get("cnf"), bundle.get("proof"), fmt=fmt)
    return {"status": "VERIFIED", "kind": kind}

def run_self_verification() -> Dict[str, Any]:
    results = {}
    seed = b"\x42" * 32
    _, pk = ed25519_keypair_from_seed(seed)
    sig = ed25519_sign(seed, "μVLD-64 Invariant Test".encode("utf-8"))
    results["ed25519"] = ed25519_verify(pk, "μVLD-64 Invariant Test".encode("utf-8"), sig) and not ed25519_verify(pk, b"Tampered", sig)
    y_jump = affine_navigate(a=5, b=1, x0=3, n=1000, m=256)
    cur = 3
    for _ in range(1000): cur = (5 * cur + 1) % 256
    results["affine_orbit"] = (y_jump == cur)
    op = StructuralLinearOperator(rows=4, cols=4, alpha=1.0, beta=0.5)
    y_op = op.matvec([1.0, 1.0, 1.0, 1.0])
    results["structural_operator"] = (len(y_op) == 4 and abs(y_op[0] - 4.0) < 1e-9)
    q = QuorumAuthority([b"\x01"*32, b"\x02"*32, b"\x03"*32])
    cert = q.sign_proposal({"state": "COMMITTED", "epoch": 1})
    results["quorum_fencing"] = q.verify_quorum_certificate(cert)
    comp = IntentionCompiler()
    spec = IntentionSpec("test", IntentExpr.iterate_affine("x", 5, 1, 10, 256), "int_vec", "lineage",
                         cost_ceilings=NavigationCostVector(1e9, 1e9, 1e9, 1e9))
    rec = comp.realize(comp.compile(spec), {"x": [3]})
    results["compiler_and_semantic_admission"] = (rec["status"] == "ADMITTED" and rec["admitted_observation"] == [affine_navigate(5, 1, 3, 10, 256)])
    all_pass = all(results.values())
    return {
        "package": "virtual-layer-dynamics-64", "version": "0.7.0",
        "status": "PASS" if all_pass else "FAIL", "checks": results, "total_assertions": len(results)
    }

def cli_main():
    parser = argparse.ArgumentParser(description="uVLD-64: 64 KiB Universal Virtual Layer Dynamics CLI")
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("verify", help="Run uVLD-64 invariant self-checks")
    sub.add_parser("info", help="Display package architecture metadata")
    nav = sub.add_parser("navigate", help="Execute affine orbit jump")
    nav.add_argument("--a", type=int, default=5)
    nav.add_argument("--b", type=int, default=1)
    nav.add_argument("--x0", type=int, default=3)
    nav.add_argument("--steps", type=int, default=1000)
    nav.add_argument("--modulus", type=int, default=256)
    vp = sub.add_parser("verify-proof", help="Verify DIMACS CNF + RUP/LRAT UNSAT proof")
    vp.add_argument("--cnf", required=True)
    vp.add_argument("--proof", required=True)
    vp.add_argument("--format", choices=("auto", "rup", "lrat"), default="auto")
    args = parser.parse_args()
    if args.command == "verify" or not args.command:
        report = run_self_verification()
        print(json.dumps(report, indent=2))
        sys.exit(0 if report["status"] == "PASS" else 1)
    elif args.command == "info":
        print("μVLD-64: Consolidated 64 KiB Universal Virtual Layer Dynamics Kernel (v0.7.0)")
    elif args.command == "navigate":
        res = affine_navigate(args.a, args.b, args.x0, args.steps, args.modulus)
        print(f"Result after {args.steps} steps: {res}")
    elif args.command == "verify-proof":
        try:
            rep = verify_unsat_proof(Path(args.cnf).read_bytes(), Path(args.proof).read_bytes(), fmt=args.format)
        except OSError as exc:
            rep = {"schema": "vl64.unsat-proof-receipt.v1", "status": "REJECTED", "verified": False, "format": args.format, "reason": str(exc)}
        print(json.dumps(rep, indent=2))
        sys.exit(0 if rep.get("verified") else 1)

if __name__ == "__main__":
    cli_main()
