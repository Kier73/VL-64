"""Universal Mathematical Micro-Kernel (uVLD-64)."""
from __future__ import annotations
import hashlib, json, math
from fractions import Fraction
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

def canonical_bytes(val: Any) -> bytes:
    """Canonical UTF-8 JSON representation with strict key sorting."""
    return json.dumps(val, sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False).encode('utf-8')

def domain_digest(domain: str, payload: Any) -> str:
    """Domain-separated SHA-256: H_dom(x) = SHA256(dom || 0x00 || canonical(x))."""
    b = canonical_bytes(payload) if not isinstance(payload, bytes) else payload
    return hashlib.sha256(domain.encode('utf-8') + b'\x00' + b).hexdigest()

_P = 2**255 - 19
_D = -121665 * pow(121666, _P - 2, _P) % _P
_I = pow(2, (_P - 1) // 4, _P)
_B = (pow(4, (_P - 1) // 4, _P) * 4 % _P, 4 * pow(5, _P - 2, _P) % _P, 1, 0)

def _recover_x(y: int, sign: int) -> int:
    u = (y * y - 1) % _P
    v = (_D * y * y + 1) % _P
    x = u * pow(v, 3, _P) * pow(u * pow(v, 7, _P), (_P - 5) // 8, _P) % _P
    if (v * x * x - u) % _P != 0:
        x = (x * _I) % _P
    if (v * x * x - u) % _P != 0:
        raise ValueError("Point not on curve")
    if (x & 1) != sign:
        x = _P - x
    return x

def ed_add(p1: Tuple[int, int, int, int], p2: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
    X1, Y1, Z1, T1 = p1; X2, Y2, Z2, T2 = p2
    A = (Y1 - X1) * (Y2 - X2) % _P
    B = (Y1 + X1) * (Y2 + X2) % _P
    C = (2 * T1 * T2 * _D) % _P
    D_ = (2 * Z1 * Z2) % _P
    E, F, G, H = (B - A) % _P, (D_ - C) % _P, (D_ + C) % _P, (B + A) % _P
    return ((E * F) % _P, (G * H) % _P, (F * G) % _P, (E * H) % _P)

def ed_mul(s: int, pt: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
    res = (0, 1, 1, 0)
    for b in bin(s)[2:][::-1]:
        if b == '1': res = ed_add(res, pt)
        pt = ed_add(pt, pt)
    return res

def ed_encode(pt: Tuple[int, int, int, int]) -> bytes:
    invz = pow(pt[2], _P - 2, _P)
    x = (pt[0] * invz) % _P; y = (pt[1] * invz) % _P
    return int(y | ((x & 1) << 255)).to_bytes(32, 'little')

def ed_decode(b: bytes) -> Tuple[int, int, int, int]:
    if len(b) != 32: raise ValueError("Invalid point length")
    v = int.from_bytes(b, 'little')
    y = v & ((1 << 255) - 1); sign = (v >> 255) & 1
    if y >= _P: raise ValueError("y out of range")
    x = _recover_x(y, sign)
    return (x, y, 1, (x * y) % _P)

_L = 2**252 + 27742317777372353535851937790883648493
_BASE_PT = (
    15112221349535400772501151409588531511454012693041857206046113283949847762202,
    46316835694926478169428394003475163141307993866256225615783033603165251855960,
    1,
    (15112221349535400772501151409588531511454012693041857206046113283949847762202 *
     46316835694926478169428394003475163141307993866256225615783033603165251855960) % _P
)

def ed25519_keypair_from_seed(seed: bytes) -> Tuple[bytes, bytes]:
    h = hashlib.sha512(seed).digest()
    a = int.from_bytes(h[:32], 'little')
    a &= (1 << 254) - 8; a |= (1 << 254)
    return seed, ed_encode(ed_mul(a, _BASE_PT))

def ed25519_sign(seed: bytes, msg: bytes) -> bytes:
    h = hashlib.sha512(seed).digest()
    a = int.from_bytes(h[:32], 'little'); a &= (1 << 254) - 8; a |= (1 << 254)
    A_bytes = ed_encode(ed_mul(a, _BASE_PT))
    r = int.from_bytes(hashlib.sha512(h[32:] + msg).digest(), 'little') % _L
    R_bytes = ed_encode(ed_mul(r, _BASE_PT))
    k = int.from_bytes(hashlib.sha512(R_bytes + A_bytes + msg).digest(), 'little') % _L
    s = (r + k * a) % _L
    return R_bytes + s.to_bytes(32, 'little')

def ed25519_verify(pk_bytes: bytes, msg: bytes, sig: bytes) -> bool:
    if len(sig) != 64 or len(pk_bytes) != 32: return False
    try:
        A = ed_decode(pk_bytes); R = ed_decode(sig[:32])
    except Exception: return False
    s = int.from_bytes(sig[32:], 'little')
    if s >= _L: return False
    k = int.from_bytes(hashlib.sha512(sig[:32] + pk_bytes + msg).digest(), 'little') % _L
    P1 = ed_mul(s, _BASE_PT)
    P2 = ed_add(R, ed_mul(k, A))
    return (P1[0] * P2[2] - P2[0] * P1[2]) % _P == 0 and (P1[1] * P2[2] - P2[1] * P1[2]) % _P == 0

K3_FALSE, K3_INDETERMINATE, K3_TRUE = 0, 1, 2
def k3_and(a: int, b: int) -> int: return min(a, b)
def k3_or(a: int, b: int) -> int: return max(a, b)
def k3_not(a: int) -> int: return 2 - a

def classify_interval_guard(L: float, U: float, threshold: float) -> int:
    if U <= threshold: return K3_TRUE
    if L > threshold: return K3_FALSE
    return K3_INDETERMINATE

def myhill_nerode_quotient(states: Sequence[Any], actions: Sequence[Any], delta: Callable[[Any, Any], Any],
                           obs: Callable[[Any], Any]) -> Tuple[Dict[Any, int], float]:
    obs_map: Dict[Any, List[Any]] = {}
    for s in states:
        obs_map.setdefault(obs(s), []).append(s)
    blocks = list(obs_map.values())
    changed = True
    while changed:
        changed = False
        new_blocks: List[List[Any]] = []
        for B in blocks:
            if len(B) <= 1:
                new_blocks.append(B); continue
            split_map: Dict[Tuple[int, ...], List[Any]] = {}
            for s in B:
                sig = tuple(next(i for i, blk in enumerate(blocks) if delta(s, a) in blk) for a in actions)
                split_map.setdefault(sig, []).append(s)
            sub_splits = list(split_map.values())
            if len(sub_splits) > 1: changed = True
            new_blocks.extend(sub_splits)
        blocks = new_blocks
    state_to_block = {s: i for i, blk in enumerate(blocks) for s in blk}
    N = len(states)
    h_erasure = sum((len(blk)/N) * math.log2(len(blk)) for blk in blocks if len(blk) > 1) if N > 0 else 0.0
    return state_to_block, h_erasure

def monoid_power(base: Any, n: int, compose: Callable[[Any, Any], Any], identity: Any) -> Any:
    res = identity; cur = base
    while n > 0:
        if (n & 1) == 1: res = compose(res, cur)
        cur = compose(cur, cur); n >>= 1
    return res

def affine_compose(op2: Tuple[int, int, int], op1: Tuple[int, int, int]) -> Tuple[int, int, int]:
    a2, b2, m = op2; a1, b1, _ = op1
    return ((a2 * a1) % m, (a2 * b1 + b2) % m, m)

def affine_navigate(a: int, b: int, x0: int, n: int, m: int) -> int:
    an, bn, _ = monoid_power((a % m, b % m, m), n, affine_compose, (1, 0, m))
    res1 = (an * x0 + bn) % m
    def mat2_mul(M2: Tuple[int, int, int, int], M1: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
        return (((M2[0]*M1[0] + M2[1]*M1[2]) % m, (M2[0]*M1[1] + M2[1]*M1[3]) % m,
                 (M2[2]*M1[0] + M2[3]*M1[2]) % m, (M2[2]*M1[1] + M2[3]*M1[3]) % m))
    Mn = monoid_power((a % m, b % m, 0, 1), n, mat2_mul, (1, 0, 0, 1))
    res2 = (Mn[0] * x0 + Mn[1]) % m
    if res1 != res2: raise ValueError("Dual derivation discrepancy in affine orbit")
    return res1

def certify_modular_progression(trace: Sequence[int], declared_modulus: Optional[int] = None) -> Tuple[bool, Optional[Tuple[int, int]]]:
    N = len(trace)
    if N < 3: return False, None
    deltas = [trace[i+1] - trace[i] for i in range(N - 1)]
    wraps = [d for d in deltas if d < 0]
    if declared_modulus is not None:
        m = declared_modulus; delta = deltas[0] % m
        if all((trace[i] + delta) % m == trace[i+1] for i in range(N - 1)) and (N - 2 >= 1):
            return True, (delta, m)
    elif wraps and len(wraps) >= 1 and N >= 4:
        pos_deltas = [d for d in deltas if d > 0]
        if pos_deltas and all(d == pos_deltas[0] for d in pos_deltas):
            step = pos_deltas[0]; m = step - wraps[0]
            if m > 1 and all((trace[i] + step) % m == trace[i+1] for i in range(N - 1)):
                return True, (step, m)
    return False, None

class ExactFieldMatrix:
    def __init__(self, rows: int, cols: int, data: List[List[Union[Fraction, int]]], p: Optional[int] = None):
        self.rows, self.cols, self.p = rows, cols, p
        self.data = [[self._norm(val) for val in row] for row in data]

    def _norm(self, x: Union[Fraction, int]) -> Union[Fraction, int]:
        return (int(x) % self.p) if self.p else Fraction(x)

    def _inv(self, x: Union[Fraction, int]) -> Union[Fraction, int]:
        return pow(int(x), self.p - 2, self.p) if self.p else Fraction(1, x)

    def rref(self) -> Tuple[ExactFieldMatrix, List[int]]:
        A = [row[:] for row in self.data]; pivots = []; r = 0
        for c in range(self.cols):
            piv = next((i for i in range(r, self.rows) if A[i][c] != 0), None)
            if piv is None: continue
            A[r], A[piv] = A[piv], A[r]
            inv_p = self._inv(A[r][c])
            A[r] = [self._norm(val * inv_p) for val in A[r]]
            for i in range(self.rows):
                if i != r and A[i][c] != 0:
                    factor = A[i][c]
                    A[i] = [self._norm(A[i][k] - factor * A[r][k]) for k in range(self.cols)]
            pivots.append(c); r += 1
            if r == self.rows: break
        return ExactFieldMatrix(self.rows, self.cols, A, self.p), pivots

def solve_sheaf_cohomology(delta0: List[List[Union[Fraction, int]]], c_coboundary: List[Union[Fraction, int]],
                           p: Optional[int] = None) -> Tuple[bool, Union[List[Any], List[Any]]]:
    N1 = len(delta0); N0 = len(delta0[0]) if N1 > 0 else 0
    aug = [list(delta0[i]) + [Fraction(1 if i == j else 0) if p is None else (1 if i == j else 0) for j in range(N1)] + [c_coboundary[i]] for i in range(N1)]
    reduced, pivots = ExactFieldMatrix(N1, N0 + N1 + 1, aug, p=p).rref()
    for i in range(N1):
        row = reduced.data[i]
        if all(row[k] == 0 for k in range(N0)) and row[-1] != 0:
            return False, row[N0:N0 + N1]
    x_sol = [Fraction(0) if p is None else 0] * N0
    for r_idx, col in enumerate(pivots):
        if col < N0: x_sol[col] = reduced.data[r_idx][-1]
    return True, x_sol

def syndrome_decode_sparse_fault(Y_synd: List[List[int]], syndrome: List[int], p: int) -> List[int]:
    N = len(Y_synd[0]); M = len(Y_synd)
    if all(s % p == 0 for s in syndrome): return [0] * N
    for j in range(N):
        col = [Y_synd[i][j] % p for i in range(M)]
        for v in range(1, p):
            if all((col[i] * v) % p == syndrome[i] % p for i in range(M)):
                e = [0] * N; e[j] = v; return e
    return [0] * N

class HashChainedJournal:
    def __init__(self, genesis_digest: str = "0"*64):
        self.head = genesis_digest; self.entries: List[Dict[str, Any]] = []

    def record(self, event_type: str, payload: Any) -> str:
        entry = {"prev": self.head, "type": event_type, "payload": payload}
        h = domain_digest("vld.journal-event.v1", entry)
        entry["digest"] = h
        self.entries.append(entry); self.head = h
        return h

class ScopedVectorClock:
    def __init__(self, scheduler_id: str, epoch: int = 0):
        self.scheduler_id = scheduler_id; self.epoch = epoch; self.v: Dict[str, int] = {}

    def tick(self, process_id: str): self.v[process_id] = self.v.get(process_id, 0) + 1

    def compare(self, other: ScopedVectorClock) -> int:
        if self.scheduler_id != other.scheduler_id or self.epoch != other.epoch:
            raise ValueError("Cross-scheduler coordinate comparison requires bridge token (G13)")
        s_keys = set(self.v.keys()) | set(other.v.keys())
        ge = all(self.v.get(k, 0) >= other.v.get(k, 0) for k in s_keys)
        le = all(self.v.get(k, 0) <= other.v.get(k, 0) for k in s_keys)
        if ge and le: return 0
        if ge: return 1
        if le: return -1
        return 0

class EGraph:
    def __init__(self):
        self.parent: Dict[int, int] = {}; self.classes: Dict[int, List[int]] = {}
        self.memo: Dict[Tuple[str, Tuple[int, ...]], int] = {}; self.next_id = 0

    def find(self, u: int) -> int:
        path = []
        while u in self.parent: path.append(u); u = self.parent[u]
        for p in path: self.parent[p] = u
        return u

    def union(self, u: int, v: int) -> int:
        root_u, root_v = self.find(u), self.find(v)
        if root_u == root_v: return root_u
        self.parent[root_v] = root_u
        self.classes.setdefault(root_u, [root_u]).extend(self.classes.pop(root_v, [root_v]))
        return root_u

    def add(self, op: str, children: Sequence[int]) -> int:
        canon_children = tuple(self.find(c) for c in children)
        key = (op, canon_children)
        if key in self.memo: return self.find(self.memo[key])
        cid = self.next_id; self.next_id += 1
        self.classes[cid] = [cid]; self.memo[key] = cid
        return cid

    def saturate(self, rules: Sequence[Tuple[str, Callable[[Any], Optional[Tuple[str, Sequence[int]]]]]]):
        for _, rule_fn in rules:
            for key, cid in list(self.memo.items()):
                res = rule_fn(key)
                if res:
                    self.union(cid, self.add(*res))
