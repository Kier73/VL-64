"""Algebraic Linear Operators, Neural Codecs & Precision Verifiers (uVLD-64)."""
from __future__ import annotations
import math
from fractions import Fraction
from typing import Any, Dict, List, Optional, Sequence, Tuple

class StructuralLinearOperator:
    """Evaluates W x = (W_bilinear + W_orbit + U V^T + Δ) x in O(M + N + M P + R(M+N) + |supp(Δ)|)."""
    def __init__(self, rows: int, cols: int, alpha: float = 0.0, beta: float = 0.0,
                 gamma: float = 0.0, delta: float = 0.0, orbit: Optional[Sequence[float]] = None,
                 stride: int = 1, U: Optional[Sequence[Sequence[float]]] = None,
                 V: Optional[Sequence[Sequence[float]]] = None,
                 sparse_delta: Optional[Dict[Tuple[int, int], float]] = None):
        self.rows, self.cols = rows, cols
        self.alpha, self.beta, self.gamma, self.delta = alpha, beta, gamma, delta
        self.orbit = list(orbit) if orbit else []
        self.period = len(self.orbit)
        self.stride = stride
        self.U = [list(r) for r in U] if U else []
        self.V = [list(r) for r in V] if V else []
        self.rank = len(self.U[0]) if self.U else 0
        self.sparse_delta = sparse_delta or {}

    def matvec(self, x: Sequence[float]) -> List[float]:
        if len(x) != self.cols: raise ValueError("Dimension mismatch")
        s0 = sum(x)
        s1 = sum(j * xj for j, xj in enumerate(x))
        folded = [0.0] * self.period
        if self.period > 0:
            for j, xj in enumerate(x): folded[j % self.period] += xj
        # Low-rank inner products: z_r = V_{:,r}^T x
        z_rank = [0.0] * self.rank
        for r in range(self.rank):
            z_rank[r] = sum(self.V[j][r] * x[j] for j in range(self.cols))
        out = [0.0] * self.rows
        for i in range(self.rows):
            acc = (self.alpha + self.beta * i) * s0 + (self.gamma + self.delta * i) * s1
            if self.period > 0:
                shift = (self.stride * i) % self.period
                for q in range(self.period):
                    idx = (q - shift) % self.period
                    acc += self.orbit[idx] * folded[q]
            if self.rank > 0:
                acc += sum(self.U[i][r] * z_rank[r] for r in range(self.rank))
            out[i] = acc
        for (r, c), val in self.sparse_delta.items():
            if 0 <= r < self.rows and 0 <= c < self.cols:
                out[r] += val * x[c]
        return out

def dequant_e4m3_byte(u: int) -> float:
    if u in (0x7F, 0xFF): return float('nan')
    s = -1.0 if (u & 0x80) else 1.0
    e = (u >> 3) & 0x0F
    m = u & 0x07
    if e == 0: return s * (2.0 ** -6) * (m / 8.0)
    return s * (2.0 ** (e - 7)) * (1.0 + m / 8.0)

def dequant_ue8m0_byte(u: int) -> float:
    if u == 0xFF: return float('nan')
    return 2.0 ** (u - 127)

def dequant_mxfp4_nibble(nib: int) -> float:
    s = -1.0 if (nib & 0x08) else 1.0
    e = (nib >> 1) & 0x03
    m = nib & 0x01
    if e == 0: return s * 0.5 * (m / 2.0)
    return s * (2.0 ** (e - 1)) * (1.0 + m / 2.0)

def dequant_block_fp8(q_bytes: bytes, scale_bytes: bytes, rows: int, cols: int,
                      block_r: int = 32, block_c: int = 32) -> List[List[float]]:
    out = [[0.0] * cols for _ in range(rows)]
    scale_cols = (cols + block_c - 1) // block_c
    for r in range(rows):
        br = r // block_r
        for c in range(cols):
            scale = dequant_ue8m0_byte(scale_bytes[br * scale_cols + c // block_c])
            out[r][c] = dequant_e4m3_byte(q_bytes[r * cols + c]) * scale
    return out

def sinkhorn_birkhoff_substochastic(matrix: Sequence[Sequence[float]], iterations: int = 20,
                                    eps: float = 1e-6) -> List[List[float]]:
    M = len(matrix); N = len(matrix[0])
    C = [[math.exp(val) + eps for val in row] for row in matrix]
    for _ in range(iterations):
        for i in range(M):
            row_sum = sum(C[i]) + eps
            for j in range(N): C[i][j] /= row_sum
        for j in range(N):
            col_sum = sum(C[i][j] for i in range(M)) + eps
            for i in range(M): C[i][j] /= col_sum
    return C

def rms_norm(x: Sequence[float], weight: Sequence[float], eps: float = 1e-6) -> List[float]:
    """Row-wise FP32 RMSNorm."""
    d = len(x)
    mean_sq = sum(xi * xi for xi in x) / d
    scale = 1.0 / math.sqrt(mean_sq + eps)
    return [xi * scale * wi for xi, wi in zip(x, weight)]

class FlashStreamState:
    def __init__(self, m: float = -float('inf'), l: float = 0.0, O: Optional[Sequence[float]] = None):
        self.m = m; self.l = l
        self.O = list(O) if O else []

    def combine(self, other: FlashStreamState) -> FlashStreamState:
        if self.l == 0.0: return other
        if other.l == 0.0: return self
        m_ab = max(self.m, other.m)
        alpha = math.exp(self.m - m_ab)
        beta = math.exp(other.m - m_ab)
        l_ab = alpha * self.l + beta * other.l
        d = max(len(self.O), len(other.O))
        O_ab = [alpha * self.O[i] + beta * other.O[i] for i in range(d)]
        return FlashStreamState(m_ab, l_ab, O_ab)

    def normalize(self) -> List[float]:
        if self.l <= 0.0: return [0.0] * len(self.O)
        return [oi / self.l for oi in self.O]

def linear_cka_consensus(trajectories_A: Sequence[Sequence[float]],
                         trajectories_B: Sequence[Sequence[float]]) -> Tuple[float, bool]:
    M = len(trajectories_A)
    if M != len(trajectories_B) or M < 2: return 0.0, False
    GA = [[sum(trajectories_A[i][k] * trajectories_A[j][k] for k in range(len(trajectories_A[0])))
           for j in range(M)] for i in range(M)]
    GB = [[sum(trajectories_B[i][k] * trajectories_B[j][k] for k in range(len(trajectories_B[0])))
           for j in range(M)] for i in range(M)]
    def double_center(G: List[List[float]]) -> List[List[float]]:
        row_means = [sum(row)/M for row in G]
        col_means = [sum(G[i][j] for i in range(M))/M for j in range(M)]
        total_mean = sum(row_means)/M
        return [[G[i][j] - row_means[i] - col_means[j] + total_mean for j in range(M)] for i in range(M)]
    HGAH = double_center(GA); HGBH = double_center(GB)
    frob_dot = sum(HGAH[i][j] * HGBH[i][j] for i in range(M) for j in range(M))
    normA = math.sqrt(sum(HGAH[i][j]**2 for i in range(M) for j in range(M)))
    normB = math.sqrt(sum(HGBH[i][j]**2 for i in range(M) for j in range(M)))
    if normA == 0.0 or normB == 0.0: return 0.0, False
    cka = frob_dot / (normA * normB)
    return cka, cka >= 0.85

class PrecisionCertificate:
    @staticmethod
    def verify_margin_invariance(logits: Sequence[float], head_weights: Sequence[Sequence[float]],
                                 terminal_error_radius: Fraction, head_rounding_eps: Fraction,
                                 claimed_verdict: bool) -> bool:
        v_top = max(range(len(logits)), key=lambda i: logits[i])
        z_top = Fraction(logits[v_top])
        w_top = head_weights[v_top]
        for v in range(len(logits)):
            if v == v_top: continue
            margin = z_top - Fraction(logits[v])
            diff_norm_sq = sum((w_top[k] - head_weights[v][k])**2 for k in range(len(w_top)))
            diff_l2 = Fraction(math.isqrt(int(diff_norm_sq * 10**12)) + 1, 10**6)
            if margin <= 2 * diff_l2 * terminal_error_radius + 2 * head_rounding_eps:
                return False if claimed_verdict else True
        return True if claimed_verdict else False

def compile_polyhedral_hinge_1d(pieces: Sequence[Tuple[Fraction, Fraction, Fraction]]) -> Dict[str, Any]:
    c0 = pieces[0][2]
    hidden_ridges = []
    prev_slope = pieces[0][1]
    for x_b, slope, _ in pieces[1:]:
        hidden_ridges.append({"slope": slope - prev_slope, "x_break": x_b})
        prev_slope = slope
    return {"c0": c0, "ridges": hidden_ridges}

def eval_polyhedral_hinge_1d(hinge: Dict[str, Any], x: Fraction) -> Fraction:
    res = hinge["c0"]
    for r in hinge["ridges"]:
        diff = x - r["x_break"]
        if diff > 0: res += r["slope"] * diff
    return res

class LoRAMorphism:
    def __init__(self, alpha: float, r: int, A: Sequence[Sequence[float]], B: Sequence[Sequence[float]]):
        self.alpha, self.r = alpha, r
        self.A = [list(row) for row in A]
        self.B = [list(row) for row in B]

    def contract(self, x: Sequence[float]) -> List[float]:
        scale = self.alpha / self.r
        z = [sum(self.B[j][k] * x[j] for j in range(len(x))) for k in range(self.r)]
        return [sum(self.A[i][k] * z[k] for k in range(self.r)) * scale for i in range(len(self.A))]
