"""exp438: dual numbers / hyperdual / reverse AD vs finite differences."""
import math, os
SCALE = float(os.environ.get("SCALE", "1"))

class Dual:
    __slots__ = ("v", "d")
    def __init__(self, v, d=0.0): self.v, self.d = v, d
    def __add__(self, o): o = o if isinstance(o, Dual) else Dual(o); return Dual(self.v + o.v, self.d + o.d)
    __radd__ = __add__
    def __mul__(self, o): o = o if isinstance(o, Dual) else Dual(o); return Dual(self.v * o.v, self.d * o.v + self.v * o.d)
    __rmul__ = __mul__
    def __neg__(self): return Dual(-self.v, -self.d)
    def __sub__(self, o): return self + (-o if isinstance(o, Dual) else Dual(-o))
    def __rsub__(self, o): return Dual(o) + (-self)
    def __abs__(self):
        s = 1.0 if self.v > 0 else (-1.0 if self.v < 0 else 0.0)
        return Dual(abs(self.v), s * self.d)

def dsin(x): return Dual(math.sin(x.v), math.cos(x.v) * x.d)
def dexp(x): e = math.exp(x.v); return Dual(e, e * x.d)

class Hyper:
    __slots__ = ("v", "d1", "d2")
    def __init__(self, v, d1=0.0, d2=0.0): self.v, self.d1, self.d2 = v, d1, d2
    def __add__(self, o): o = o if isinstance(o, Hyper) else Hyper(o); return Hyper(self.v+o.v, self.d1+o.d1, self.d2+o.d2)
    __radd__ = __add__
    def __mul__(self, o):
        o = o if isinstance(o, Hyper) else Hyper(o)
        return Hyper(self.v*o.v, self.d1*o.v+self.v*o.d1, self.d2*o.v+2*self.d1*o.d1+self.v*o.d2)
    __rmul__ = __mul__
def hsin(x): return Hyper(math.sin(x.v), math.cos(x.v)*x.d1, -math.sin(x.v)*x.d1**2 + math.cos(x.v)*x.d2)
def hexp(x):
    e = math.exp(x.v); return Hyper(e, e*x.d1, e*(x.d1**2 + x.d2))

# reverse tape: nodes (op, parents, local grads)
class Var:
    tape = []
    __slots__ = ("v", "idx")
    def __init__(self, v, idx=None):
        self.v = v
        self.idx = len(Var.tape) if idx is None else idx
        if idx is None: Var.tape.append(([], []))
    def _bin(self, o, val, ga, gb):
        o = o if isinstance(o, Var) else Var(o)
        out = Var.__new__(Var); out.v = val; out.idx = len(Var.tape)
        Var.tape.append(([self.idx, o.idx], [ga, gb])); return out
    def __add__(self, o): o = o if isinstance(o, Var) else Var(o); return self._bin(o, self.v+o.v, 1.0, 1.0)
    __radd__ = __add__
    def __mul__(self, o): o = o if isinstance(o, Var) else Var(o); return self._bin(o, self.v*o.v, o.v, self.v)
    __rmul__ = __mul__
def vsin(x):
    out = Var.__new__(Var); out.v = math.sin(x.v); out.idx = len(Var.tape)
    Var.tape.append(([x.idx], [math.cos(x.v)])); return out
def vexp(x):
    out = Var.__new__(Var); out.v = math.exp(x.v); out.idx = len(Var.tape)
    Var.tape.append(([x.idx], [out.v])); return out

def reverse_grad(xs):
    Var.tape = []
    vs = [Var(x) for x in xs]
    total = None
    for v in vs:
        term = vexp(vsin(v)) * v
        total = term if total is None else total + term
    nodes = len(Var.tape)
    adj = [0.0] * nodes; adj[total.idx] = 1.0
    for i in range(nodes - 1, -1, -1):
        parents, grads = Var.tape[i]
        for p, g in zip(parents, grads): adj[p] += adj[i] * g
    return total.v, [adj[v.idx] for v in vs], nodes

def main():
    x = 1.0; f = lambda t: math.exp(math.sin(t))
    true1 = f(x) * math.cos(x)
    dual = dexp(dsin(Dual(x, 1.0)))
    print(f"Q1 dual_deriv={dual.d:.17g} err={abs(dual.d-true1):.3g}")
    best = min(abs((f(x+h)-f(x-h))/(2*h) - true1) for h in [10**(-k/2) for k in range(2, 25)])
    print(f"Q1 central_best_err={best:.3g}")
    # Q2 hyperdual second derivative: f'' = f*(cos^2 - sin)
    true2 = f(x) * (math.cos(x)**2 - math.sin(x))
    hy = hexp(hsin(Hyper(x, 1.0, 0.0)))
    best2 = min(abs((f(x+h)-2*f(x)+f(x-h))/h**2 - true2) for h in [10**(-k/2) for k in range(2, 25)])
    print(f"Q2 hyper_d2={hy.d2:.17g} err={abs(hy.d2-true2):.3g} fd2_best_err={best2:.3g}")
    # Q3 gradient cost d=100
    d = 100 if SCALE >= 1 else 20
    xs = [0.01 * (i + 1) for i in range(d)]
    val, grad, nodes = reverse_grad(xs)
    # forward: d passes, each pass evaluates sum with duals (count dual ops ~ d per pass)
    fwd_passes = d; fwd_dual_ops = d * d  # each pass touches all d terms
    true_grad = [math.exp(math.sin(t)) * (math.cos(t) * t + 1) for t in xs]
    print(f"Q3 d={d} reverse_nodes={nodes} reverse_grad_err={max(abs(a-b) for a,b in zip(grad,true_grad)):.3g} "
          f"forward_passes={fwd_passes} forward_dual_term_ops={fwd_dual_ops} central_fd_evals={2*d}")
    # Q4 kink / branch
    print(f"Q4 abs_dual_at0={abs(Dual(0.0,1.0)).d} branch_deriv_at0={(Dual(0.0,1.0)*2).d if not (0.0>0) else 1.0}")
    # Q5 deterministic noise
    g = lambda t: math.exp(math.sin(t)) + 1e-8 * math.sin(1e6 * t)
    dual_noise = dexp(dsin(Dual(x, 1.0))).d + 1e-8 * 1e6 * math.cos(1e6 * x)
    fd_h = (g(x + 1e-3) - g(x - 1e-3)) / 2e-3
    print(f"Q5 dual_noise_diff_vs_smooth={dual_noise-true1:.4g} fd_h1e-3_diff={fd_h-true1:.4g}")
    # Q6 Hessian d=20 via forward-over-reverse modelled as d reverse passes; FD evals ~2d^2
    d6 = 20
    xs6 = [0.05 * (i + 1) for i in range(d6)]
    # exact Hessian is diagonal here: d2/dx_i^2 exp(sin x_i) x_i
    hdiag = []
    for t in xs6:
        hy = hexp(hsin(Hyper(t, 1.0, 0.0))) * Hyper(t, 1.0, 0.0)
        hdiag.append(hy.d2)
    true_h = [math.exp(math.sin(t)) * (t * (math.cos(t)**2 - math.sin(t)) + 2 * math.cos(t)) for t in xs6]
    print(f"Q6 d={d6} hess_diag_err={max(abs(a-b) for a,b in zip(hdiag,true_h)):.3g} "
          f"fwd_over_rev_passes={d6} fd_hess_evals~{2*d6*d6}")
    # Q7 iterated map
    n = 100; xd = Dual(0.3, 1.0); prod = 1.0; xv = 0.3
    for _ in range(n):
        prod *= math.cos(xv) + 0.5
        xd = dsin(xd) + xd * 0.5
        xv = math.sin(xv) + 0.5 * xv
    def iterf(t):
        for _ in range(n): t = math.sin(t) + 0.5 * t
        return t
    fd = (iterf(0.3 + 1e-6) - iterf(0.3 - 1e-6)) / 2e-6
    print(f"Q7 iter dual={xd.d:.12g} prod={prod:.12g} relerr={abs(xd.d-prod)/abs(prod):.3g} fd_err={abs(fd-prod):.3g}")
    # Q8 op count model: dual mul = 3 mul + 1 add vs 1 mul; exp(sin) dual vs plain
    print("Q8 dual_mul_real_ops=4 plain_mul=1 ratio=4.0 dual_exp_sin_extra=cos+exp+2mul")

if __name__ == "__main__":
    main()
