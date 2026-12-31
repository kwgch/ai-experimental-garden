"""Chinese restaurant process: table count, largest table, first table, singletons."""
import numpy as np


def simulate(alpha=1.0, n=1000, reps=20000, seed=679, kcap=128):
    rng = np.random.default_rng(seed)
    sizes = np.zeros((reps, kcap), dtype=np.int64)
    sizes[:, 0] = 1
    rows = np.arange(reps)
    for i in range(1, n):  # i customers already seated
        u = rng.random(reps) * (i + alpha) - alpha  # u<0 -> new table
        cum = np.cumsum(sizes, axis=1)
        choice = (cum <= u[:, None]).sum(axis=1)
        # u<0: cum>=1>u so choice=0 would collide with first table; handle new separately
        # Instead shift: new table slot is first zero-size column.
        new_slot = (sizes > 0).sum(axis=1)
        choice = np.where(u < 0, new_slot, choice)
        assert choice.max() < kcap - 1
        sizes[rows, choice] += 1
    return sizes


def stats(sizes, n):
    K = (sizes > 0).sum(axis=1).astype(float)
    largest = sizes.max(axis=1) / n
    first = sizes[:, 0] / n
    singletons = (sizes == 1).sum(axis=1).astype(float)
    out = {}
    for name, x in [("K", K), ("largest_frac", largest), ("first_frac", first),
                    ("singletons", singletons)]:
        out[name] = dict(mean=float(x.mean()), median=float(np.median(x)),
                         sd=float(x.std(ddof=1)), se=float(x.std(ddof=1) / np.sqrt(len(x))))
    out["p_first_is_largest"] = float((sizes[:, 0] == sizes.max(axis=1)).mean())
    out["p_no_singleton"] = float((singletons == 0).mean())
    out["p_K_ge_12"] = float((K >= 12).mean())
    return out


def uniform_tables(n=1000, tables=7, reps=20000, seed=680):
    rng = np.random.default_rng(seed)
    counts = np.stack([rng.multinomial(n, [1 / tables] * tables) for _ in range(reps)])
    return float((counts.max(axis=1) / n).mean()), float((counts == 1).sum(axis=1).mean())


def exact_K_mean(alpha, n):
    return sum(alpha / (i + alpha) for i in range(n))


if __name__ == "__main__":
    for alpha, reps in [(1.0, 20000), (2.0, 20000)]:
        s = simulate(alpha=alpha, n=1000, reps=reps, seed=679)
        print(f"alpha={alpha} exact_K_mean={exact_K_mean(alpha, 1000):.4f}")
        for k, v in stats(s, 1000).items():
            print(" ", k, v)
    print("uniform7 largest_frac_mean, singleton_mean:", uniform_tables())
