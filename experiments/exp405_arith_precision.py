"""exp405: finite-precision arithmetic coding excess.

Two factors separated:
 (A) probability quantization Pb bits, state 32 bits -> excess should be
     KL divergence D(p||q), quadratic in 2^-Pb.
 (B) state Sb bits, exact probability fraction, floor vs round split ->
     excess over ideal codelength: O(1) flush only, or accumulating
     per-symbol truncation? Scaling exponent?
Sequences have exact symbol counts (shuffled), so ideal length is exact
and order only affects coder state. Headline noise = seed sd of total excess.
"""
import math, random, statistics, sys

def encode(seq, p1_num, p1_den, sb, rounding="floor", collect=False):
    """WNC arithmetic coder. Symbol 0 gets [low,mid], symbol 1 (mid,high].
    p0 = 1 - p1_num/p1_den. Returns bit count, or (count, bits)."""
    TOP = 1 << sb; HALF = TOP // 2; QTR = TOP // 4
    low, high, pending, out = 0, TOP - 1, 0, 0
    bits = [] if collect else None
    def emit(b):
        nonlocal out, pending
        out += 1 + pending
        if collect:
            bits.append(b); bits.extend([1 - b] * pending)
        pending = 0
    p0_num = p1_den - p1_num
    for s in seq:
        rng = high - low + 1
        if rounding == "floor":
            off = rng * p0_num // p1_den
        else:
            off = (2 * rng * p0_num + p1_den) // (2 * p1_den)
        off = max(1, min(rng - 1, off))
        mid = low + off - 1
        if s == 0: high = mid
        else: low = mid + 1
        while True:
            if high < HALF:
                emit(0); low *= 2; high = 2 * high + 1
            elif low >= HALF:
                emit(1); low = 2 * (low - HALF); high = 2 * (high - HALF) + 1
            elif low >= QTR and high < 3 * QTR:
                pending += 1; low = 2 * (low - QTR); high = 2 * (high - QTR) + 1
            else:
                break
    pending += 1
    emit(0 if low < QTR else 1)
    return (out, bits) if collect else out

def decode(bits, n, p1_num, p1_den, sb, rounding="floor"):
    TOP = 1 << sb; HALF = TOP // 2; QTR = TOP // 4
    low, high = 0, TOP - 1
    val = 0
    for i in range(sb):
        val = 2 * val + (bits[i] if i < len(bits) else 0)
    idx = sb; seq = []
    p0_num = p1_den - p1_num
    for _ in range(n):
        rng = high - low + 1
        if rounding == "floor":
            off = rng * p0_num // p1_den
        else:
            off = (2 * rng * p0_num + p1_den) // (2 * p1_den)
        off = max(1, min(rng - 1, off))
        mid = low + off - 1
        if val <= mid: seq.append(0); high = mid
        else: seq.append(1); low = mid + 1
        while True:
            if high < HALF:
                low *= 2; high = 2 * high + 1
            elif low >= HALF:
                low = 2 * (low - HALF); high = 2 * (high - HALF) + 1; val -= HALF
            elif low >= QTR and high < 3 * QTR:
                low = 2 * (low - QTR); high = 2 * (high - QTR) + 1; val -= QTR
            else:
                break
            val = 2 * val + (bits[idx] if idx < len(bits) else 0); idx += 1
    return seq

def exact_seq(n, p, rng):
    n1 = round(n * p)
    seq = [1] * n1 + [0] * (n - n1)
    rng.shuffle(seq)
    return seq, n1

def run(scale=1.0):
    n = int(100000 * scale); reps = 4
    print(f"n={n} reps={reps} exact-count shuffled sequences")
    # (A) probability quantization, state 32
    for p in (0.9, 0.99):
        H = -p * math.log2(p) - (1 - p) * math.log2(1 - p)
        for pb in (4, 6, 8, 10):
            qnum = min(2**pb - 1, max(1, round(p * 2**pb)))
            q = qnum / 2**pb
            D = p * math.log2(p / q) + (1 - p) * math.log2((1 - p) / (1 - q))
            exc, exc_ideal = [], []
            for r in range(reps):
                seq, n1 = exact_seq(n, p, random.Random(40500 + r))
                out = encode(seq, qnum, 2**pb, 32)
                ideal = -(n1 * math.log2(q) + (n - n1) * math.log2(1 - q))
                exc.append((out - n * H) / n); exc_ideal.append(out - ideal)
            print(f"A p={p} Pb={pb} q={q:.6f} D={D:.3e} excess/sym={statistics.mean(exc):.3e} "
                  f"sd={statistics.pstdev(exc):.2e} coder_excess_bits={statistics.mean(exc_ideal):.2f}")
    # (B) state truncation, exact p
    for p, num, den in ((0.9, 9, 10), (0.99, 99, 100), (0.5, 1, 2)):
        for sb in (8, 10, 12, 14):
            for rounding in ("floor", "round"):
                exc = []
                for r in range(reps):
                    seq, n1 = exact_seq(n, p, random.Random(40600 + r))
                    out = encode(seq, num, den, sb, rounding)
                    ideal = -(n1 * math.log2(p) + (n - n1) * math.log2(1 - p))
                    exc.append(out - ideal)
                print(f"B p={p} Sb={sb} {rounding} excess_bits mean={statistics.mean(exc):.2f} "
                      f"sd={statistics.pstdev(exc):.2f} min={min(exc):.1f} max={max(exc):.1f} per_sym={statistics.mean(exc)/n:.3e}")
    # robustness: regime switch, static p=0.9 coder, half p0.9 half p0.1 exact counts
    seq1, _ = exact_seq(n // 2, 0.9, random.Random(1))
    seq2, _ = exact_seq(n // 2, 0.1, random.Random(2))
    out = encode(seq1 + seq2, 9, 10, 32)
    H = -0.9 * math.log2(0.9) - 0.1 * math.log2(0.1)
    print(f"robust switch static excess/sym={(out - n*H)/n:.4f} (theory 0.5*D(.1||.9)=1.268)")

if __name__ == "__main__":
    run(float(sys.argv[1]) if len(sys.argv) > 1 else 1.0)
