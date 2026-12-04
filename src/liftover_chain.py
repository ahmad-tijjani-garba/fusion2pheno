"""Minimal UCSC chain-file liftover (point positions), used to bring hg19 breakpoints to GRCh38.

load(path) -> LiftOver; lo.lift(chrom, pos) with 1-based pos returns (chrom, pos, strand_flipped) or None.
When blocks of several chains contain a position, the highest-scoring chain wins.
"""
import bisect
import gzip
from collections import defaultdict


class LiftOver:
    def __init__(self, path):
        blocks = defaultdict(list)
        op = gzip.open if str(path).endswith(".gz") else open
        with op(path, "rt") as f:
            hdr = None
            for line in f:
                x = line.split()
                if not x:
                    continue
                if x[0] == "chain":
                    hdr = dict(score=float(x[1]), t=x[2], tstart=int(x[5]), q=x[7], qsize=int(x[8]), qstrand=x[9], qstart=int(x[10]))
                    tc, qc = hdr["tstart"], hdr["qstart"]
                    continue
                size = int(x[0])
                blocks[hdr["t"]].append((tc, tc + size, qc, hdr["q"], hdr["qstrand"], hdr["qsize"], hdr["score"]))
                if len(x) == 3:
                    tc += size + int(x[1])
                    qc += size + int(x[2])
        self.blocks = {c: sorted(b) for c, b in blocks.items()}
        self.starts = {c: [b[0] for b in v] for c, v in self.blocks.items()}
        self.maxlen = {c: max(b[1] - b[0] for b in v) for c, v in self.blocks.items()}

    def lift(self, chrom, pos):
        if chrom not in self.blocks:
            return None
        p = pos - 1
        st, bl = self.starts[chrom], self.blocks[chrom]
        i = bisect.bisect_right(st, p) - 1
        best = None
        while i >= 0 and st[i] > p - self.maxlen[chrom] - 1:
            ts, te, qs, qc, qstr, qsize, score = bl[i]
            if ts <= p < te and (best is None or score > best[-1]):
                q = qs + (p - ts)
                if qstr == "-":
                    q = qsize - q - 1
                best = (qc, q + 1, qstr == "-", score)
            i -= 1
        return best[:3] if best else None


def load(path):
    return LiftOver(path)
