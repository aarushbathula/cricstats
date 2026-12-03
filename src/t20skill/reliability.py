"""How noisy is one season? Split-half reliability of the target, and the correlation a perfect forecast would reach."""

import numpy as np
import pandas as pd

from .features import KEY
from .stats import bootstrap, demean, interval


def halves(t, side, players, col="xr"):
    """Odd- and even-match season means for exactly `players`. Players with no delivery in a half have NaN there."""
    odd = t.match_id.isin(sorted(t.match_id.unique())[0::2])
    f = lambda d: d.groupby(KEY[side])[col].mean().reindex(players)
    return pd.DataFrame({"a": f(t[odd]), "b": f(t[~odd])}).rename_axis("pid").reset_index()


def _reliability(g):
    r = g.a.corr(g.b)
    rel = 2 * r / (1 + r)  # Spearman-Brown: two halves -> one season
    return dict(split_half=r, reliability=rel, ceiling=np.sqrt(max(rel, 0)))


def ceiling(H):
    """Per side, with player-bootstrap 95% intervals. Ceiling = sqrt(reliability)."""
    ok = H.dropna(subset=["a", "b"])
    ok = demean(ok, ["a", "b"])
    out = []
    for side, g in ok.groupby("side"):
        lo, hi = interval(bootstrap(g, _reliability))
        out.append(
            dict(
                side=side,
                n=len(g),
                dropped=int((H.side == side).sum() - len(g)),
                **_reliability(g),
                **{f"{c}_{e}": v[c] for e, v in (("lo", lo), ("hi", hi)) for c in ("split_half", "ceiling")},
            )
        )
    return pd.DataFrame(out)
