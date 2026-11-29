r"""Event lists for the real-time rechecks: each event uses only information available at its own time.

Swing breaks: first trade beyond a confirmed 1-minute swing level (5 bars each side; confirmed when the 5th bar after
  the swing bar closes).
Other new extremes: first trade beyond the trailing five 1-minute bars (at most one per minute per side), excluding
  those within 4 ticks of a swing level CONFIRMED BEFORE the event.  The first version excluded levels from the whole
  day, including levels confirmed later, which drops new extremes that failed and became swing points themselves
  (look-ahead in the control group).  Both flags are returned so the old numbers can be reproduced.
Order blocks: last opposite candle among the 3 before a displacement candle (body >= 2x the mean of the last 20, close
  beyond the prior bar); first retest after the displacement bar closes (within 120 min).  Controls: ordinary
  small-bodied candles with the same construction.
"""
import numpy as np
from analyze_mbo import minute_bars, swing_levels, first_breaks, NS


def level_events(tts, tpx, t0, t1):
    """rows (te, kind, level, j, is_swing, ctl_old_ok, ctl_rt_ok); level = the swing level, or for other new
    extremes the prior 5-minute extreme."""
    hi, lo = minute_bars(tts, tpx, t0, t1)
    levels = swing_levels(hi, lo, t0)
    lv = np.array([l[0] for l in levels], np.int64)
    lc = np.array([l[1] for l in levels], np.int64)
    ev = [(int(te), int(kind), int(lev), int(j), 1, 0, 0) for te, kind, lev, j in first_breaks(levels, tts, tpx)]
    for i in range(5, len(hi)):
        wh, wl = hi[i - 5:i], lo[i - 5:i]
        if (wh < -(1 << 50)).all():
            continue
        rm_hi, rm_lo = int(wh.max()), int(wl.min())
        a, b = np.searchsorted(tts, [t0 + i * 60 * NS, t0 + (i + 1) * 60 * NS])
        seg = tpx[a:b]
        for kind, cond, ext in ((1, seg > rm_hi, rm_hi), (-1, seg < rm_lo, rm_lo)):
            h = np.flatnonzero(cond)
            if not len(h):
                continue
            j = a + int(h[0]); te = int(tts[j])
            d = np.abs(lv - tpx[j])
            old_ok = int(len(d) == 0 or d.min() > 4)
            m = lc <= te
            rt_ok = int((not m.any()) or d[m].min() > 4)
            ev.append((te, kind, ext, j, 0, old_ok, rt_ok))
    ev.sort()
    return levels, np.array(ev, np.int64).reshape(-1, 7)


def ob_events(tts, tpx, t0, t1, width_s, hold):
    """rows (tr, direc, zlo, zhi, displacement 1 / control 0, outcome +1 hold / -1 break / 0, ts_from)."""
    nbar = int((t1 - t0) // (width_s * NS))
    edges = t0 + np.arange(nbar + 1) * width_s * NS
    ix = np.searchsorted(tts, edges)
    O = np.full(nbar, np.nan); C = np.full(nbar, np.nan); H = np.full(nbar, np.nan); L = np.full(nbar, np.nan)
    for b in range(nbar):
        if ix[b + 1] > ix[b]:
            seg = tpx[ix[b]:ix[b + 1]]
            O[b], C[b], H[b], L[b] = seg[0], seg[-1], seg.max(), seg.min()
    body = np.abs(C - O)
    out = []
    for b in range(21, nbar - 1):
        mb = np.nanmean(body[b - 20:b])
        if not np.isfinite(mb) or mb <= 0 or not np.isfinite(C[b]):
            continue
        for direc in (1, -1):
            disp = (direc * (C[b] - O[b]) >= 2 * mb) and ((C[b] > H[b - 1]) if direc == 1 else (C[b] < L[b - 1]))
            normal = (direc * (C[b] - O[b]) > 0) and (body[b] < mb)
            if not (disp or normal):
                continue
            jj = [q for q in range(b - 3, b) if np.isfinite(C[q]) and direc * (C[q] - O[q]) < 0]
            if not jj:
                continue
            q = jj[-1]; zlo, zhi = int(L[q]), int(H[q])
            if (direc == 1 and not C[b] > zhi) or (direc == -1 and not C[b] < zlo):
                continue
            ts_from = int(edges[b + 1]); ts_to = min(ts_from + 120 * 60 * NS, t1)
            a_, b_ = np.searchsorted(tts, ts_from), np.searchsorted(tts, ts_to)
            seg = tpx[a_:b_]
            hit = np.flatnonzero(seg <= zhi) if direc == 1 else np.flatnonzero(seg >= zlo)
            if not len(hit):
                continue
            k0 = a_ + int(hit[0]); tr = int(tts[k0])
            e_ = np.searchsorted(tts, tr + 3600 * NS); s2 = tpx[k0:e_]
            if direc == 1:
                hb = np.flatnonzero(s2 >= zhi + hold); bk = np.flatnonzero(s2 <= zlo - 1)
            else:
                hb = np.flatnonzero(s2 <= zlo - hold); bk = np.flatnonzero(s2 >= zhi + 1)
            fh = hb[0] if len(hb) else 1 << 40; fb = bk[0] if len(bk) else 1 << 40
            res = 1 if fh < fb else (-1 if fb < fh else 0)
            out.append((tr, direc, zlo, zhi, int(disp), res, ts_from))
    return np.array(out, np.int64).reshape(-1, 7)


def gap_events(fz, di):
    """fvg_mbo npz rows for file index di -> (kind 0 gap / 1 imbalance, dirn, zbot, ztop, s_close, t_rev, hold)."""
    out = []
    for kind, X, cz in ((0, fz["fvg"], (10, 11, 12, 5, 8)), (1, fz["imb"], (8, 9, 10, 5, 6))):
        if not len(X):
            continue
        for r in X[X[:, 0] == di]:
            out.append((kind, int(r[1]), int(r[cz[0]]), int(r[cz[1]]), int(r[cz[2]]), int(r[cz[3]]), int(r[cz[4]])))
    return np.array(out, np.int64).reshape(-1, 7)
