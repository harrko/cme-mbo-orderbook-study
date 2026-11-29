r"""Replay one MBO day and record the exact book at event times (state just before the event; nothing from later).

Per query: displayed size per price (bids, asks) within +-W ticks of a reference price, the number of orders at each
price that have shown >= L contracts so far, and the number that have refilled at least once so far (icebergs known at
that moment).  Per fill (same order as the replay table f_*): had the resting order shown >= L before this fill, had it
refilled before.  Every iceberg refill: time, order index (same as the replay o_* tables), price, side, new display,
fills so far, refill number.  Refill = a fill-related modify that leaves more displayed than (displayed - filled).

Queries (types): 0 swing break / other new extreme (events_rt.level_events), 1 order-block retest (1-min and 5-min),
2 gap / imbalance zone close, 3 random control time for that zone, 4 zone revisit.
usage: python book_at.py <file.mbo.dbn.zst> <out.npz> <ES|NQ>"""
import glob, os, sys
import numpy as np
import numba as nb
import databento as db
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_mbo import rth_bounds, NS
from events_rt import level_events, ob_events, gap_events

NB = 160000
W = 150
HERE = os.path.dirname(os.path.abspath(__file__))
# Fair-value-gap event tables from a separate Sierra Chart depth study (not included); set SIX_OUT to use them.
SIX = os.environ.get("SIX_OUT", os.path.join(HERE, "out"))


@nb.njit(cache=True)
def run(ts, oid, px, sz, act, side, flags, base, tick, L, qt, qref, W):
    n = len(ts); nq = len(qt); Q = 2 * W + 1
    nadd = 0; nf = 0
    for i in range(n):
        if act[i] == 65:
            nadd += 1
        elif act[i] == 70:
            nf += 1
    cur_sz = np.zeros(nadd, np.int32); cur_px = np.zeros(nadd, np.int32); o_side = np.zeros(nadd, np.int8)
    alive = np.zeros(nadd, np.int8); mx = np.zeros(nadd, np.int32); pf = np.zeros(nadd, np.int32)
    pf_ts = np.zeros(nadd, np.uint64); lastfill = np.zeros(nadd, np.uint64); nref = np.zeros(nadd, np.int16)
    cumf = np.zeros(nadd, np.int32)
    lvl = np.zeros((2, NB), np.int64); nlg = np.zeros((2, NB), np.int32); nic = np.zeros((2, NB), np.int32)
    best_b = -1; best_a = NB
    q_b = np.zeros((nq, Q), np.int32); q_a = np.zeros((nq, Q), np.int32)
    q_lb = np.zeros((nq, Q), np.int16); q_la = np.zeros((nq, Q), np.int16)
    q_ib = np.zeros((nq, Q), np.int16); q_ia = np.zeros((nq, Q), np.int16)
    q_bb = np.full(nq, -1, np.int64); q_ba = np.full(nq, -1, np.int64)
    f_big = np.zeros(nf, np.int8); f_ice = np.zeros(nf, np.int8)
    cap = nf // 3 + 1000
    r_ts = np.zeros(cap, np.uint64); r_o = np.zeros(cap, np.int64); r_px = np.zeros(cap, np.int64)
    r_side = np.zeros(cap, np.int8); r_disp = np.zeros(cap, np.int32); r_cum = np.zeros(cap, np.int32)
    r_n = np.zeros(cap, np.int16)
    idx = dict(); idx[np.uint64(0)] = np.int64(-1)
    k = 0; jf = 0; nr = 0; qi = 0
    for i in range(n):
        a = act[i]
        if (flags[i] & 32) == 0:
            while qi < nq and ts[i] >= qt[qi]:
                r = qref[qi]
                for kk in range(Q):
                    p = r - W + kk
                    if p >= 0 and p < NB:
                        q_b[qi, kk] = lvl[0, p]; q_a[qi, kk] = lvl[1, p]
                        q_lb[qi, kk] = nlg[0, p]; q_la[qi, kk] = nlg[1, p]
                        q_ib[qi, kk] = nic[0, p]; q_ia[qi, kk] = nic[1, p]
                q_bb[qi] = best_b; q_ba[qi] = best_a
                qi += 1
        if a == 82:
            lvl[:, :] = 0; nlg[:, :] = 0; nic[:, :] = 0; best_b = -1; best_a = NB
            for jj in range(k):
                alive[jj] = 0
            continue
        s = 0 if side[i] == 66 else 1
        if a == 65:
            p = (px[i] // tick) - base
            if p < 0 or p >= NB:
                continue
            idx[oid[i]] = k; cur_sz[k] = sz[i]; cur_px[k] = p; o_side[k] = s; mx[k] = sz[i]; alive[k] = 1
            lvl[s, p] += sz[i]
            if sz[i] >= L:
                nlg[s, p] += 1
            if s == 0 and p > best_b:
                best_b = p
            if s == 1 and p < best_a:
                best_a = p
            k += 1
        elif a == 70:
            j = idx[oid[i]] if oid[i] in idx else np.int64(-1)
            if j >= 0:
                f_big[jf] = 1 if mx[j] >= L else 0
                f_ice[jf] = 1 if nref[j] > 0 else 0
                if pf_ts[j] != ts[i]:
                    pf[j] = 0; pf_ts[j] = ts[i]
                pf[j] += sz[i]; cumf[j] += sz[i]; lastfill[j] = ts[i]
            jf += 1
        elif a == 67 or a == 77:
            j = idx[oid[i]] if oid[i] in idx else np.int64(-1)
            if j < 0 or alive[j] == 0:
                continue
            fillrel = lastfill[j] == ts[i]
            s = o_side[j]; p = cur_px[j]
            lvl[s, p] -= cur_sz[j]
            if mx[j] >= L:
                nlg[s, p] -= 1
            if nref[j] > 0:
                nic[s, p] -= 1
            if a == 67:
                cur_sz[j] = 0; alive[j] = 0
            else:
                np_ = (px[i] // tick) - base
                new = sz[i]
                if fillrel and new > cur_sz[j] - pf[j] and pf_ts[j] == ts[i]:
                    nref[j] += 1
                    if nr < cap:
                        r_ts[nr] = ts[i]; r_o[nr] = j; r_px[nr] = np_; r_side[nr] = s; r_disp[nr] = new
                        r_cum[nr] = cumf[j]; r_n[nr] = nref[j]; nr += 1
                cur_sz[j] = new; cur_px[j] = np_
                if new > mx[j]:
                    mx[j] = new
                if np_ >= 0 and np_ < NB:
                    lvl[s, np_] += new
                    if mx[j] >= L:
                        nlg[s, np_] += 1
                    if nref[j] > 0:
                        nic[s, np_] += 1
                    if s == 0 and np_ > best_b:
                        best_b = np_
                    if s == 1 and np_ < best_a:
                        best_a = np_
            if s == 0:
                while best_b >= 0 and lvl[0, best_b] <= 0:
                    best_b -= 1
            else:
                while best_a < NB and lvl[1, best_a] <= 0:
                    best_a += 1
    return (q_b, q_a, q_lb, q_la, q_ib, q_ia, q_bb, q_ba, f_big[:jf], f_ice[:jf],
            r_ts[:nr], r_o[:nr], r_px[:nr], r_side[:nr], r_disp[:nr], r_cum[:nr], r_n[:nr], nr >= cap, qi)


def queries(sym, day, z):
    """event tables and query list (time, reference price, type, row) for one day."""
    t0, t1 = rth_bounds(day); day0 = int(z["day0"])
    tts = z["t_ts"].astype(np.int64); tpx = z["t_px"].astype(np.int64)
    hold = 4 if sym == "ES" else 8
    _, LE = level_events(tts, tpx, t0, t1)
    LE = LE[(LE[:, 0] >= t0) & (LE[:, 0] < t1 - 300 * NS)]
    obs = []
    for w in (60, 300):
        X = ob_events(tts, tpx, t0, t1, w, hold)
        obs.append(np.c_[X, np.full(len(X), w)])
    OB = np.concatenate(obs).astype(np.int64)
    files = sorted(glob.glob(os.path.join(HERE, "out", f"{sym}_2026*.npz")))
    files = [f for f in files if os.path.basename(f)[3:11].isdigit()]
    di = [os.path.basename(f)[3:11] for f in files].index(day)
    GZ = gap_events(np.load(os.path.join(SIX, f"fvg_mbo_{sym}.npz")), di)
    bb = z["s_bb"].astype(np.int64); ba = z["s_ba"].astype(np.int64)
    rng = np.random.default_rng(int(day))
    q = []
    for r, row in enumerate(LE):
        q.append((row[0], row[2], 0, r))
    for r, row in enumerate(OB):
        q.append((row[0], (row[2] + row[3]) // 2, 1, r))
    s_lo, s_hi = int((t0 - day0) // NS) + 300, int((t1 - day0) // NS) - 900
    GC = []
    for r, row in enumerate(GZ):
        sc = int(row[4])
        if not (s_lo <= sc < s_hi + 600):
            continue
        q.append((day0 + sc * NS, (bb[sc] + ba[sc]) // 2, 2, r))
        for rs in rng.integers(s_lo, s_hi, 3):
            GC.append((r, int(rs)))
            q.append((day0 + int(rs) * NS, (bb[rs] + ba[rs]) // 2, 3, len(GC) - 1))
        if row[5] >= 0:
            q.append((day0 + (sc + int(row[5])) * NS, (row[2] + row[3]) // 2, 4, r))
    q.sort()
    Qa = np.array(q, np.int64).reshape(-1, 4)
    return LE, OB, GZ, np.array(GC, np.int64).reshape(-1, 2), Qa


def main(src, out, sym):
    day = os.path.basename(src).split("-")[2][:8]
    z = np.load(os.path.join(HERE, "out", f"{sym}_{day}.npz"))
    LE, OB, GZ, GC, Qa = queries(sym, day, z)
    a = db.DBNStore.from_file(src).to_ndarray()
    tick = 250_000_000
    good = a["price"] != 9223372036854775807
    pt = a["price"][good & (a["action"] == b"T")]
    mid = int(np.median(pt)) // tick if len(pt) else int(np.median(a["price"][good])) // tick
    base = mid - NB // 2
    assert base == int(z["base"]), "price base mismatch"
    act = a["action"].view(np.uint8); side = a["side"].view(np.uint8)
    L = 50 if sym == "ES" else 20
    r = run(a["ts_event"], a["order_id"], a["price"], a["size"].astype(np.int64), act, side, a["flags"],
            np.int64(base), np.int64(tick), np.int64(L), Qa[:, 0].astype(np.uint64), Qa[:, 1].astype(np.int64), np.int64(W))
    names = ["q_b", "q_a", "q_lb", "q_la", "q_ib", "q_ia", "q_bb", "q_ba", "f_big", "f_ice",
             "r_ts", "r_o", "r_px", "r_side", "r_disp", "r_cum", "r_n"]
    d = dict(zip(names, r[:17]))
    assert len(d["f_big"]) == len(z["f_o"]), "fill count mismatch"
    np.savez_compressed(out, **d, overflow=r[17], nq_done=r[18], LE=LE, OB=OB, GZ=GZ, GC=GC, Q=Qa, W=W, base=base)
    print(f"{sym} {day}: queries {len(Qa)} (done {r[18]}), refills {len(d['r_ts'])}, overflow {r[17]}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
