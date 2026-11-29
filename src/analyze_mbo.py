r"""MBO studies on the replay tables (out\{ES,NQ}_YYYYMMDD.npz). Regular session only (14:30-21:00 UTC; all days
are after the Nov 1 DST change). Writes out\mbo_results.json and prints a summary.

usage: python analyze_mbo.py [ES|NQ]   (default both)
"""
import glob, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUTD = os.path.join(HERE, "out")
NS = 1_000_000_000
NINE = ["20261102", "20261103", "20261104", "20261105", "20261106", "20261109", "20261110", "20261111", "20261113"]


def rth_bounds(day):
    import datetime as dt
    d = dt.datetime.strptime(day, "%Y%m%d").replace(tzinfo=dt.timezone.utc)
    t0 = int(d.timestamp()) * NS + int(14.5 * 3600) * NS
    return t0, t0 + int(6.5 * 3600) * NS


def med(x):
    return float(np.median(x)) if len(x) else None


def pq(x, q):
    return float(np.percentile(x, q)) if len(x) else None


def share(m):
    return float(np.mean(m)) if len(m) else None


# ------------------------------------------------------------------------------------------------ per-day pieces
def aggressor_orders(z, t0, t1):
    """One row per aggressor order: first ts, id, side (0 buy, 1 sell), qty, levels, known, maxid."""
    ts, tid, side, px, sz = z["t_ts"], z["t_id"], z["t_side"], z["t_px"], z["t_sz"]
    known, maxid = z["t_known"], z["t_maxid"]
    if len(tid) == 0:
        return None
    start = np.r_[True, (tid[1:] != tid[:-1]) | (ts[1:] != ts[:-1])]
    g = np.cumsum(start) - 1
    first = np.flatnonzero(start)
    qty = np.bincount(g, weights=sz).astype(np.int64)
    pmin = np.minimum.reduceat(px, first); pmax = np.maximum.reduceat(px, first)
    A = dict(ts=ts[first], id=tid[first].astype(np.int64), side=side[first], qty=qty, px0=px[first],
             pmin=pmin, pmax=pmax, known=known[first], maxid=maxid[first].astype(np.int64),
             bb=z["t_bb"][first], ba=z["t_ba"][first])
    return A


def entry_time_map(z):
    """Live (non-snapshot) adds sorted by id. Ids rise with arrival time within the instrument (checked: no add
    has an id below an earlier add), but the counter is shared with other instruments, so an order's entry time
    is bracketed by the last add with a smaller id."""
    ns = z["o_snap"] == 0
    ids = z["o_id"].astype(np.int64)[ns]; t = z["o_tadd"].astype(np.int64)[ns]
    o = np.argsort(ids, kind="stable")
    return ids[o], t[o]


def entry_lower_bound(ids_map, t_map, q):
    k = np.searchsorted(ids_map, q, "right") - 1
    out = np.where(k >= 0, t_map[np.maximum(k, 0)], -1)
    return out


def minute_bars(ts, px, t0, t1):
    m = (ts >= t0) & (ts < t1)
    ts, px = ts[m], px[m]
    k = ((ts - t0) // (60 * NS)).astype(np.int64)
    nb = int((t1 - t0) // (60 * NS))
    hi = np.full(nb, -1 << 60, np.int64); lo = np.full(nb, 1 << 60, np.int64)
    np.maximum.at(hi, k, px); np.minimum.at(lo, k, px)
    return hi, lo


def swing_levels(hi, lo, t0, n=5):
    """Confirmed 1-min swing highs/lows: (level, confirm_time, kind +1 high / -1 low)."""
    out = []
    for i in range(n, len(hi) - n):
        if hi[i] > hi[i - n:i].max() and hi[i] >= hi[i + 1:i + n + 1].max():
            out.append((hi[i], t0 + (i + n + 1) * 60 * NS, 1))
        if lo[i] < lo[i - n:i].min() and lo[i] <= lo[i + 1:i + n + 1].min():
            out.append((lo[i], t0 + (i + n + 1) * 60 * NS, -1))
    return out


def first_breaks(levels, tts, tpx):
    """time and index of the first trade beyond each level after it is confirmed."""
    ev = []
    for lev, tc, kind in levels:
        j0 = np.searchsorted(tts, tc)
        seg = tpx[j0:]
        hit = np.flatnonzero(seg > lev) if kind == 1 else np.flatnonzero(seg < lev)
        if len(hit):
            j = j0 + hit[0]
            ev.append((tts[j], kind, lev, j))
    return ev


def control_extremes(tts, tpx, t0, t1, levels, tick_excl=4):
    """New 5-minute highs/lows (at most one per minute per side) not within tick_excl of any swing level."""
    ev = []
    lv = np.array([l[0] for l in levels]) if levels else np.array([0])
    win = 5 * 60 * NS
    j0 = np.searchsorted(tts, t0 + win)
    last_min = {1: -1, -1: -1}
    # rolling max/min over trailing 5 min via minute bars
    hi, lo = minute_bars(tts, tpx, t0, t1)
    for i in range(5, len(hi)):
        rm_hi = hi[i - 5:i].max(); rm_lo = lo[i - 5:i].min()
        a, b = np.searchsorted(tts, [t0 + i * 60 * NS, t0 + (i + 1) * 60 * NS])
        seg = tpx[a:b]
        for kind, cond in ((1, seg > rm_hi), (-1, seg < rm_lo)):
            h = np.flatnonzero(cond)
            if len(h):
                j = a + h[0]
                if np.min(np.abs(lv - tpx[j])) > tick_excl:
                    ev.append((tts[j], kind, tpx[j], j))
    return ev


# ------------------------------------------------------------------------------------------------ main per market
def run_market(sym):
    files = sorted(glob.glob(os.path.join(OUTD, f"{sym}_*.npz")))
    R = {"days": [os.path.basename(f)[3:11] for f in files]}
    per_day = {}
    # accumulators
    acc = {k: [] for k in ["life", "end", "size0", "dist", "qahead", "filled", "dend", "day9", "nmod", "pxchg", "imax"]}
    cc_rows = []          # cancel-then-chase
    ice_rows = []
    stop_rows = []        # per stop order
    agg_all_qty = 0; agg_all_n = 0
    lvl_events = []; ctl_events = []
    absorb_stop = []; absorb_all = []
    onebyone = []
    react = []
    for f in files:
        day = os.path.basename(f)[3:11]
        z = np.load(f)
        t0, t1 = rth_bounds(day)
        # ------------------------------------------------ orders removed in RTH
        tend = z["o_tend"].astype(np.int64); tadd = z["o_tadd"].astype(np.int64); end = z["o_end"]
        rem = (end > 0) & (tend >= t0) & (tend < t1)
        # age = time at the CURRENT price (since the add, or since the last price change / size increase):
        # an order parked far away and later moved into the market is, for queue purposes, a new order there
        tpx_ = z["o_tpx"].astype(np.int64)
        life = (tend - tpx_)[rem] / NS
        size0 = z["o_size0"][rem]; dist = z["o_dpx"][rem]; dend = z["o_dend"][rem]; e = end[rem]
        filled = z["o_filled"][rem]; qah = z["o_qpx"][rem]; imax = z["o_max"][rem]
        acc.setdefault("life_first", []).append(((tend - tadd)[rem] / NS).astype(np.float32))
        acc.setdefault("dist_first", []).append(z["o_dist"][rem])
        acc["life"].append(life.astype(np.float32)); acc["end"].append(e); acc["size0"].append(size0)
        acc["dist"].append(dist); acc["qahead"].append(qah); acc["filled"].append(filled); acc["dend"].append(dend)
        acc["day9"].append(np.full(len(e), day in NINE, bool)); acc["nmod"].append(z["o_nmod"][rem])
        acc["pxchg"].append(z["o_pxchg"][rem]); acc["imax"].append(imax)
        acc.setdefault("ain", []).append(tpx_[rem] >= t0)
        nt = (dend >= 0) & (dend <= 2)
        pdict = {"near_touch_removals": int(nt.sum()),
                 "near_touch_cancel_share": share(e[nt] != 1),
                 "all_removals_cancel_share": share(e != 1)}
        big = size0 >= 20
        pdict["large20_removed"] = int(big.sum()); pdict["large20_any_fill"] = int((big & (filled > 0)).sum())
        pdict["large20_life_med"] = med(life[big]); pdict["large20_dist_med"] = med(dist[big])
        per_day[day] = pdict

        # ------------------------------------------------ aggressor orders
        A = aggressor_orders(z, t0, t1)
        ids_map, t_map = entry_time_map(z)
        entry = entry_lower_bound(ids_map, t_map, A["id"])
        # upper bound on how long ago the order was entered (entry is after the last add with a smaller id)
        A["entry_age"] = np.where(entry >= 0, (A["ts"].astype(np.int64) - entry) / NS, np.nan)
        A["lag"] = A["maxid"] - A["id"]
        inr = (A["ts"] >= t0) & (A["ts"] < t1)
        agg_all_qty += int(A["qty"][inr].sum()); agg_all_n += int(inr.sum())
        # same-event: another aggressor order shares the exact exchange timestamp
        ts_ = A["ts"].astype(np.int64)
        same_prev = np.r_[False, ts_[1:] == ts_[:-1]]; same_next = np.r_[ts_[1:] == ts_[:-1], False]
        shared = same_prev | same_next
        # first aggressor in a shared-timestamp group = the trigger
        lead = shared & ~same_prev
        # hidden older order: never rested in the book, id issued before the newest id seen
        hidden = (A["known"] == 0) & (A["lag"] > 0)
        # elected stop: hidden older order executed in the same match event, after the order that triggered it
        stop = hidden & same_prev
        R.setdefault("hidden_counts", {"hidden": 0, "hidden_same_event_after_trigger": 0, "hidden_alone": 0,
                                       "hidden_entry_age_med_s": []})
        hc = R["hidden_counts"]
        hc["hidden"] += int((hidden & inr).sum()); hc["hidden_same_event_after_trigger"] += int((stop & inr).sum())
        hc["hidden_alone"] += int((hidden & inr & ~shared).sum())
        # validation of the stop signature: follower vs the trigger of its event
        grp = np.cumsum(~same_prev) - 1
        lead_ix = np.flatnonzero(~same_prev)[grp]
        sv = stop & inr
        R.setdefault("stop_check", {"n": 0, "id_below_trigger": 0, "same_side": 0, "px_at_or_beyond": 0,
                                    "events": 0, "followers_hist": [0] * 6})
        ck = R["stop_check"]
        ck["n"] += int(sv.sum()); ck["id_below_trigger"] += int((A["id"][sv] < A["id"][lead_ix[sv]]).sum())
        ck["same_side"] += int((A["side"][sv] == A["side"][lead_ix[sv]]).sum())
        sg = np.where(A["side"][sv] == 0, 1, -1)
        ck["px_at_or_beyond"] += int((sg * (A["px0"][sv] - A["px0"][lead_ix[sv]]) >= 0).sum())
        nf = np.bincount(grp[sv], minlength=grp.max() + 1); nf = nf[nf > 0]
        ck["events"] += int(len(nf))
        h = np.bincount(np.minimum(nf, 6) - 1, minlength=6)
        ck["followers_hist"] = (np.array(ck["followers_hist"]) + h).tolist()
        for j in np.flatnonzero(stop & inr):
            stop_rows.append((day, int(A["side"][j]), int(A["qty"][j]), float(A["entry_age"][j]), bool(shared[j]),
                              bool(lead[j]), int(A["pmax"][j] - A["pmin"][j])))
        hist_bins = [0, 0.001, 1, 10, 60, 600, 3600, 86400, 1e9]
        if "entry_age_hist_unknown" not in R:
            R["entry_age_hist_unknown"] = np.zeros(len(hist_bins) - 1).tolist(); R["entry_age_bins"] = hist_bins
        h = np.histogram(A["entry_age"][(A["known"] == 0) & inr & (A["lag"] > 0)], bins=hist_bins)[0]
        R["entry_age_hist_unknown"] = (np.array(R["entry_age_hist_unknown"]) + h).tolist()
        # share of non-stop aggressors that share their timestamp (baseline)
        R.setdefault("shared_ts_counts", {"stop_n": 0, "stop_shared": 0, "stop_lead": 0, "other_n": 0, "other_shared": 0})
        sc = R["shared_ts_counts"]
        sc["stop_n"] += int((stop & inr).sum()); sc["stop_shared"] += int((stop & inr & shared).sum())
        sc["stop_lead"] += int((stop & inr & lead).sum())
        sc["other_n"] += int((~stop & inr).sum()); sc["other_shared"] += int((~stop & inr & shared).sum())

        # ------------------------------------------------ fills: who absorbs
        f_agg = z["f_agg"].astype(np.int64); f_o = z["f_o"]; f_ts = z["f_ts"].astype(np.int64); f_sz = z["f_sz"]
        fm = (f_ts >= t0) & (f_ts < t1) & (f_o >= 0)
        stop_ids = np.unique(A["id"][stop])
        is_stop_fill = np.isin(f_agg, stop_ids)
        fage = (f_ts - z["o_tadd"].astype(np.int64)[np.maximum(f_o, 0)]) / NS
        fsz0 = z["o_size0"][np.maximum(f_o, 0)]
        absorb_stop.append(np.c_[fage[fm & is_stop_fill], fsz0[fm & is_stop_fill]])
        absorb_all.append(np.c_[fage[fm], fsz0[fm]])

        # ------------------------------------------------ icebergs: filled beyond the most ever displayed
        o_f = z["o_filled"]; o_m = z["o_max"]
        ice = (o_f > o_m) & (tend >= t0) & (tend < t1) & (end > 0)
        rth_fill_vol = int(f_sz[fm].sum())
        ice_vol = int(o_f[ice].sum())
        ice_rows.append((day, int(ice.sum()), ice_vol, rth_fill_vol,
                         med(o_m[ice]), med(o_f[ice]), med((tend - tadd)[ice] / NS), pq(o_f[ice], 90)))

        # ------------------------------------------------ cancel-then-chase with exact aggressor orders
        canc = (end >= 2) & (tend >= t0) & (tend < t1) & (z["o_dend"] >= 0) & (z["o_dend"] <= 2)
        c_t = tend[canc]; c_side = z["o_side"][canc]; c_sz = z["o_filled"][canc] * 0 + z["o_max"][canc]
        # use the size resting when cancelled: o_size0 minus fills, bounded by max displayed
        c_sz = np.maximum(z["o_size0"][canc] - z["o_filled"][canc], 1)
        a_t = A["ts"].astype(np.int64); a_q = A["qty"]; a_s = A["side"]
        for buy_side in (0, 1):
            m = a_s == buy_side
            tt = a_t[m]; cq = np.r_[0, np.cumsum(a_q[m])]; qq = a_q[m]
            for c_side_val, rel in ((0, "same" if buy_side == 0 else "opp"), (1, "same" if buy_side == 1 else "opp")):
                # bid (side 0) cancelled -> buy aggressor (side 0) is SAME direction (chase)
                mc = c_side == c_side_val
                if not mc.any():
                    continue
                for lab, shift in (("real", 0), ("placebo", None)):
                    if shift is None:
                        rng = np.random.default_rng(int(day) + c_side_val + 7 * buy_side)
                        off = rng.integers(5 * NS, 9 * NS, mc.sum())
                    else:
                        off = 0
                    st = c_t[mc] + off
                    lo_ = np.searchsorted(tt, st, "right"); hi_ = np.searchsorted(tt, st + 50_000_000, "right")
                    vol = cq[hi_] - cq[lo_]
                    cc_rows.append(np.c_[np.full(mc.sum(), {"same": 0, "opp": 1}[rel]),
                                         np.full(mc.sum(), {"real": 0, "placebo": 1}[lab]),
                                         c_sz[mc], vol >= c_sz[mc]])

        # ------------------------------------------------ swing-level breaks vs control: stops and reversals
        tts = z["t_ts"].astype(np.int64); tpx = z["t_px"]
        hi, lo = minute_bars(tts, tpx, t0, t1)
        levels = swing_levels(hi, lo, t0)
        brk = first_breaks(levels, tts, tpx)
        ctl = control_extremes(tts, tpx, t0, t1, levels)
        st_t = ts_[stop]; st_q = A["qty"][stop]; st_s = A["side"][stop]
        cst = {0: np.r_[0, np.cumsum(st_q[st_s == 0])], 1: np.r_[0, np.cumsum(st_q[st_s == 1])]}
        stt = {0: st_t[st_s == 0], 1: st_t[st_s == 1]}
        for evs, store in ((brk, lvl_events), (ctl, ctl_events)):
            for (te, kind, lev, j) in evs:
                if not (t0 <= te < t1 - 60 * NS):
                    continue
                sd = 0 if kind == 1 else 1   # break of a high -> buy stops (buy aggressor side 0)
                a, b = np.searchsorted(stt[sd], [te, te + 2 * NS])
                q = cst[sd][b] - cst[sd][a]
                p0 = tpx[j]
                j10 = np.searchsorted(tts, te + 10 * NS); j60 = np.searchsorted(tts, te + 60 * NS)
                p10 = tpx[min(j10, len(tpx) - 1)]; p60 = tpx[min(j60, len(tpx) - 1)]
                # reversal: 60 s later price is back on the other side of the level by 2+ ticks
                rev = bool((p60 < lev - 2) if kind == 1 else (p60 > lev + 2))
                store.append((day, kind, int(b - a), int(q), int(kind * (p10 - p0)), int(kind * (p60 - p0)), rev))

        # ------------------------------------------------ one-by-one with aggressor identity
        big = (z["o_size0"] >= 10) & (end > 0) & (tend >= t0) & (tend < t1) & ((tend - tpx_) >= 10 * NS)
        bi = np.flatnonzero(big)
        # last aggressor that filled each big order
        last_agg = np.zeros(len(z["o_id"]), np.int64)
        fo_ok = f_o >= 0
        last_agg[f_o[fo_ok]] = f_agg[fo_ok]
        for sd in (0, 1):
            ii = bi[z["o_side"][bi] == sd]
            ii = ii[np.argsort(tend[ii])]
            fl = end[ii] == 1
            tt_ = tend[ii]
            for k in range(1, len(ii)):
                if tt_[k] - tt_[k - 1] <= 60 * NS:
                    onebyone.append((bool(fl[k - 1]), bool(fl[k]),
                                     bool(fl[k - 1] and fl[k] and last_agg[ii[k]] == last_agg[ii[k - 1]])))
        print(f"  {sym} {day} done", flush=True)

    # ============================================================================ aggregate
    L = {k: np.concatenate(v) for k, v in acc.items()}
    e, life, size0, dist, qah, dend, d9 = L["end"], L["life"], L["size0"], L["dist"], L["qahead"], L["dend"], L["day9"]
    # keep only orders placed during the regular session (comparable with the Sierra RTH replays)
    ain = L["ain"]
    e, life, size0, dist, qah, dend, d9 = e[ain], life[ain], size0[ain], dist[ain], qah[ain], dend[ain], d9[ain]
    L["nmod"] = L["nmod"][ain]
    filled = e == 1; canc = e >= 2
    R["per_day"] = per_day
    R["hidden_counts"].pop("hidden_entry_age_med_s", None)
    # ages table (same groups as the Sierra queue-model table)
    R["ages"] = {
        "fill_1lot_med_s": med(life[filled & (size0 == 1)]), "fill_1lot_within1s": share(life[filled & (size0 == 1)] < 1),
        "fill_20p_med_s": med(life[filled & (size0 >= 20)]), "fill_20p_gt60": share(life[filled & (size0 >= 20)] > 60),
        "fill_20p_n": int((filled & (size0 >= 20)).sum()),
        "canc_1lot_med_s": med(life[canc & (size0 == 1)]),
        "canc_5_19_med_s": med(life[canc & (size0 >= 5) & (size0 < 20)]),
        "canc_5_19_gt60": share(life[canc & (size0 >= 5) & (size0 < 20)] > 60),
        "canc_20p_med_s": med(life[canc & (size0 >= 20)]), "canc_20p_gt60": share(life[canc & (size0 >= 20)] > 60),
    }
    # filled vs cancelled features (9 sessions for ES, all days for NQ)
    sel = d9 if sym == "ES" else np.ones(len(e), bool)
    def feats(m):
        return {"orders": int(m.sum()), "size_med": med(size0[m]), "size_p90": pq(size0[m], 90),
                "age_med_s": med(life[m]), "age_p90_s": pq(life[m], 90), "share_lt_0.1s": share(life[m] < 0.1),
                "share_gt_60s": share(life[m] > 60), "placed_at_or_inside_best": share(dist[m] <= 0),
                "qahead_med": med(qah[m]), "dist_med": med(dist[m])}
    R["filled_vs_cancelled"] = {"filled": feats(sel & filled), "cancelled": feats(sel & canc)}
    near = sel & (dist <= 5)
    sb = [("1", 1, 1), ("2-4", 2, 4), ("5-9", 5, 9), ("10-19", 10, 19), ("20-49", 20, 49), ("50+", 50, 10**9)]
    R["fill_rate_by_size"] = {lab: {"orders": int((near & (size0 >= a) & (size0 <= b)).sum()),
                                    "fill_rate": share(filled[near & (size0 >= a) & (size0 <= b)])} for lab, a, b in sb}
    ab = [("<0.1s", 0, 0.1), ("0.1-1s", 0.1, 1), ("1-10s", 1, 10), ("10-60s", 10, 60), ("1-10min", 60, 600),
          (">10min", 600, 1e9)]
    n5 = near & (size0 >= 5)
    R["fill_rate_by_age_ge5"] = {lab: {"orders": int((n5 & (life >= a) & (life < b)).sum()),
                                       "fill_rate": share(filled[n5 & (life >= a) & (life < b)])} for lab, a, b in ab}
    lr = sel & (size0 >= 5) & (life >= 60)
    R["long_resting"] = {"filled": feats(lr & filled), "cancelled": feats(lr & canc)}
    R["modified_share"] = {"filled": share(L["nmod"][sel & filled] > 0), "cancelled": share(L["nmod"][sel & canc] > 0)}
    # parked orders: placed far away, later moved into the market with a price modify
    pc = L["pxchg"][ain]; lf = L["life_first"][ain]; df = L["dist_first"][ain]
    R["repriced"] = {"share_of_fills_repriced": share(pc[filled] > 0), "share_of_cancels_repriced": share(pc[canc] > 0),
                     "repriced_fills_first_dist_med": med(df[filled & (pc > 0)]),
                     "repriced_fills_age_since_first_med_s": med(lf[filled & (pc > 0)]),
                     "repriced_fills_age_at_price_med_s": med(life[filled & (pc > 0)]),
                     "share_first_dist_398_401": share((df >= 398) & (df <= 401))}
    # one by one
    ob = np.array(onebyone, bool) if onebyone else np.zeros((0, 3), bool)
    R["one_by_one"] = {"pairs": len(ob),
                       "p_next_filled_after_fill": share(ob[ob[:, 0], 1]) if len(ob) else None,
                       "p_next_filled_after_cancel": share(ob[~ob[:, 0], 1]) if len(ob) else None,
                       "pairs_both_filled": int((ob[:, 0] & ob[:, 1]).sum()),
                       "both_filled_same_aggressor": share(ob[ob[:, 0] & ob[:, 1], 2]) if len(ob) else None}
    # cancel then chase
    C = np.concatenate(cc_rows) if cc_rows else np.zeros((0, 4))
    out = []
    for thr in (1, 5, 10, 20, 50):
        row = {"min_size": thr}
        for rel, rl in ((0, "same"), (1, "opp")):
            for lab, lb in ((0, "real"), (1, "placebo")):
                m = (C[:, 0] == rel) & (C[:, 1] == lab) & (C[:, 2] >= thr)
                row[f"{rl}_{lb}"] = share(C[m, 3] > 0); row["cancels"] = int(m.sum())
        out.append(row)
    R["cancel_then_chase"] = out
    # icebergs
    I = ice_rows
    R["icebergs"] = {"per_day": [{"day": r[0], "orders": r[1], "volume": r[2], "rth_fill_volume": r[3],
                                  "display_med": r[4], "total_med": r[5], "life_med_s": r[6], "total_p90": r[7]}
                                 for r in I],
                     "volume_share": sum(r[2] for r in I) / max(sum(r[3] for r in I), 1),
                     "orders_per_day": float(np.mean([r[1] for r in I]))}
    # stops
    S = stop_rows
    sq = np.array([r[2] for r in S]); sage = np.array([r[3] for r in S])
    R["stops"] = {"n": len(S), "per_day": len(S) / len(files), "qty_total": int(sq.sum()) if len(S) else 0,
                  "share_of_aggressive_volume": (int(sq.sum()) / agg_all_qty) if agg_all_qty else None,
                  "share_of_aggressor_orders": len(S) / agg_all_n if agg_all_n else None,
                  "qty_med": med(sq), "qty_p90": pq(sq, 90), "qty_max": int(sq.max()) if len(S) else None,
                  "entry_age_med_s": med(sage), "entry_age_p10_s": pq(sage, 10), "entry_age_p90_s": pq(sage, 90),
                  "buy_share": share(np.array([r[1] == 0 for r in S])),
                  "multi_level_share": share(np.array([r[6] > 0 for r in S])),
                  "shared_ts": R.pop("shared_ts_counts"), "hidden": R.pop("hidden_counts"),
                  "check": R.pop("stop_check")}
    def evsum(E):
        E = np.array([r[1:] for r in E], float) if E else np.zeros((0, 6))
        if not len(E):
            return {"events": 0}
        return {"events": len(E), "p_any_stop_within_2s": share(E[:, 1] > 0), "stop_orders_med": med(E[:, 1]),
                "stop_qty_mean": float(E[:, 2].mean()), "stop_qty_med": med(E[:, 2]),
                "move10_med_ticks": med(E[:, 3]), "move60_med_ticks": med(E[:, 4]), "reversal_60s": share(E[:, 5] > 0),
                "reversal_60s_with_stops": share(E[E[:, 1] > 0, 5] > 0),
                "reversal_60s_no_stops": share(E[E[:, 1] == 0, 5] > 0)}
    R["levels"] = {"swing_breaks": evsum(lvl_events), "control_new_5min_extremes": evsum(ctl_events)}
    As = np.concatenate(absorb_stop); Aa = np.concatenate(absorb_all)
    R["absorb"] = {"stop_fills": len(As), "stop_fill_age_med_s": med(As[:, 0]), "stop_fill_gt60": share(As[:, 0] > 60),
                   "stop_fill_size_med": med(As[:, 1]), "all_fill_age_med_s": med(Aa[:, 0]),
                   "all_fill_gt60": share(Aa[:, 0] > 60), "all_fill_size_med": med(Aa[:, 1])}
    return R


if __name__ == "__main__":
    syms = sys.argv[1:] or ["ES", "NQ"]
    res = {}
    p = os.path.join(OUTD, "mbo_results.json")
    if os.path.exists(p):
        res = json.load(open(p))
    for s in syms:
        res[s] = run_market(s)
        json.dump(res, open(p, "w"), indent=1, default=float)
    print(json.dumps({s: {k: v for k, v in res[s].items() if k not in ("per_day", "icebergs")} for s in syms},
                     indent=1, default=float)[:20000])
