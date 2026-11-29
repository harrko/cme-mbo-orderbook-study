r"""Assumption checks for the MBO studies and for the Sierra-based ones.

1. Encoding on busy days: every F (resting fill) is followed by a C or M on the same order with the same ts_event.
2. Per aggressor order: total T size == total F size of the resting orders it hit.
3. RTH volume, MBO vs Sierra .scid, every overlapping day (same market, same session bounds?).
4. Sierra stop proxy (3+ same-side aggressor orders in one millisecond) vs true elected stops.
5. Break fills: time-at-price of resting orders filled within 60 s after a first swing-level break, near the
   level (0..4 ticks beyond), vs the same for new 5-min extremes away from swing levels.
Writes out\verify.json
"""
import glob, json, os, sys
import numpy as np
import databento as db
from analyze_mbo import (rth_bounds, aggressor_orders, minute_bars, swing_levels, first_breaks,
                         control_extremes, med, share, NS)

HERE = os.path.dirname(os.path.abspath(__file__))
OUTD = os.path.join(HERE, "out")
RAW = os.environ.get("MBO_RAW", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "raw"))
SCID_DIR = os.environ.get("SIERRA_DATA", r"C:\SierraChart\Data")  # Sierra Chart .scid tick files for the volume check
res = {"encoding": {}, "agg_vs_fill": {}, "volume": {}, "proxy": {}, "break_fill_age": {}}

# ------------------------------------------------------------------ 1+2 on one busy day per market
for sym, day in (("ES", "20261105"), ("NQ", "20261125")):
    f = glob.glob(os.path.join(RAW, f"{sym}Z6", "*", f"glbx-mdp3-{day}.mbo.dbn.zst"))[0]
    a = db.DBNStore.from_file(f).to_ndarray()
    act = a["action"]; oid = a["order_id"].astype(np.int64); ts = a["ts_event"].astype(np.int64)
    Fm = np.flatnonzero(act == b"F")
    # the very next record for the same order id after each F (search forward within 50 records)
    ok = 0; nxt = {"C": 0, "M": 0, "F": 0, "other": 0, "none": 0}
    samp = Fm[np.random.default_rng(1).choice(len(Fm), min(200000, len(Fm)), replace=False)]
    for i in samp:
        hit = None
        for j in range(i + 1, min(i + 60, len(a))):
            if oid[j] == oid[i]:
                hit = j; break
        if hit is None:
            nxt["none"] += 1; continue
        k = act[hit].decode()
        if k in ("C", "M", "F") and ts[hit] == ts[i]:
            nxt[k] += 1
        else:
            nxt["other"] += 1
    res["encoding"][f"{sym}_{day}"] = {"fills_sampled": len(samp), **nxt}
    # T vs F totals per aggressor event: walk records, accumulate per current aggressor
    T = act == b"T"; F_ = act == b"F"
    sel = np.flatnonzero(T | F_)
    cur = -1; tq = {}; fq = {}
    tsz = a["size"].astype(np.int64)
    for i in sel:
        if act[i] == b"T":
            cur = (oid[i], ts[i]); tq[cur] = tq.get(cur, 0) + tsz[i]
        else:
            fq[cur] = fq.get(cur, 0) + tsz[i]
    keys = list(tq)
    eq = np.mean([tq[k] == fq.get(k, 0) for k in keys])
    res["agg_vs_fill"][f"{sym}_{day}"] = {"aggressor_events": len(keys), "T_size_equals_F_size": float(eq),
                                          "T_total": int(sum(tq.values())), "F_total": int(sum(fq.values()))}
    del a
    print("checked encoding", sym, day, res["encoding"][f"{sym}_{day}"], res["agg_vs_fill"][f"{sym}_{day}"], flush=True)

# ------------------------------------------------------------------ 3. volume vs Sierra scid
SREC = np.dtype([("dt", "<i8"), ("o", "<f4"), ("h", "<f4"), ("l", "<f4"), ("c", "<f4"),
                 ("n", "<u4"), ("v", "<u4"), ("bv", "<u4"), ("av", "<u4")])
EPOCH_US = 25569 * 86400 * 1_000_000
for sym, scid in (("ES", os.path.join(SCID_DIR, "ESZ26_FUT_CME.scid")), ("NQ", os.path.join(SCID_DIR, "NQZ26_FUT_CME.scid"))):
    mm = np.memmap(scid, dtype=SREC, mode="r", offset=56)
    for f in sorted(glob.glob(os.path.join(OUTD, f"{sym}_*.npz"))):
        day = os.path.basename(f)[3:11]
        t0, t1 = rth_bounds(day)
        z = np.load(f)
        tts = z["t_ts"].astype(np.int64); m = (tts >= t0) & (tts < t1)
        vm = int(z["t_sz"][m].sum())
        u0, u1 = t0 // 1000 + EPOCH_US, t1 // 1000 + EPOCH_US
        a_, b_ = np.searchsorted(mm["dt"], u0), np.searchsorted(mm["dt"], u1)
        vs = int(mm["v"][a_:b_].sum())
        res["volume"][f"{sym}_{day}"] = {"mbo": vm, "sierra": vs, "diff_pct": 100 * (vm - vs) / max(vs, 1)}
    print("volume", sym, {k: round(v["diff_pct"], 3) for k, v in res["volume"].items() if k.startswith(sym)}, flush=True)

# ------------------------------------------------------------------ 4+5 per day from replay tables
for sym in ("ES", "NQ"):
    P = {"groups3": 0, "groups3_with_stop": 0, "groups3_all_stop_event": 0, "stop_events": 0,
         "stop_events_in_groups3": 0}
    BF = {"brk": [], "ctl": []}
    EA = []                       # stop entry-age upper bounds (s); nan = entered before the day's first live add
    AB = {"stop": [], "all": []}  # time at price of resting orders filled (stop aggressors vs all)
    SH = {"brk": [], "ctl": []}   # (stop qty, all same-side aggressive qty) in [te, te+2 s]
    for f in sorted(glob.glob(os.path.join(OUTD, f"{sym}_*.npz"))):
        day = os.path.basename(f)[3:11]
        t0, t1 = rth_bounds(day)
        z = np.load(f)
        A = aggressor_orders(z, t0, t1)
        ts = A["ts"].astype(np.int64)
        inr = (ts >= t0) & (ts < t1)
        same_prev = np.r_[False, ts[1:] == ts[:-1]]
        stop = same_prev & (A["known"] == 0) & ((A["maxid"] - A["id"]) > 0)
        # entry time bracket: after the last live add with a smaller id
        ns_ = z["o_snap"] == 0
        ids_l = z["o_id"].astype(np.int64)[ns_]; t_l = z["o_tadd"].astype(np.int64)[ns_]
        oo = np.argsort(ids_l, kind="stable"); ids_l, t_l = ids_l[oo], t_l[oo]
        k = np.searchsorted(ids_l, A["id"][stop & inr], "right") - 1
        EA.append(np.where(k >= 0, (ts[stop & inr] - t_l[np.maximum(k, 0)]) / NS, np.nan))
        # absorption with time at price
        f_agg = z["f_agg"].astype(np.int64); fo_ = z["f_o"]; fts_ = z["f_ts"].astype(np.int64)
        fm_ = (fts_ >= t0) & (fts_ < t1) & (fo_ >= 0)
        isst = np.isin(f_agg, np.unique(A["id"][stop]))
        age_px = (fts_ - z["o_tpx"].astype(np.int64)[np.maximum(fo_, 0)]) / NS
        AB["stop"].append(age_px[fm_ & isst]); AB["all"].append(age_px[fm_])
        # proxy groups: consecutive aggressor orders, same millisecond, same side
        ms = ts // 1_000_000
        newg = np.r_[True, (ms[1:] != ms[:-1]) | (A["side"][1:] != A["side"][:-1])]
        g = np.cumsum(newg) - 1
        cnt = np.bincount(g); has_stop = np.bincount(g, weights=stop.astype(float)) > 0
        g_in = np.bincount(g, weights=inr.astype(float)) > 0
        big = (cnt >= 3) & g_in
        P["groups3"] += int(big.sum()); P["groups3_with_stop"] += int((big & has_stop).sum())
        # stop events (trigger + followers sharing a timestamp)
        ev = np.cumsum(~same_prev) - 1
        ev_has_stop = np.bincount(ev, weights=stop.astype(float)) > 0
        first_of_ev = np.flatnonzero(~same_prev)
        ev_in = inr[first_of_ev]
        P["stop_events"] += int((ev_has_stop & ev_in).sum())
        # is the stop event inside a proxy group of 3+?
        ev_group = g[first_of_ev]
        P["stop_events_in_groups3"] += int((ev_has_stop & ev_in & (cnt[ev_group] >= 3)).sum())
        # ---- break fills
        tts = z["t_ts"].astype(np.int64); tpx = z["t_px"]
        hi, lo = minute_bars(tts, tpx, t0, t1)
        levels = swing_levels(hi, lo, t0)
        brk = first_breaks(levels, tts, tpx)
        ctl = control_extremes(tts, tpx, t0, t1, levels)
        f_ts = z["f_ts"].astype(np.int64); f_o = z["f_o"]; f_px = z["f_px"]; f_sz = z["f_sz"]
        tpx_o = z["o_tpx"].astype(np.int64); osz = z["o_size0"]; oside = z["o_side"]
        okf = f_o >= 0
        f_ts, f_o, f_px, f_sz = f_ts[okf], f_o[okf], f_px[okf], f_sz[okf]
        a_side = A["side"]; a_qty = A["qty"]
        for evs, key in ((brk, "brk"), (ctl, "ctl")):
            for (te, kind, lev, j) in evs:
                if not (t0 <= te < t1 - 60 * NS):
                    continue
                sd = 0 if kind == 1 else 1
                w0, w1 = np.searchsorted(ts, [te, te + 2 * NS])
                msd = a_side[w0:w1] == sd
                SH[key].append((int(a_qty[w0:w1][msd & stop[w0:w1]].sum()), int(a_qty[w0:w1][msd].sum())))
                a_, b_ = np.searchsorted(f_ts, [te, te + 60 * NS])
                fo = f_o[a_:b_]; fp = f_px[a_:b_]
                # resting side hit by a break of a high = asks (side 1) at level .. level+4
                rs = 1 if kind == 1 else 0
                near = (oside[fo] == rs) & ((kind * (fp - lev)) >= 0) & ((kind * (fp - lev)) <= 4)
                ages = (f_ts[a_:b_][near] - tpx_o[fo[near]]) / NS
                BF[key].append(np.c_[ages, osz[fo[near]], f_sz[a_:b_][near]])
        print("  ", sym, day, flush=True)
    res["proxy"][sym] = P | {"share_groups3_with_stop": P["groups3_with_stop"] / max(P["groups3"], 1),
                             "share_stop_events_in_groups3": P["stop_events_in_groups3"] / max(P["stop_events"], 1)}
    out = {}
    for key in ("brk", "ctl"):
        X = np.concatenate(BF[key]) if BF[key] else np.zeros((0, 3))
        out[key] = {"fills": len(X), "age_med_s": med(X[:, 0]), "age_gt60": share(X[:, 0] > 60),
                    "age_lt1": share(X[:, 0] < 1), "size_med": med(X[:, 1]),
                    "contracts": int(X[:, 2].sum()) if len(X) else 0}
    res["break_fill_age"][sym] = out
    ea = np.concatenate(EA); fin = ea[np.isfinite(ea)]
    res.setdefault("stop_entry", {})[sym] = {
        "stops": len(ea), "entered_before_first_live_add_share": float(np.mean(~np.isfinite(ea))),
        "upper_bound_med_s": med(fin), "p10_s": float(np.percentile(fin, 10)), "p90_s": float(np.percentile(fin, 90)),
        "share_lt_10s": share(fin < 10), "share_lt_60s": share(fin < 60), "share_gt_1h": share(fin > 3600)}
    sa = np.concatenate(AB["stop"]); aa = np.concatenate(AB["all"])
    res.setdefault("absorb_at_price", {})[sym] = {
        "stop_fills": len(sa), "stop_age_med_s": med(sa), "stop_gt60": share(sa > 60), "stop_lt1": share(sa < 1),
        "all_fills": len(aa), "all_age_med_s": med(aa), "all_gt60": share(aa > 60), "all_lt1": share(aa < 1)}
    shr = {}
    for key in ("brk", "ctl"):
        X = np.array(SH[key], float)
        tot = X[:, 1].sum()
        shr[key] = {"events": len(X), "stop_share_of_same_side_aggr_volume": float(X[:, 0].sum() / tot) if tot else None,
                    "per_event_share_med": med(X[X[:, 1] > 0, 0] / X[X[:, 1] > 0, 1]),
                    "aggr_volume_med": med(X[:, 1]), "stop_qty_med": med(X[:, 0])}
    res.setdefault("stop_share_at_events", {})[sym] = shr
    print(sym, res["proxy"][sym], res["break_fill_age"][sym], res["stop_entry"][sym], res["absorb_at_price"][sym],
          shr, flush=True)

json.dump(res, open(os.path.join(OUTD, "verify.json"), "w"), indent=1, default=float)
print(json.dumps(res, indent=1, default=float))
