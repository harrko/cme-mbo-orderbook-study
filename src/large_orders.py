r"""Large orders in ES / NQ from Databento MBO replay tables (out\{ES,NQ}_YYYYMMDD.npz, regular session only).

Event sets (all identified by order ID):
  LAO  large aggressive order: one aggressor order (all its prints in one matching event) of qty >= A
  LRO  large resting order: displayed size >= L, arrived at its price during RTH within NEAR ticks of the best,
       rested >= 1 s at that price
  ICE  iceberg: total filled > most ever displayed, total filled >= LICE
  OB   ICT order block on 1-min / 5-min bars (last opposite candle before a displacement candle), first retest
For each: stops (elected stop orders, from the same-event signature), what came before (activity percentile within
the day), what came after (signed forward moves, first passage +k / -k ticks), with day-clustered bootstrap CIs.
Signed = in the order's direction: buy aggressor / resting bid -> up is +.
Writes out\large_orders.json and out\lo_events_{sym}.npz
"""
import glob, json, os, sys
import numpy as np
import numba as nb
from analyze_mbo import rth_bounds, aggressor_orders, minute_bars, swing_levels, first_breaks, NS

HERE = os.path.dirname(os.path.abspath(__file__))
OUTD = os.path.join(HERE, "out")
TH = {"ES": {"lao": 50, "lao_big": 100, "lro": 50, "lro_big": 100, "ice": 25, "near": 10, "k": 4, "hold": 4},
      "NQ": {"lao": 20, "lao_big": 50, "lro": 20, "lro_big": 50, "ice": 10, "near": 20, "k": 8, "hold": 8}}
HZ = [10, 60, 300, 900]
rng = np.random.default_rng(11)


@nb.njit(cache=True)
def first_passage(mid, starts, dirs, k, wmax):
    """+1 if mid moves +k (signed) before -k within wmax seconds, -1 if the reverse, 0 if neither."""
    out = np.zeros(len(starts), np.int8)
    n = len(mid)
    for i in range(len(starts)):
        s = starts[i]
        if s < 0 or s >= n:
            continue
        m0 = mid[s]; d = dirs[i]
        for j in range(s + 1, min(s + wmax + 1, n)):
            x = (mid[j] - m0) * d
            if x >= k:
                out[i] = 1; break
            if x <= -k:
                out[i] = -1; break
    return out


def fwd(mid, secs, dirs, hz=HZ):
    """signed mid change (ticks) from second secs+1 to secs+1+h."""
    s = secs + 1
    res = np.full((len(secs), len(hz)), np.nan)
    for j, h in enumerate(hz):
        e = s + h
        ok = (s >= 0) & (e < len(mid))
        res[ok, j] = (mid[e[ok]] - mid[s[ok]]) * dirs[ok]
    return res


def back(mid, secs, dirs, w):
    s = secs; b = secs - w
    out = np.full(len(secs), np.nan); ok = b >= 0
    out[ok] = (mid[s[ok]] - mid[b[ok]]) * dirs[ok]
    return out


def boot(vals, days, B=600):
    vals = np.asarray(vals, float); days = np.asarray(days)
    ok = np.isfinite(vals)
    vals, days = vals[ok], days[ok]
    if len(vals) > 50000:
        B = 150
    if len(vals) < 5:
        return {"n": int(len(vals)), "mean": float(np.mean(vals)) if len(vals) else None, "ci": [None, None]}
    ud = np.unique(days); groups = [np.flatnonzero(days == d) for d in ud]
    ms = np.empty(B)
    for b in range(B):
        pick = rng.integers(0, len(ud), len(ud))
        ii = np.concatenate([groups[p] for p in pick])
        ms[b] = vals[ii].mean()
    return {"n": int(len(vals)), "mean": float(vals.mean()), "ci": [float(np.percentile(ms, 2.5)), float(np.percentile(ms, 97.5))]}


def summarize(E, key_days="day"):
    """E: dict of arrays for one event set."""
    if len(E["day"]) == 0:
        return {"n": 0}
    out = {"n": int(len(E["day"])), "per_day": float(len(E["day"]) / len(np.unique(E["day"])))}
    for j, h in enumerate(HZ):
        out[f"fwd_{h}s"] = boot(E["fwd"][:, j], E["day"])
    fp = E["fp"].astype(float)
    out["fp_up_first"] = boot((fp == 1).astype(float), E["day"])
    out["fp_down_first"] = boot((fp == -1).astype(float), E["day"])
    out["back_300s"] = boot(E["back300"], E["day"])
    out["act60_pct_mean"] = boot(E["act60"], E["day"])
    out["act300_pct_mean"] = boot(E["act300"], E["day"])
    out["vol300_pct_mean"] = boot(E["volat300"], E["day"])
    out["share_after_quiet_60s"] = float(np.mean(E["act60"] < 0.2))
    out["share_after_surge_60s"] = float(np.mean(E["act60"] > 0.8))
    return out


def pct_rank(sorted_all, vals):
    return np.searchsorted(sorted_all, vals, "right") / max(len(sorted_all), 1)


def run(sym):
    T = TH[sym]
    files = sorted(glob.glob(os.path.join(OUTD, f"{sym}_*.npz")))
    keys = ["day", "fwd", "fp", "back300", "act60", "act300", "volat300"]
    sets = {nm: {k: [] for k in keys} for nm in ("lao", "base_agg", "rand", "lro_arrive", "lro_end_filled",
                                                  "lro_end_pulled", "lro_touch", "ice_end", "ob1", "ob1_ctl",
                                                  "ob5", "ob5_ctl")}
    extra = {nm: [] for nm in ("lao", "lro", "ice", "ob1", "ob1_ctl", "ob5", "ob5_ctl")}
    tot = {"stop_qty": 0, "stop_qty_into_lro": 0, "stop_qty_into_ice": 0, "fill_qty": 0, "fill_qty_lro": 0,
           "fill_qty_ice": 0}
    for di, f in enumerate(files):
        day = os.path.basename(f)[3:11]
        z = np.load(f)
        day0 = int(z["day0"]); t0, t1 = rth_bounds(day)
        s0, s1 = (t0 - day0) // NS, (t1 - day0) // NS
        bb = z["s_bb"].astype(float); ba = z["s_ba"].astype(float)
        ok = (z["s_bb"] >= 0) & (z["s_ba"] < 160000) & (z["s_ba"] > z["s_bb"])
        mid = np.where(ok, (bb + ba) / 2, np.nan)
        # forward-fill gaps
        idx = np.where(ok, np.arange(len(mid)), 0); np.maximum.accumulate(idx, out=idx); mid = mid[idx]
        # ---------------- activity per second
        tts = z["t_ts"].astype(np.int64); tpx = z["t_px"]; tsz = z["t_sz"].astype(np.int64)
        tsec = np.clip((tts - day0) // NS, 0, 86399)
        vol_s = np.bincount(tsec, weights=tsz, minlength=86400)
        cum = np.r_[0, np.cumsum(vol_s)]
        absd = np.r_[0, np.abs(np.diff(mid))]; cumd = np.r_[0, np.cumsum(absd)]
        rs = np.arange(s0 + 300, s1)
        all60 = np.sort(cum[rs] - cum[rs - 60]); all300 = np.sort(cum[rs] - cum[rs - 300])
        allv300 = np.sort(cumd[rs] - cumd[rs - 300])

        def context(secs):
            secs = np.clip(secs, 300, 86399)
            return (pct_rank(all60, cum[secs] - cum[secs - 60]), pct_rank(all300, cum[secs] - cum[secs - 300]),
                    pct_rank(allv300, cumd[secs] - cumd[secs - 300]))

        def add(nm, secs, dirs, extra_rows=None):
            secs = np.asarray(secs, np.int64); dirs = np.asarray(dirs, float)
            if len(secs) == 0:
                return
            a60, a300, v300 = context(secs)
            S = sets[nm]
            S["day"].append(np.full(len(secs), di)); S["fwd"].append(fwd(mid, secs, dirs))
            S["fp"].append(first_passage(mid, secs + 1, dirs, float(T["k"]), 900))
            S["back300"].append(back(mid, secs, dirs, 300))
            S["act60"].append(a60); S["act300"].append(a300); S["volat300"].append(v300)

        # ---------------- stops (same-event signature)
        A = aggressor_orders(z, t0, t1)
        ats = A["ts"].astype(np.int64)
        same_prev = np.r_[False, ats[1:] == ats[:-1]]
        stop = same_prev & (A["known"] == 0) & ((A["maxid"] - A["id"]) > 0)
        grp = np.cumsum(~same_prev) - 1
        stop_q_grp = np.bincount(grp, weights=np.where(stop, A["qty"], 0))
        stop_n_grp = np.bincount(grp, weights=stop.astype(float))
        a_inr = (ats >= t0) & (ats < t1) & (A["side"] < 2)    # side 2 = unknown aggressor (rare)
        asec = (ats - day0) // NS
        adir = np.where(A["side"] == 0, 1.0, -1.0)
        stop_ids = np.unique(A["id"][stop])
        # stop qty per side, cumulative, for "stops in the next N seconds"
        st_t = {sd: ats[stop & (A["side"] == sd)] for sd in (0, 1)}
        st_c = {sd: np.r_[0, np.cumsum(A["qty"][stop & (A["side"] == sd)])] for sd in (0, 1)}

        def stops_between(sd, ta, tb):
            a_, b_ = np.searchsorted(st_t[sd], ta), np.searchsorted(st_t[sd], tb)
            return st_c[sd][b_] - st_c[sd][a_]

        # ---------------- swing levels and their first-break times
        hi, lo = minute_bars(tts, tpx, t0, t1)
        levels = swing_levels(hi, lo, t0)
        brk = first_breaks(levels, tts, tpx)
        lev_arr = np.array([l[0] for l in levels], np.int64) if levels else np.zeros(0, np.int64)
        lev_conf = np.array([l[1] for l in levels], np.int64) if levels else np.zeros(0, np.int64)
        lev_kind = np.array([l[2] for l in levels], np.int64) if levels else np.zeros(0, np.int64)
        lev_brk = np.full(len(levels), np.iinfo(np.int64).max, np.int64)
        bmap = {(int(b[2]), int(b[1])): int(b[0]) for b in brk}
        for i_, l in enumerate(levels):
            lev_brk[i_] = bmap.get((int(l[0]), int(l[2])), np.iinfo(np.int64).max)
        brk_times = {(int(b[0]), int(b[1])) for b in brk}

        def in_stop_pool(px, side, t):
            """resting bid within 0..4 ticks BELOW an unbroken swing low (sell-stop pool), ask within 0..4 above a
            swing high (buy-stop pool), at time t."""
            if len(lev_arr) == 0:
                return False
            act = (lev_conf <= t) & (lev_brk > t)
            if side == 0:
                m = act & (lev_kind == -1) & (lev_arr - px >= 0) & (lev_arr - px <= 4)
            else:
                m = act & (lev_kind == 1) & (px - lev_arr >= 0) & (px - lev_arr <= 4)
            return bool(m.any())

        # ================================================================ LAO
        lao = a_inr & (A["qty"] >= T["lao"])
        li = np.flatnonzero(lao)
        add("lao", asec[li], adir[li])
        for i in li:
            g = grp[i]
            # stops elected AFTER this order in the same event (it triggered them), and same-side stops in 2 s
            foll = stop_q_grp[g] - (A["qty"][i] if stop[i] else 0)
            foll_n = stop_n_grp[g] - (1 if stop[i] else 0)
            nxt = stops_between(int(A["side"][i]), ats[i] + 1, ats[i] + 2 * NS)
            kind = 1 if A["side"][i] == 0 else -1
            extra["lao"].append((di, int(A["qty"][i]), int(A["side"][i]), bool(stop[i]), float(foll), float(foll_n),
                                 float(nxt), (int(ats[i]), kind) in brk_times, int(A["pmax"][i] - A["pmin"][i]),
                                 bool(A["known"][i])))
        # baseline: random small aggressor orders (1-4 lots) and random times
        small = np.flatnonzero(a_inr & (A["qty"] <= 4))
        if len(small):
            pick = rng.choice(small, min(len(small), 20000), replace=False)
            add("base_agg", asec[pick], adir[pick])
        rsec = rng.integers(s0 + 300, s1 - 900, 3000)
        add("rand", rsec, rng.choice([-1.0, 1.0], len(rsec)))

        # ================================================================ LRO
        omax = z["o_max"]; otpx = z["o_tpx"].astype(np.int64); otend = z["o_tend"].astype(np.int64)
        oend = z["o_end"]; ocur = z["o_curpx"]; oside = z["o_side"]; ofilled = z["o_filled"]
        tend_eff = np.where(oend == 0, t1, otend)
        cand = ((omax >= T["lro"]) & (otpx >= t0) & (otpx < t1 - 60 * NS) & (z["o_dpx"] <= T["near"])
                & ((tend_eff - otpx) >= NS))
        ci = np.flatnonzero(cand)
        # fills per order -> stop share of each LRO's fills
        f_o = z["f_o"]; f_agg = z["f_agg"].astype(np.int64); f_sz = z["f_sz"].astype(np.int64)
        f_ts = z["f_ts"].astype(np.int64); f_px = z["f_px"]
        fm = (f_ts >= t0) & (f_ts < t1) & (f_o >= 0)
        is_stop_fill = np.isin(f_agg, stop_ids)
        fq_all = np.bincount(f_o[fm], weights=f_sz[fm], minlength=len(omax))
        fq_stop = np.bincount(f_o[fm & is_stop_fill], weights=f_sz[fm & is_stop_fill], minlength=len(omax))
        tot["stop_qty"] += int(f_sz[fm & is_stop_fill].sum()); tot["fill_qty"] += int(f_sz[fm].sum())
        tot["stop_qty_into_lro"] += int(fq_stop[ci].sum()); tot["fill_qty_lro"] += int(fq_all[ci].sum())
        # control for stop-pool placement: ordinary resting orders near the touch
        ctl = np.flatnonzero((omax < T["lro"]) & (otpx >= t0) & (otpx < t1 - 60 * NS) & (z["o_dpx"] <= T["near"])
                             & ((tend_eff - otpx) >= NS))
        ctl = rng.choice(ctl, min(len(ctl), 3000), replace=False) if len(ctl) else ctl
        ctl_pool = [in_stop_pool(int(ocur[j]), int(oside[j]), int(otpx[j])) for j in ctl]
        arr_secs, arr_dirs, end_f, end_p, tch = [], [], [], [], []
        for j in ci:
            p = int(ocur[j]); sd = int(oside[j]); d = 1.0 if sd == 0 else -1.0
            a_, b_ = np.searchsorted(tts, otpx[j]), np.searchsorted(tts, tend_eff[j], "right")
            seg = tpx[a_:b_]
            if sd == 0:
                tmask = seg <= p; appr = (seg <= p + 2).any() if len(seg) else False
            else:
                tmask = seg >= p; appr = (seg >= p - 2).any() if len(seg) else False
            touched = bool(tmask.any())
            t_touch = int(tts[a_ + np.argmax(tmask)]) if touched else -1
            # hold / break after the first touch (trades, up to 15 min)
            hold = 0
            if touched:
                c_, e_ = a_ + int(np.argmax(tmask)), np.searchsorted(tts, t_touch + 900 * NS)
                s2 = tpx[c_:e_]
                if sd == 0:
                    hb = np.flatnonzero(s2 >= p + T["hold"]); bk = np.flatnonzero(s2 <= p - 1)
                else:
                    hb = np.flatnonzero(s2 <= p - T["hold"]); bk = np.flatnonzero(s2 >= p + 1)
                fh = hb[0] if len(hb) else 1 << 40; fb = bk[0] if len(bk) else 1 << 40
                hold = 1 if fh < fb else (-1 if fb < fh else 0)
            pulled = (oend[j] == 2) and (not touched) and bool(appr)
            pool = in_stop_pool(p, sd, int(otpx[j]))
            life = (tend_eff[j] - otpx[j]) / NS
            extra["lro"].append((di, int(omax[j]), sd, int(oend[j]), int(ofilled[j]), touched, hold, pulled, pool,
                                 float(fq_stop[j]), float(fq_all[j]), life, int(z["o_dpx"][j]),
                                 int(z["o_pxchg"][j]), int(z["o_nmod"][j])))
            arr_secs.append((otpx[j] - day0) // NS); arr_dirs.append(d)
            if oend[j] == 1:
                end_f.append(((otend[j] - day0) // NS, d))
            if pulled:
                end_p.append(((otend[j] - day0) // NS, d))
            if touched:
                tch.append(((t_touch - day0) // NS, d))
        # baseline for the hold/break rule: the best bid / best ask at random times, same rule from that moment
        for rs_ in rng.integers(s0 + 60, s1 - 900, 400):
            tt0 = day0 + int(rs_) * NS
            c_ = np.searchsorted(tts, tt0); e_ = np.searchsorted(tts, tt0 + 900 * NS); s2 = tpx[c_:e_]
            for sd in (0, 1):
                p = int(z["s_bb"][rs_]) if sd == 0 else int(z["s_ba"][rs_])
                if sd == 0:
                    hb = np.flatnonzero(s2 >= p + T["hold"]); bk = np.flatnonzero(s2 <= p - 1)
                else:
                    hb = np.flatnonzero(s2 <= p - T["hold"]); bk = np.flatnonzero(s2 >= p + 1)
                fh = hb[0] if len(hb) else 1 << 40; fb = bk[0] if len(bk) else 1 << 40
                extra.setdefault("hold_base", []).append(1 if fh < fb else (-1 if fb < fh else 0))
        add("lro_arrive", arr_secs, arr_dirs)
        if end_f:
            add("lro_end_filled", [x[0] for x in end_f], [x[1] for x in end_f])
        if end_p:
            add("lro_end_pulled", [x[0] for x in end_p], [x[1] for x in end_p])
        if tch:
            add("lro_touch", [x[0] for x in tch], [x[1] for x in tch])
        extra.setdefault("lro_ctl_pool", []).extend(ctl_pool)

        # ================================================================ icebergs
        ice = np.flatnonzero((ofilled > omax) & (ofilled >= T["ice"]) & (otpx >= t0) & (otpx < t1 - 60 * NS)
                             & (oend > 0) & (otend < t1))
        tot["stop_qty_into_ice"] += int(fq_stop[ice].sum()); tot["fill_qty_ice"] += int(fq_all[ice].sum())
        e_secs, e_dirs = [], []
        for j in ice:
            sd = int(oside[j]); d = 1.0 if sd == 0 else -1.0; p = int(ocur[j])
            extra["ice"].append((di, int(ofilled[j]), int(omax[j]), sd, int(oend[j]), float(fq_stop[j]),
                                 float(fq_all[j]), (otend[j] - otpx[j]) / NS, in_stop_pool(p, sd, int(otpx[j]))))
            e_secs.append((otend[j] - day0) // NS); e_dirs.append(d)
        add("ice_end", e_secs, e_dirs)

        # ================================================================ ICT order blocks (1-min and 5-min)
        all_ice = np.flatnonzero((ofilled > omax) & (oend > 0))
        ice_set = np.zeros(len(omax), bool); ice_set[all_ice] = True
        lro_all = np.flatnonzero((omax >= T["lro"]) & ((tend_eff - otpx) >= NS))
        for width, nm in ((60, "ob1"), (300, "ob5")):
            nbar = int((t1 - t0) // (width * NS))
            edges = t0 + np.arange(nbar + 1) * width * NS
            ix = np.searchsorted(tts, edges)
            O = np.full(nbar, np.nan); C = np.full(nbar, np.nan); Hh = np.full(nbar, np.nan); Ll = np.full(nbar, np.nan)
            for b in range(nbar):
                if ix[b + 1] > ix[b]:
                    seg = tpx[ix[b]:ix[b + 1]]
                    O[b], C[b], Hh[b], Ll[b] = seg[0], seg[-1], seg.max(), seg.min()
            body = np.abs(C - O)
            for b in range(21, nbar - 1):
                mb = np.nanmean(body[b - 20:b])
                if not np.isfinite(mb) or mb <= 0 or not np.isfinite(C[b]):
                    continue
                for direc in (1, -1):
                    disp = (direc * (C[b] - O[b]) >= 2 * mb) and ((C[b] > Hh[b - 1]) if direc == 1 else (C[b] < Ll[b - 1]))
                    normal = (direc * (C[b] - O[b]) > 0) and (body[b] < mb)
                    if not (disp or normal):
                        continue
                    # last opposite candle among the 3 before
                    jj = [q for q in range(b - 3, b) if np.isfinite(C[q]) and direc * (C[q] - O[q]) < 0]
                    if not jj:
                        continue
                    q = jj[-1]; zlo, zhi = Ll[q], Hh[q]
                    if direc == 1 and not C[b] > zhi:
                        continue
                    if direc == -1 and not C[b] < zlo:
                        continue
                    ts_from = edges[b + 1]; ts_to = min(ts_from + 120 * 60 * NS, t1)
                    a_, b_ = np.searchsorted(tts, ts_from), np.searchsorted(tts, ts_to)
                    seg = tpx[a_:b_]
                    hit = np.flatnonzero(seg <= zhi) if direc == 1 else np.flatnonzero(seg >= zlo)
                    if not len(hit):
                        continue
                    k0 = a_ + hit[0]; tr = int(tts[k0])
                    # reaction: hold = trades HOLD ticks beyond the zone's near edge in the OB direction first,
                    # break = trades 1 tick beyond the far edge first (within 60 min)
                    e_ = np.searchsorted(tts, tr + 3600 * NS); s2 = tpx[k0:e_]
                    if direc == 1:
                        hb = np.flatnonzero(s2 >= zhi + T["hold"]); bk = np.flatnonzero(s2 <= zlo - 1)
                    else:
                        hb = np.flatnonzero(s2 <= zlo - T["hold"]); bk = np.flatnonzero(s2 >= zhi + 1)
                    fh = hb[0] if len(hb) else 1 << 40; fb = bk[0] if len(bk) else 1 << 40
                    hold = 1 if fh < fb else (-1 if fb < fh else 0)
                    # large resting orders on the defending side inside the zone at the retest
                    sdef = 0 if direc == 1 else 1
                    m = lro_all[(oside[lro_all] == sdef) & (otpx[lro_all] <= tr) & (tend_eff[lro_all] > tr)
                                & (ocur[lro_all] >= zlo) & (ocur[lro_all] <= zhi)]
                    # iceberg and stop activity in the zone in the 5 min after the retest
                    a2, b2 = np.searchsorted(f_ts, tr), np.searchsorted(f_ts, tr + 300 * NS)
                    fz = (f_px[a2:b2] >= zlo) & (f_px[a2:b2] <= zhi) & (f_o[a2:b2] >= 0)
                    ice_vol = int(f_sz[a2:b2][fz & ice_set[np.maximum(f_o[a2:b2], 0)]].sum())
                    zone_vol = int(f_sz[a2:b2][fz].sum())
                    st_q = float(stops_between(1 if direc == 1 else 0, tr, tr + 300 * NS))
                    rsec = (tr - day0) // NS
                    rel5 = (z["s_b5"][rsec] if direc == 1 else z["s_a5"][rsec])
                    key = nm if disp else nm + "_ctl"
                    extra[key].append((di, direc, hold, len(m), int(omax[m].sum()) if len(m) else 0, ice_vol, zone_vol,
                                       st_q, float(rel5), int(zhi - zlo), (tr - ts_from) / NS / 60))
                    add(key, [rsec], [float(direc)])
        print(f"  {sym} {day}: LAO {len(li)}  LRO {len(ci)}  ICE {len(ice)}", flush=True)

    # ============================================================================ aggregate
    R = {"thresholds": T, "days": len(files), "totals": tot}
    S = {}
    for nm, d in sets.items():
        if not d["day"]:
            S[nm] = {k: np.zeros(0) for k in keys}; continue
        S[nm] = {k: np.concatenate(v) for k, v in d.items()}
    for nm in sets:
        R[nm] = summarize(S[nm])
    # ---- LAO details
    X = np.array(extra["lao"], float) if extra["lao"] else np.zeros((0, 10))
    if len(X):
        qty = X[:, 1]; big = qty >= T["lao_big"]
        R["lao_detail"] = {
            "n": int(len(X)), "n_big": int(big.sum()), "qty_med": float(np.median(qty)), "qty_p90": float(np.percentile(qty, 90)),
            "qty_max": float(qty.max()), "is_elected_stop": float(np.mean(X[:, 3] > 0)),
            "elects_stops_same_event": float(np.mean(X[:, 5] > 0)), "elected_stop_qty_mean": float(np.mean(X[:, 4])),
            "elects_stops_same_event_big": float(np.mean(X[big, 5] > 0)) if big.any() else None,
            "same_side_stops_next_2s_any": float(np.mean(X[:, 6] > 0)),
            "same_side_stops_next_2s_mean": float(np.mean(X[:, 6])),
            "first_break_of_swing_level": float(np.mean(X[:, 7] > 0)),
            "multi_level_sweep": float(np.mean(X[:, 8] > 0)), "was_resting_before": float(np.mean(X[:, 9] > 0)),
        }
        La = S["lao"]
        sub = {}
        for lab, m in (("with_stops", X[:, 5] > 0), ("no_stops", X[:, 5] == 0), ("swing_break", X[:, 7] > 0),
                       ("big", big), ("after_quiet", La["act60"] < 0.2), ("after_surge", La["act60"] > 0.8)):
            sub[lab] = {"n": int(m.sum()), "fwd_60s": boot(La["fwd"][m, 1], La["day"][m]),
                        "fwd_300s": boot(La["fwd"][m, 2], La["day"][m]), "fwd_900s": boot(La["fwd"][m, 3], La["day"][m]),
                        "fp_up_first": boot((La["fp"][m] == 1).astype(float), La["day"][m]),
                        "fp_down_first": boot((La["fp"][m] == -1).astype(float), La["day"][m])}
        R["lao_sub"] = sub
    # ---- LRO details
    Y = np.array(extra["lro"], float) if extra["lro"] else np.zeros((0, 15))
    if len(Y):
        big = Y[:, 1] >= T["lro_big"]; touched = Y[:, 5] > 0
        R["lro_detail"] = {
            "n": int(len(Y)), "per_day": float(len(Y) / len(files)), "n_big": int(big.sum()),
            "size_med": float(np.median(Y[:, 1])), "life_med_s": float(np.median(Y[:, 11])),
            "fully_filled": float(np.mean(Y[:, 3] == 1)), "part_filled_then_cancelled": float(np.mean(Y[:, 3] == 3)),
            "cancelled_unfilled": float(np.mean(Y[:, 3] == 2)), "open_at_close": float(np.mean(Y[:, 3] == 0)),
            "any_fill": float(np.mean(Y[:, 4] > 0)), "touched": float(np.mean(touched)),
            "pulled_on_approach": float(np.mean(Y[:, 7] > 0)),
            "hold_given_touch": float(np.mean(Y[touched, 6] == 1)) if touched.any() else None,
            "break_given_touch": float(np.mean(Y[touched, 6] == -1)) if touched.any() else None,
            "hold_given_touch_big": float(np.mean(Y[touched & big, 6] == 1)) if (touched & big).any() else None,
            "in_stop_pool": float(np.mean(Y[:, 8] > 0)),
            "ctl_in_stop_pool": float(np.mean(extra["lro_ctl_pool"])) if extra["lro_ctl_pool"] else None,
            "stop_share_of_lro_fills": float(Y[:, 9].sum() / max(Y[:, 10].sum(), 1)),
            "repriced": float(np.mean(Y[:, 13] > 0)), "dist_med": float(np.median(Y[:, 12])),
            "share_improving_best": float(np.mean(Y[:, 12] < 0)),
            "baseline_hold_random_best": float(np.mean(np.array(extra["hold_base"]) == 1)) if extra.get("hold_base") else None,
            "baseline_break_random_best": float(np.mean(np.array(extra["hold_base"]) == -1)) if extra.get("hold_base") else None,
        }
        # baseline hold rate: touches of the best price at random times (same rule), via first passage +hold/-1
        Lt = S["lro_touch"]
        R["lro_touch_fp"] = {"up_first": boot((Lt["fp"] == 1).astype(float), Lt["day"]) if len(Lt["day"]) else None}
    Z = np.array(extra["ice"], float) if extra["ice"] else np.zeros((0, 9))
    if len(Z):
        R["ice_detail"] = {"n": int(len(Z)), "per_day": float(len(Z) / len(files)), "total_med": float(np.median(Z[:, 1])),
                           "total_p90": float(np.percentile(Z[:, 1], 90)), "total_max": float(Z[:, 1].max()),
                           "display_med": float(np.median(Z[:, 2])), "life_med_s": float(np.median(Z[:, 7])),
                           "fully_filled": float(np.mean(Z[:, 4] == 1)),
                           "stop_share_of_fills": float(Z[:, 5].sum() / max(Z[:, 6].sum(), 1)),
                           "in_stop_pool": float(np.mean(Z[:, 8] > 0))}
    for nm in ("ob1", "ob1_ctl", "ob5", "ob5_ctl"):
        W = np.array(extra[nm], float) if extra[nm] else np.zeros((0, 11))
        if len(W):
            R[nm + "_detail"] = {"n": int(len(W)), "hold": float(np.mean(W[:, 2] == 1)), "break": float(np.mean(W[:, 2] == -1)),
                                 "lro_in_zone_share": float(np.mean(W[:, 3] > 0)), "lro_in_zone_mean": float(W[:, 3].mean()),
                                 "iceberg_vol_share_of_zone_vol": float(W[:, 5].sum() / max(W[:, 6].sum(), 1)),
                                 "stop_qty_5min_mean": float(W[:, 7].mean()), "zone_ticks_med": float(np.median(W[:, 9])),
                                 "minutes_to_retest_med": float(np.median(W[:, 10])),
                                 "hold_if_lro_present": float(np.mean(W[W[:, 3] > 0, 2] == 1)) if (W[:, 3] > 0).any() else None,
                                 "hold_if_no_lro": float(np.mean(W[W[:, 3] == 0, 2] == 1)) if (W[:, 3] == 0).any() else None,
                                 "n_lro_present": int((W[:, 3] > 0).sum())}
    np.savez_compressed(os.path.join(OUTD, f"lo_events_{sym}.npz"),
                        **{f"{nm}_{k}": v for nm, d in S.items() for k, v in d.items()},
                        **{f"x_{nm}": np.array(v, float) for nm, v in extra.items()
                           if nm not in ("lro_ctl_pool", "hold_base")})
    return R


if __name__ == "__main__":
    syms = sys.argv[1:] or ["ES", "NQ"]
    p = os.path.join(OUTD, "large_orders.json")
    res = json.load(open(p)) if os.path.exists(p) else {}
    for s in syms:
        res[s] = run(s)
        json.dump(res, open(p, "w"), indent=1, default=float)
    print(json.dumps(res, indent=1, default=float)[:6000])
