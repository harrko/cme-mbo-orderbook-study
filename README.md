# CME order-book study: E-mini S&P 500 and Nasdaq-100 futures (MBO)

This project was created with Claude Code. It rebuilds full-depth order books from CME market-by-order (MBO) data and studies how orders are placed, cancelled and filled: the same event-level data used to look for spoofing, layering and other order-book abuse.

- **Data:** Databento `GLBX.MDP3` `mbo` schema (CME MDP 3.0, nanosecond timestamps). ES December 2026 contract, 16 sessions; NQ December 2026, 8 sessions (November 2026).
- **Raw data is not included.** It is licensed market data; buy it from Databento to reproduce.
- **Built with AI assistance:** most of the code was written with Claude Code. I set the research questions, bought the data, asked for independent re-checks of the results and decided which ones to keep or withdraw.

## What it does

1. **Replay** (`replay.py`, `run_replay.py`): replays each session's add / modify / cancel / fill messages into per-order and per-level tables (order lifetime, time at price, how each order ended: filled, cancelled, part-filled then cancelled).
2. **Encoding checks** (`verify_mbo.py` → `out/verify.json`): confirms how the feed encodes trades and fills before trusting any result:
   - In a 200,000-fill sample per instrument, about 98% of fills (`F`) on a resting order are followed by a cancel or modify of the same order at the same timestamp, so those records are fills, not cancels.
   - The trade's order ID is the aggressor's own order; trade size equals fill size for 99.1% (ES) / 99.5% (NQ) of aggressor events.
3. **Volume reconciliation** (`out/verify.json`, `volume`): regular-session traded volume matches an independent feed (Sierra Chart tick data) exactly on 19 of 24 days, and within 0.03% on all 24.
4. **Hidden order behavior** (`analyze_mbo.py`, `stats_events.py`, `large_orders.py`, `tracking.py`, `episodes.py`):
   - **Triggered (elected) stop orders**, found from order IDs and timestamps: about 10,700 a day in ES and 10,100 in NQ. On validation, 99.8% have an ID older than the trigger and virtually all trade at or beyond the trigger price; 99% (ES) and 91% (NQ) are on the same side as the trigger.
   - **Iceberg orders** (repeated refills of a small displayed size at one price) and **large resting orders** that are moved or pulled before price reaches them.
5. **Real-time book reads** (`book_at.py`, `events_rt.py`): rebuilds the exact book at any timestamp, so every test uses only what was known at decision time.

## Look-ahead audit

An audit of my earlier results withdrew five apparent effects. Each one quietly used information that was only known later, for example:

- selecting orders by their final state (e.g. "rested at least 1 s");
- control groups filtered with structure that formed afterwards;
- measurement windows that ended at the outcome.

Rebuilding the tests from the live feed (`episodes.py`, `book_at.py`) removed every one. The same exact data also showed that a fill-detection rule from an earlier, less granular dataset was only about 55% precise in ES. Lesson: validate the data and the classifier before looking at results, and write test rules down before running them.

## Run it

```bash
pip install -r requirements.txt
python src/run_replay.py <raw_dir>   # replay all sessions -> src/out/*.npz (~6 GB RAM for a large NQ day)
MBO_RAW=<raw_dir> SIERRA_DATA=<sierra_data_dir> python src/verify_mbo.py   # encoding + volume checks -> out/verify.json
python src/analyze_mbo.py            # main statistics -> out/mbo_results.json
```

`book_at.py`'s gap events also need tables from a separate Sierra Chart depth study (set `SIX_OUT`); its other event types run without them.

`src/out/` holds the result files from my run (summary statistics only, no market data).
