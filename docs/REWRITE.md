# Trading rewrite brief (Greg, Dec 15 2026)

Goal: one clean, shared core for everything trading: bots, strategies, backtests, the nightly search and the pipeline.
NOT from scratch. Every bot and strategy that is running or in the pipeline keeps working. Nothing we learned is lost.

## Hard rules
- Paper only. Never touch IBKR live, never place a real-money order. No bot code changes on lab03 during market hours
  (6:30am-1pm PT weekdays). Never print, commit or copy secrets (.env, keys, tokens); mask account numbers.
- Do not delete or overwrite anything on lab03 or burrow. All work happens in this repo on a branch `rewrite`.
  Ask Greg before any push to main, any deploy, any cron change.
- Phase 0 is read-only on the lab machines.
- Behaviour first: a moved bot must make the same decisions as the old one before the old one is retired.

## Phase 0: collect what is actually running (read-only)
The repo is NOT the truth. 64 Workshop updates (lab-inbox `updates/*.sh`, heredocs) patched code straight onto lab03,
and burrow has its own drifted copies.
1. `ssh lab03` and `ssh burrow` (read-only): copy every .py/.sh under ~/projects/ml-trading, ~/projects/paper-state/*/run.sh,
   ~/research, ~/spy_night.py, plus `crontab -l` and systemd unit files, into `as-running/lab03/` and `as-running/burrow/`.
   Skip .env, state with keys, venvs, data and logs. If ssh is not available, stop and tell Greg (Claude will send a Workshop update instead).
2. Commit, tag `as-running-2026-12-15`. Write `docs/INVENTORY.md`: every file, what it does, who calls it (cron/systemd),
   and its fate: keep / merge / archive / delete, with the reason.
3. Read lab-inbox: `pipeline/README.md`, `pipeline/seats/`, `pipeline/kit-gaps.md`, `pipeline/tried.md`, `research/night/`,
   `research/families/` (+ README contract, gate, approved.json), `updates/` (the history of every fix and why).
Stop and show Greg the inventory before Phase 1.

## Must be ported intact (hard-won fixes; keep their tests)
- broker.py: fills confirmed from the broker's real positions, never from status text (the $8k incident).
- risk_guard.py, loss_guard.py, ibkr_guard.py, ib_autofix.py, preflight.py: unclaimed-position close, daily loss limits,
  morning order test, pause never blocks exits.
- desk_exec.py: credit sign + minimum credit floor (update 169). monday_drift_bot.py: market order at the open (update 136).
- sizing.py (loss budget, 40% notional cap, quarter Kelly), market_events.py (through 2027), bot_truth / bot_health.
- The research rules: study months vs locked months, ONE blind look, the rising bar, shuffle before a look,
  `verify_six.py` and its ledger format, family gate + sha256 approval, plug-ins cannot see the future by construction.
- All data on burrow/lab03, all trade logs, state files, history.json, tickets: untouched.

## Known waste
- `src/ml` (old regression/RL experiments): archive; the friend's Dyna-Q moves to its own folder.
- proving_ground.py (replaced by the pipeline), *.bak files.
- Eight separate backtesters with their own fill logic (orb, straddle, condor, options_search, crypto, portfolio,
  spy_night, overnight): one engine.
- Duplicate modules across repo / lab03 / burrow. Heredoc updates as the deploy method.

## Target shape (propose in `docs/ARCHITECTURE.md`, get Greg's OK, then build)
`core/` data (one loader + cache for minute bars, daily, option chains, crypto), brokers (Alpaca, IBKR, fake), risk,
sizing, events, ledger. `engine/` ONE backtester: shares and options, multi-leg (spreads, condors, strikes by delta,
mid-trade legs), multi-day holds, two symbols, real costs; fast enough for ~30 runs at once on a 9950X.
`strategies/` one interface used by BOTH the backtest and the live bot, so they cannot drift.
`search/` nightly search, gate, six checks, blind look; Claude's review moves to just before the blind look;
simplicity rule (scores within ~10%: fewer settings wins). `bots/` thin runners. `tests/` everything above.
Deploy = `git pull` + a small install script per machine; Workshop updates only trigger it.

## Phases after 0
1. Architecture doc + migration plan → Greg approves.
2. Core + engine, with tests that reproduce the old backtesters' numbers on the same data (state any differences and why).
3. Port strategies and the search; re-run a known night and match its results.
4. Bots one at a time: new one runs in shadow (decides, logs, sends no orders) beside the old for 5 trading days;
   compare decisions daily; Greg OKs the switch; old file retired (still in the tag).
5. Update `kit-gaps.md` (16 stuck tickets should become buildable), the seat manuals and the family contract.
Keep `docs/REWRITE-LOG.md`: what was done, what is next, open questions. Each session starts by reading it.

## Engineering standards (required; Greg, Dec 17: "foundationally as perfect as possible")
Scope: code and architecture only. Greg supplies data and external services; design clean interfaces for them.
These are acceptance criteria. `docs/ARCHITECTURE.md` must say how each one is met; a phase is not done until its are.

### Correctness
1. **Money is exact.** Prices, quantities and P&L use Decimal or integer cents/ticks at every boundary that touches
   orders, fills or ledgers. Floats only inside vectorised research maths, converted at one named boundary.
2. **Time is explicit.** Every timestamp is timezone-aware (store UTC, convert at the edges; market logic in
   America/New_York). One injectable clock; no `datetime.now()` outside it, so any run can be replayed.
3. **No lookahead by construction.** Strategies only ever receive data up to the current bar through one API; the engine,
   not the strategy, enforces it. A test feeds future-poisoned data and proves results do not change.
4. **Determinism.** Same code + same data + same config + same seed = byte-identical ledger. Every random draw takes an
   explicit seed. CI runs a backtest twice and diffs.
5. **Fail closed.** Unknown state, stale data, a missing price or an unconfirmed fill means no new orders and an alert,
   never a guess. Exits are never blocked. No bare `except`, no silently swallowed errors.
6. **Idempotent orders.** Every order carries a client order id derived from (bot, day, intent); re-running a minute or
   restarting mid-trade can never double-place. Position truth always comes from the broker, reconciled every run.

### Architecture
7. **One direction of dependencies:** `core` ← `engine` ← `strategies` ← `search` / `bots`. Nothing imports upward; an
   import-linter rule enforces it in CI. No module-level side effects, no global mutable state.
8. **Ports and adapters.** Broker, data source, clock, notifier and storage are interfaces (Protocols) with real and fake
   implementations. A strategy cannot tell whether it is in a backtest, shadow or live; only the adapters differ.
9. **One strategy contract**, versioned: typed inputs, typed order intents out, declared parameters with ranges, declared
   data needs. Pure decision functions; all state passed in and returned, so state is serialisable and restartable.
10. **Typed configuration**, validated at start-up (pydantic or dataclasses + validation), one schema per bot/search;
    no magic numbers in code, no reading environment variables outside the config module. Secrets only from env files,
    never logged; a test greps the logs fixture for key-shaped strings.
11. **Events, not prints.** An append-only, structured (JSON lines) event log per run: decisions, orders, fills, risk
    actions, each with run id, strategy version and config hash. Trade ledgers and the app's views are derived from it.
12. **Risk is a layer, not a habit.** Every order intent passes one pre-trade risk gate (per-trade, per-bot, per-day and
    whole-account limits; exposure summed across all bots). Bots cannot call a broker except through it. Kill switch
    is one flag checked there.
13. **Realistic fills live in one model:** bid/ask, size-dependent slippage, partial fills, fees, option multiplier,
    early-close days. Calibrated against the bots' real fills (existing sim_calibration / sim_check_real); the
    calibration report is a test artefact.
14. **Provenance on every result.** Each backtest and each night writes a manifest: git commit, data fingerprint
    (hash of the inputs it read), config hash, engine version, seed, wall time. A result without a manifest is rejected
    by the six-checks tool.
15. **Experiment registry.** Every version ever run is appended to one registry (SQLite/Parquet) with its manifest and
    scores; the blind-look bar and the shuffle's "how many were tried" read from it, not from memory. Locked months are
    physically unreadable to search code without a single audited function that logs each look.

### Performance
16. **Measure first.** A benchmark suite (pytest-benchmark) with budgets: a full night's grid, a single-day replay, one
    bot's decision tick. CI fails on a >20% regression. Profile before optimising; record the before/after in the log.
17. **Columnar data, loaded once.** Parquet/Arrow on disk, memory-mapped or cached per day, shared read-only across
    worker processes. Vectorise across parameter versions where the logic allows; numba only where a profile says so.
18. **Parallel by design.** Runs are pure functions of (data, config), so the search fans out across processes and,
    later, machines, with no shared mutable state. Results are resumable: a killed night continues, never restarts.

### Quality gates (all in CI, all must pass before any merge to main)
19. `ruff` (lint + format), `mypy --strict` on `core`, `engine`, `strategies`; no `# type: ignore` without a reason.
20. Tests: unit + property-based (hypothesis) for sizing, fills, P&L and risk maths; golden-file tests pinning known
    backtests; parity tests against the as-running code; the fake-broker suites kept and extended. Coverage ≥ 90% on
    `core` and `engine`, 100% of the risk gate and order path.
21. **Failure drills as tests:** broker down mid-order, partial fill then disconnect, duplicate cron tick, clock skew,
    half-day close, data gap, restart with an open position. Each has a named test.
22. Pinned dependencies with a lock file (uv), one supported Python version, reproducible install script per machine.
23. Docs that stay true: `ARCHITECTURE.md`, an ADR (short decision record) for every non-obvious choice, a runbook per
    bot (start, stop, what each alert means), docstrings on every public function. No dead code, no commented-out code.
24. Small, reviewable commits with messages that say why. Each phase ends with a self-review against this list,
    written into `docs/REWRITE-LOG.md` item by item, with anything not met called out, not hidden.

If any standard conflicts with keeping a running bot's behaviour identical, behaviour wins during migration; record the
gap as an ADR and fix it in a follow-up, with Greg's OK.

## Pipeline roles and throughput (Greg, Dec 17)
The concept stays (idea → spec → build → gate → backtest → six checks → shuffle → ONE blind look → paper → Greg's tap).
The execution changes: continuous instead of once a day, strong models where quality matters.

### Who does what
- **Idea generation: Claude and Gemini through their APIs at high temperature** (about 1.0-1.2; several calls per angle,
  forced categories, always given `tried.md`, the registry's failures and the data catalogue so they explore new ground).
  A local model on alfred may add volume. Mixing models is the point: different models, different blind spots.
  Keys come from env files Greg sets; the model, temperature and prompt version are recorded on every idea.
- **Screening (cheap, strong model, normal temperature):** duplicate of something tried? data we have? testable rule?
- **Building: Claude only.** alfred is NOT a builder any more. Strategy code is where a bug costs the most.
- **alfred:** local idea volume, summaries, private/AI work. Never the build or review path.
- **Review: Claude**, after deterministic validation, only on candidates that earned a blind look.

### Deterministic validation (before any model reviews anything)
Plain code, no AI, same answer every time; a strategy that fails never reaches a model or the search. Extends today's
`family_gate.py`. Required checks, each a named test with a clear failure message:
1. Static: parses, type-checks, imports only the allowed modules (AST allow-list: no network, files, subprocess, time,
   randomness without the given seed), implements the strategy contract, parameters declared with ranges.
2. Lookahead: run on real days and on the same days with the future replaced by garbage; decisions must be identical.
3. Determinism: two runs, byte-identical ledgers.
4. Sanity: makes trades; position sizes, prices and times are legal; never holds past its declared exit; P&L adds up
   from fills; costs charged; no trade inside a locked month.
5. Robustness: survives a data gap, a half day, a zero-volume bar and an empty chain without crashing or trading wrongly.
6. Budget: finishes a day within the time budget.
Pass → fingerprint (sha256) recorded, straight into the backtest queue the same minute. Fail → back to the builder
with the exact failing check; three failures retire the attempt.

### Throughput (acceptance targets; measure and report in REWRITE-LOG)
- Idea → first backtest result: under 1 hour, any time of day (research never waits for the close; only lab03 does).
- One job queue (resumable, idempotent jobs) with workers on burrow, the ITX (9950X), alfred's spare cores at low
  priority and the NAS; adding a machine is one install command. Pis are not workers.
- Capacity target on the 9950X alone: at least 10,000 single-day-strategy versions per night over the full history;
  state the measured number and what limits it.
- No daily caps between stages; every stage pulls from a queue as soon as work exists.
- What must NOT speed up: locked months, the shuffle, the rising bar, one look per candidate. Every version run is
  counted in the registry, and the bar is computed from that count. More tests → higher bar, automatically.
- Cost guard: daily API budget per model in config; the idea stage stops at the cap and says so.

## Trade desk (AI proposals): foundation now, improvements later (Greg, Dec 17)
Improving the desk itself is LOWER priority and not part of this rewrite. The rewrite must leave it a clean base:
- `desk_exec.py` is ported like any other bot: same broker port, same risk gate, same event log, same idempotent
  orders, shadow-run before the switch. Its behaviour (entry windows, out/auto/in switch, exits, close-now) is unchanged.
- A proposal is one typed, versioned schema (legs, entry window, exits, sizing, the thesis and "what kills it"),
  validated deterministically before it can reach the executor. Today's `desk/proposals` + `desk/exec` JSON maps onto it.
- A proposal can be replayed through the same engine and fill model as any strategy, so projected win, odds and
  breakeven come from one simulator, not per-proposal scripts (P-0004's hand-made sim is the case to replace).
- Every proposal's outcome is scored whether or not it was traded, in the same registry, so calibration of the
  desk's stated odds against results is a query, not a project.
Do not redesign the proposal-generation side (models, council, prompts) here; list ideas for it in the log only.
