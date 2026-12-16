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
