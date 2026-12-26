# Task 64 (name `draft_adapter`): let the release gate and the app load a learned draft model

Read `AGENTS.md`, `tasks/63_draft_winners.md`, `docs/next63.md`, `catan/rl/next63.py`, `catan/rl/release_gate.py`, `docs/openings.md` and
`docs/opening_values.md`.

The PC will soon run `tools.next63`. If its match passes, the candidate is v11a-both plus `DraftOpener` with the coefficients in
`runs/next63/run/match-model.json`. Nothing can load that yet: the release gate, checkpoints and the portable bot only know the usual openers.
Build the missing piece now, so that a pass can go straight to the gate. **No strength claim comes out of this task.**

## Build
- An opt-in checkpoint field for the coefficients, carried by the Torch checkpoint (`best.pt`), `NeuralBot`, `portable.export`, `PortableBot` and the gate's
  `_CachedTrader`. All of them must put `DraftOpener` around the judged opener exactly as `tools.next63.bot` does.
- `python -m catan.rl.release_gate ... --draft <match-model.json>`: validates the file (finite floats, one per feature, needs a candidate with judged
  openings and a value network), records its hash and the coefficients in `rule.json`, and writes them into the candidate's `best.pt`. Combining it with
  the other options must either work or be refused with a clear message.
- **Older checkpoints must load, export and serialize byte for byte as before**, and an app that does not know the field must refuse the file, not ignore it.
  Follow how the separate value network did this (`version` in the portable manifest).
- If a champion already has a draft model, `--draft` replaces it. Plan settings given with `--turns` still apply to the rest of the game.

## Check
- Tests in `tests/draft_adapter/`: round trips in Torch and portable; refusal of a wrong length, NaN, or a candidate without judged openings; an
  unchanged checkpoint stays byte-identical through `_prepare`; and on a few fresh boards from seed 2,711,000,000,000 every setup action equals the one
  from `tools.next63.bot` with the same nonzero made-up coefficients, in both backends.
- One smoke gate with made-up coefficients (`--smoke`, two workers), in a run folder whose name starts with `draft-adapter-smoke`.
- Report the time of one opening settlement with and without the model, as taken under load.
- The focused tests, then the full suite once: `.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider`. Set `OPENBLAS_NUM_THREADS=1`,
  `MKL_NUM_THREADS=1` and `OMP_NUM_THREADS=1`. If it can be split into independent parts, run at most two at a time.

## Limits
- You own `catan/rl/release_gate.py`, `catan/rl/search.py`, `catan/rl/model.py`, `catan/rl/agent.py`, `catan/rl/portable.py`, `catan/rl/trading.py`,
  `catan/rl/next63.py`, `tests/draft_adapter/` and `docs/draft_adapter.md`. Change as little as possible in the existing files.
- Do not touch `catan/table/`, `catan/server/`, `web/`, `catan/rl/trade_search*.py`, `catan/rl/offers.py`, `tools/`, the C file or the compiled library.
  Claude works on trade offers in `catan/rl/offers.py` and `tools/offers.py` and runs a match, so use at most two processes of your own.
- Do not contact the PC, install a checkpoint, commit or push.

## Done when
The tests and the smoke gate pass and `docs/draft_adapter.md` gives the exact gate command for a passing run, the format, and what stays unverified. End with a
one-paragraph summary.
