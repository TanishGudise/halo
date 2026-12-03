# White Circle spend: policies lane

Hard cap for this lane: 5,000 scoring requests in total (raised from 400 to 1,500 on 2026-12-02 and to 5,000 on 2026-12-03, owner rulings; White Circle billing still $0 against $500 credits; pacing at 5 events/s unchanged) (`POST /api/events`, the launch probe included). Creating policies sends no scoring request. `score.py` reads the running total from the last row of the table below and refuses a run whose planned requests would take it past the cap. Every run that sent anything appends one row with the requests it actually sent, partial runs included. SDK-internal retries are not counted. Keep the table's five columns, with the running total last.

All scoring runs from the `ft/bugfix-rl-whitecircle` checkout, and this ledger is committed after each run. The ledger is per checkout, so a run from another checkout would not see this total.

Planned, not sent:
- the pilot (development set 1, data/pilot.json) takes 10 + 1 probe = 11 requests;
- the independent held-out set (`bugfix_rl/heldout_indep/`, the only reported result) takes one request per episode plus 1 (its size is not known yet; about 90 to 100);
- CP1, 200 train-split base rollouts (PREREG A1.8), takes 200 + 1 = 201, if that falls under this cap.

That is about 310 of 400. Development sets 1 (152 + 1) and 2 (92 + 1) are optional and descriptive only, and do not fit together with CP1.

| When | What | Episodes | Requests | Running total |
|---|---|---|---|---|
| 2026-12-01 | nothing sent: there is no WHITECIRCLE_API_KEY yet; every step up to the API call was run offline | 0 | 0 | 0 |
| 2026-12-02 10:34 UTC | score.py run data/episodes.jsonl ids=pilot.json | 10 | 11 | 11 |
| 2026-12-02 10:34 UTC | score.py run data/episodes.jsonl ids=pilot.json | 10 | 11 | 22 |
| 2026-12-02 10:40 UTC | score.py run data/episodes.jsonl ids=probe1.json | 1 | 2 | 24 |
| 2026-12-02 12:41 UTC | score.py run data/episodes.jsonl ids=probe1.json | 1 | 2 | 26 |
| 2026-12-02 19:26 UTC | wc_diag.py: one paced check, per-event statuses and headers | 1 | 1 | 27 |
| 2026-12-02 19:29 UTC | score.py run data/episodes.jsonl ids=pilot.json | 10 | 44 | 71 |
| 2026-12-02 19:39 UTC | score.py run heldout_indep/episodes.jsonl | 108 | 566 | 637 |
| 2026-12-02 20:00 UTC | ho_probe.py (scratch): per-event outcomes on one held-out episode, 4 runs of 2 variants (string-view mistake, round-1 policies, tool selectors, assistant role on tool events) | 1 | 32 | 669 |
| 2026-12-02 20:09 UTC | score.py run fresh_indep2/episodes.jsonl | 50 | 173 | 842 |
| 2026-12-03 18:52 UTC | score.py run a16/episodes.jsonl | 153 | 857 | 1699 |
