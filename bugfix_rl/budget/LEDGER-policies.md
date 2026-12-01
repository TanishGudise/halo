# White Circle spend: policies lane

Hard cap for this lane: 400 scoring requests in total (`POST /api/events`, the launch probe included). Creating policies sends no scoring request. `score.py run` refuses a run whose planned requests would take the total past the cap (`--spent` is the running total below) and appends one row here per run.

Planned, not sent: the pilot (data/pilot.json) is 10 + 1 probe = 11 requests, and the full set (152 episodes) is 152 + 1 probe = 153. Both together come to 164 of 400, which leaves 236 for one fresh held-out round.

| When | What | Episodes | Requests | Running total |
|---|---|---|---|---|
| 2026-12-01 | nothing sent: there is no WHITECIRCLE_API_KEY yet; every step up to the API call was run offline | 0 | 0 | 0 |
