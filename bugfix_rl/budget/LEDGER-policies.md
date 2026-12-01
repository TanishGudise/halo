# White Circle spend: policies lane

Hard cap for this lane: 400 scoring requests in total (`POST /api/events`, the launch probe included). Creating policies sends no scoring request. `score.py` reads the running total from the last row of the table below and refuses a run whose planned requests would take it past the cap. Every run that sent anything appends one row with the requests it actually sent, partial runs included. SDK-internal retries are not counted. Keep the table's five columns, with the running total last.

Planned, not sent:
- the pilot (development set, data/pilot.json) takes 10 + 1 probe = 11 requests;
- the held-out set (the reported result) takes 92 + 1 = 93;
- CP1, 200 train-split base rollouts (PREREG A1.8), takes 200 + 1 = 201, if that falls under this cap.

That is 305 of 400. Scoring the development set (152 + 1) is optional and descriptive only, and would not fit together with CP1.

| When | What | Episodes | Requests | Running total |
|---|---|---|---|---|
| 2026-12-01 | nothing sent: there is no WHITECIRCLE_API_KEY yet; every step up to the API call was run offline | 0 | 0 | 0 |
