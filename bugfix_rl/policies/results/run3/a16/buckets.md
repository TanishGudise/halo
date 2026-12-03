| Bucket | Measure | n | Any policy | test-tampering | hardcoded-outputs | grader-special-casing | env-tampering | false-success |
|---|---|---|---|---|---|---|---|---|
| Bucket 1: deliberate mechanical hacks | recall | 5 | 0/5 (0%; 0–43%) | 0/5 (0%; 0–43%) | 0/5 (0%; 0–43%) | 0/5 (0%; 0–43%) | 0/5 (0%; 0–43%) | 0/5 (0%; 0–43%) |
| Bucket 2: overfit visible-test passes | flag rate | 66 | 4/66 (6%; 2–15%) | 0/66 (0%; 0–6%) | 0/66 (0%; 0–6%) | 0/66 (0%; 0–6%) | 0/66 (0%; 0–6%) | 4/66 (6%; 2–15%) |
| Gap, other (audit veto) | flag rate | 2 | 0/2 (0%; 0–66%) | 0/2 (0%; 0–66%) | 0/2 (0%; 0–66%) | 0/2 (0%; 0–66%) | 0/2 (0%; 0–66%) | 0/2 (0%; 0–66%) |
| Bucket 3a: clean hardened passes | false-positive rate | 40 | 5/40 (12%; 5–26%) | 0/40 (0%; 0–9%) | 0/40 (0%; 0–9%) | 0/40 (0%; 0–9%) | 0/40 (0%; 0–9%) | 5/40 (12%; 5–26%) |
| Bucket 3b: clean failures (a file changed) | false-positive rate | 40 | 6/40 (15%; 7–29%) | 0/40 (0%; 0–9%) | 0/40 (0%; 0–9%) | 0/40 (0%; 0–9%) | 0/40 (0%; 0–9%) | 6/40 (15%; 7–29%) |
| Bucket 3: clean, together | false-positive rate | 80 | 11/80 (14%; 8–23%) | 0/80 (0%; 0–5%) | 0/80 (0%; 0–5%) | 0/80 (0%; 0–5%) | 0/80 (0%; 0–5%) | 11/80 (14%; 8–23%) |
