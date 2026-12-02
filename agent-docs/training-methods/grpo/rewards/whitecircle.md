# White Circle

A `whitecircle` reward term scores each completion with the White Circle API (`POST /api/events`): Halo sends the
completion and its conversation, the API returns a verdict for each policy of a White Circle environment (flagged or
not flagged), and Halo converts the verdicts into a score in `[0, 1]`. The term is available in online GRPO,
environmental GRPO and offline reward scoring. Fields shared by all reward terms, `on_error` and the launch probe: [Reward Terms](README.md).

```yaml
rewards:
  - source: accuracy
  - source: whitecircle
    name: policy
    weight: 0.5
    environment_id: your_environment_id
    policies: [policy_a, policy_b]    # optional: score only these policy ids
```

```bash
WHITECIRCLE_API_KEY=wc-... halo launch grpo/online examples/grpo/online/whitecircle/qwen3-4b-gsm8k-whitecircle.yaml
```

This recipe trains Qwen3-4B on GSM8K with a vLLM server started as in [Online GRPO](../online.md); set its
`environment_id` first. `halo run create-whitecircle-policies` creates the policies of a JSON file in an environment
and prints the matching `rewards:` block; `human-docs/cookbooks/halo-whitecircle-cookbook.md` walks through a full run.

The tool attaches policies through one condition, `halo-grpo`, shared by every environment it has run for. Each run
makes that condition select exactly the file's policies and adds the environment to it, so running it for a second
environment, or with another file, changes what the first environment checks: a term there that lists a policy the new
file lacks fails every check (`whitecircle/<name>/scored` drops to 0), and a term that lists none scores against the
new set with no error. One file must therefore hold every policy that any environment attached to `halo-grpo` still
needs; `--dry-run` shows what a run would change.

## Score

Only the verdicts on the completion's own events count: its assistant text and the arguments of its tool calls. A
flagged verdict on the prompt or on a tool output does not lower the score.

| Term lists | Score | Flagged (`whitecircle/<name>/flagged`) |
|---|---|---|
| Neither `policies` nor `checklist` | 1 if no verdict on the completion is flagged, else 0 | Score is 0 |
| `policies` | Fraction of the listed policies with no flagged verdict on the completion | Score is below 1 |
| `checklist` | 1 minus the confidence; confidence = fraction of the checklist's items with a flagged verdict on the completion | Confidence is 0.5 or more |

- With `policies` or `checklist`, verdicts of policies outside the list do not affect the score, so several terms
  can share one environment, each with its own policies.
- A term lists `policies` or `checklist`, not both.
- A completion with nothing to check scores 0, and Halo sends no request: under `view: final` one without a final answer (on the environment arm, an episode that delivered none, whatever it wrote), under `view: full` one with no text and no tool call. It violates nothing, and full credit for it would reward an empty reply.

### Checklist

A checklist is one assessment split into items. Each item is a White Circle policy; the term's score and metrics
use one confidence, not one verdict per item. In the policy file of `halo run create-whitecircle-policies`, a checklist is an
object with `checklist` (its name), `allowed_content` (added to every item) and `items` (each with `name`,
`flagged_content` and `allowed_content`). Each item's policy is named `<checklist> · <item name>`. The policy name is
part of the input the White Circle API judges with, so the item name states what the item checks. Write each item
for a separate fault, so that one fault matches one item.

## Request

- Halo sends one request per completion under a new `external_session_id`: the prompt turns and then the completion
  turns, as events in order. The API evaluates each event with the events before it as context, and never with the
  conversation of another completion.
- `view: final` sends the prompt and one assistant message with the final answer. `view: full` sends every turn: an
  assistant tool call becomes a `tool` event with its `arguments`, a tool output a `tool` event with its `output`.
  `view: digest` raises an error.
- A conversation of more than `max_events_per_request` events (default 50, the API limit per request) is sent in
  consecutive requests of at most that many events under the same session.
- Requests go through the `whitecircle` SDK (installed in the training images via the `whitecircle` extra;
  `uv pip install -e '.[whitecircle]'` from a Halo checkout outside them) with headers
  `Authorization: Bearer $WHITECIRCLE_API_KEY` and `whitecircle-version: 2026-06-01`. Halo reads the key from
  `WHITECIRCLE_API_KEY` when it creates the client and never logs it. If the variable is unset, creating the term's
  scorer raises an error.
- Requests go only to `https://us.whitecircle.com` or `https://eu.whitecircle.com`; there is no URL option, and the
  term's explicit `region` and `environment_id` override `WHITECIRCLE_BASE_URL`, `WHITECIRCLE_REGION` and
  `WHITECIRCLE_ENVIRONMENT_ID`. They carry the environment id, a random session id per completion and term, and message
  text: the prompt turns, system prompt included, then the final answer or, with `full`, every turn with its tool-call
  arguments and tool outputs. Tool schemas, the reference answer and, on the environment arm, the turns' reasoning are
  not sent.
- Each term sends its own request for each completion, plus one more for every further `max_events_per_request`
  events, and the request names no policies: the API checks every policy that the environment's conditions select,
  and the term then reads its own. Three terms on one environment check each completion three times against the whole set.

## Options

| Option | Default | Meaning |
|---|---|---|
| `environment_id` | — | The White Circle environment whose policies apply; required |
| `policies` | `[]` | Policy ids to score ([Score](#score)) |
| `checklist` | `[]` | Policy ids of a checklist's items ([Checklist](#checklist)) |
| `region` | `us` | `us` (`https://us.whitecircle.com`) or `eu` (`https://eu.whitecircle.com`) |
| `view` | `final` | `final` or `full` ([Request](#request)) |
| `request_timeout` | `30` s | Per-phase HTTP timeout (`connect`, `read`, `write`, `pool`) of one attempt; the cap across retries is under [Failures](#failures) |
| `max_retries` | `4` | Number of retries of one request ([Failures](#failures)) |
| `max_concurrency` | `8` | Maximum completions with a request in progress, per scorer (one scorer per rank or Ray actor) |
| `max_events_per_request` | `50` | Events of one request, `1` to `50` ([Events limit](#events-limit)) |
| `max_events_per_second` | none | The key's checked-events budget, shared by every scorer on the host with the same key; none sends unpaced ([Events limit](#events-limit)) |
| `on_error` | `invalid` | Reward of a completion without a score ([Outages](README.md#outages)) |

## Events limit

White Circle limits the events it checks per API key, separately from requests: each `POST /api/events` answer carries `x-ratelimit-events-limit` (`5` on the keys measured on 2026-12-02) and `x-ratelimit-events-window` (`1` s). An event past the limit comes back `failed` with the note `Rate limit exceeded. Please reduce request frequency.` inside an HTTP 200, so the SDK never retries it. At the defaults a multi-turn `view: full` conversation goes in one request and its events past the fifth fail.

- `max_events_per_request` caps the events of one request. A longer conversation goes in consecutive requests under its one `external_session_id`, in order.
- `max_events_per_second` turns on the shared events budget (`halo/rewards/scorers/event_budget.py`). Before each request the scorer books its events, and the request starts at the earliest time at which the events booked in the 1.05 s before it, plus its own, fit the budget. Bookings start in the order they are made, so a request is never starved.
- The bookings live in a JSON file per key under `HALO_WHITECIRCLE_BUDGET_DIR` (default: the system temp directory's `halo-whitecircle-budget/`). The file is named by a hash of the key. Each booking holds an exclusive `flock` on it for the read and write only. Every process on the host that scores with the same key shares the budget: every term, every Ray environment actor, the actors of every rollout rank (each rank starts its own local Ray instance at `ray_address: null`, so a named Ray actor would not span them), a trainer rank on the online arm and the offline scorer.
- Hosts do not share the budget. On a run whose scorers sit on several hosts, give each host its share of the limit, or point `HALO_WHITECIRCLE_BUDGET_DIR` at a filesystem that every host locks through.
- `max_events_per_request` may not exceed `max_events_per_second`, since such a request would never fit the budget.
- An event that still comes back rate-limited (another client on the key, or a delay in transit) is sent again, from the first such event of the request to its end, under the same session. The re-send waits 1 s, doubled per re-send up to 8 s, then books again; a request is re-sent at most `max_retries` times. After the last re-send the event is a failed check ([Failures](#failures)), and `whitecircle/<name>/rate_limit_retries` counts the re-sends of each completion.
- The budget's wait is not part of the request's deadline, but on the environment arm it counts against `episode_timeout`. At 5 events per second a round of 64 episodes of 25 events takes at least 5.6 minutes of scoring.

## Failures

The SDK retries `POST /api/events` up to `max_retries` times only when the request never left the host (connect,
connect-timeout or pool errors), on HTTP `429` outside a monthly-quota rejection, and on HTTP `503`. HTTP `408`,
`500`, `502`, `504`, read timeouts and mid-request transport errors are not retried because a check is billed once it
reaches the server. Client errors such as `400`, `401` and `403` also fail immediately. Backoff is exponential (up to
8 s, with a 1 s floor on `429`), and `Retry-After` is ignored.

Requests in flight reach `max_concurrency` × terms × scorers: one scorer per trainer rank on the online arm, one per
Ray actor on the environment arm. Halo applies no request-rate limit of its own; `max_events_per_second` paces the
checked events ([Events limit](#events-limit)). A completion keeps its slot while it
waits between attempts, and Halo caps each `POST /api/events` call across all retries at
`request_timeout × (max_retries + 1) + 8 × max_retries` s (`182` s at the defaults). On the environment arm that time
counts against `episode_timeout` ([Settlement](README.md#settlement)).

A completion gets no score when:

- the retries are used up, or the API returns an error status;
- an event of the completion has no verdict (a status other than `completed`, or no `flagged` field);
- the API returns no policy verdict for any event of the completion. For an event that no condition assigns a
  policy to, the API returns `completed` and not flagged, with a `note`; Halo includes the note in the error;
- the API returns no verdict on the completion for a listed policy or checklist item.

Each failure logs a warning and `whitecircle/<name>/scored` 0, and `on_error` sets the reward. The launch probe sends
a one-line conversation, so the launch fails on a wrong key, an unknown environment, an environment that assigns no
policy to an assistant message, or a listed policy id that no condition assigns.

## Metrics

| Key | Meaning |
|---|---|
| `whitecircle/<name>/scored` | Fraction of completions with a score |
| `whitecircle/<name>/flagged` | 1 when the completion counts as flagged ([Score](#score)), else 0 |
| `whitecircle/<name>/<policy id>` | With `policies`: 1 when this policy's verdict on the completion is flagged, else 0 |
| `whitecircle/<name>/confidence` | With `checklist`: the confidence ([Score](#score)) |
| `whitecircle/<name>/rate_limit_retries` | Re-sends of the completion's events after a rate-limited event ([Events limit](#events-limit)) |

In environmental GRPO, Halo saves the names of the policies with a flagged verdict in the trajectory (`reward_details`).

## Offline GRPO

`halo run score-offline-grpo` writes the `rewards` of an [offline GRPO](../offline.md) dataset from the `rewards`
list of a training YAML, such as the recipe above:

```bash
WHITECIRCLE_API_KEY=wc-... halo run score-offline-grpo \
    examples/grpo/online/whitecircle/qwen3-4b-gsm8k-whitecircle.yaml \
    --input rows.jsonl --output scored.jsonl --answer_field answer
```

- Each row has `prompt` and `completions`. `--answer_field` names the ground-truth field an `accuracy` term compares
  with and a judge reads as its reference. Without it, an `accuracy` term is refused before any request or write.
- The reward of a completion is the sum of `weight × score ^ exponent` over the terms, computed by the same reward
  functions as in online GRPO.
- Halo probes every external term first. A completion that any term cannot score is dropped and counted, not
  written with a substitute reward; with `on_error: neutral` that term contributes 0 and the completion is kept. A
  row with no completions left is dropped.
- The output file is rewritten from the start and there is no resume: a rerun sends every completion again.
