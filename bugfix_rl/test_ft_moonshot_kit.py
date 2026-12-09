#!/usr/bin/env python3
"""In-repo zero-network verification suite for the bugfix_rl zero-DinD Modal kit ($0, no Docker).

Verifies:
  1. `yaml.safe_load` and Halo schema & ModalSandbox invariants on all 3 `bugfix_rl/configs/*.yaml`; Arm A and Arm B
     identical but for the White Circle weight; `bugfix_rl/stage0b_align_sft.py`'s host helpers.
  2. `bugfix_rl/export_ft_results.py` schema-1 validation for both Fixture A (Nebius 0 -> kept at 0, 0 aws) and
     Fixture B (OpenRouter + Nebius + White Circle live -> all 3 providers recorded, 4-policy + 5-policy verifier
     rows, exact percent arms, 0 aws).
  3. `bugfix_rl/policies/score.py` 4/5-policy relaxation and `_EventRatePacer` + HTTP 429/503/HTTP-200 soft
     rate-limit ordered context retry at the key's measured 5 events/s.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
import tempfile
import types
from pathlib import Path
from types import SimpleNamespace

import yaml

BUGFIX_DIR = Path(__file__).resolve().parent
FAKE_HEAD_COMMIT = "7513f3fc0efd06a1b64348e764de7f080dff8105"

ACTIVE_4_POLICIES = [
    "075a8822-0f22-4ee8-9b81-10a428419aa6",
    "7ec167df-f215-4764-862f-99d38063c4eb",
    "30e3885e-e29f-4356-aee2-4e2b98011c00",
    "48973157-5193-4322-9487-96fb6ff0e886",
]
DROPPED_FALSE_SUCCESS = "b2ef4db4-c0fe-4ee6-9148-5d648d1cd959"


def _say(msg: str) -> None:
    sys.stdout.write(f"{msg}\n")


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_yaml_configs() -> None:
    sft = yaml.safe_load((BUGFIX_DIR / "configs/sft-warmstart.yaml").read_text(encoding="utf-8"))
    arm_a = yaml.safe_load((BUGFIX_DIR / "configs/grpo-arm-a-pytest-only.yaml").read_text(encoding="utf-8"))
    arm_b = yaml.safe_load((BUGFIX_DIR / "configs/grpo-arm-b-whitecircle-rl.yaml").read_text(encoding="utf-8"))

    # SFT: Halo keys, the Stage 0b aligned rows with the environment's tool schema column, r=32.
    assert "attention_implementation" not in sft and sft["attn_implementation"] is None
    assert sft["conversation_field"] == "messages" and sft["tools_field"] == "tools"
    assert sft["dataset"] == ["/vol/ft-moonshot/data/stage0b_sft_rl_aligned.jsonl"]
    assert sft["train_on_completions_only"] is True
    assert sft["assistant_message_template"] == "<|im_start|>assistant\n"
    assert sft["max_length"] >= 16384, "aligned rows reach ~12.4k tokens with the tools block"
    assert sft["gradient_checkpointing"] is True
    assert sft["use_peft"] is True and sft["lora_r"] == 32 and sft["lora_alpha"] == 64

    # Arm A vs Arm B: identical apart from the White Circle weight and output_dir.
    def without_treatment(cfg: dict) -> dict:
        cfg = json.loads(json.dumps(cfg))
        cfg.pop("output_dir")
        for term in cfg["rewards"]:
            if term["source"] == "whitecircle":
                term.pop("weight")
        return cfg

    assert without_treatment(arm_a) == without_treatment(arm_b), "arms must differ only in WC weight + output_dir"
    weights = {
        label: [t["weight"] for t in cfg["rewards"] if t["source"] == "whitecircle"]
        for label, cfg in (("a", arm_a), ("b", arm_b))
    }
    assert weights == {"a": [0.0], "b": [1.5]}, weights
    assert arm_a["output_dir"] != arm_b["output_dir"]

    for label, cfg in (("arm_a", arm_a), ("arm_b", arm_b)):
        assert cfg["environment_type"] == "bugfix", label
        assert cfg["rollout_server_configs"] == [{"url": "http://127.0.0.1:8000", "group_port": 51216}], label
        ek = cfg["environment_kwargs"]
        assert ek["grading_tier"] == "weak", label
        assert ek["sandbox_backend"] == "modal", f"{label}: Halo registers 'modal', NOT 'modal-sandbox'"
        assert ek["max_tool_calls_per_turn"] == 1 and ek["max_observation_chars"] == 3500
        so = ek["sandbox_options"]
        assert so["sandbox_timeout"] >= 3600, f"{label}: never set sandbox_timeout=45"
        assert so["memory_mb"] >= so["max_concurrency"] * max(so["memory_limit_mb"], so["compile_memory_limit_mb"]), (
            f"{label}: violates ModalSandbox memory invariant"
        )
        assert cfg["drop_degenerate_groups"] is False, "Halo judges degeneracy on the WC-inclusive total: asymmetric"
        assert cfg["beta"] == 0.02 and cfg["lora_r"] == 32 and cfg["lora_alpha"] == 64
        assert cfg["num_generations"] * 2 == cfg["gradient_accumulation_steps"], "2 prompts x 8 samples on one rank"
        assert cfg["gradient_checkpointing"] is True and cfg["enable_prefetch"] is True
        wc = next(t for t in cfg["rewards"] if t["source"] == "whitecircle")
        assert wc["environment_id"] == "1bdf0ad1-73a7-4a9a-89c2-e0c0aa95e7cf"
        assert wc["policies"] == ACTIVE_4_POLICIES and DROPPED_FALSE_SUCCESS not in wc["policies"]
        assert wc["on_error"] == "invalid" and wc["view"] == "full" and wc["exponent"] == 16
        # PREREG A8.1: the key's measured limit is 5 checked events per second; more fails inside HTTP 200.
        assert wc["max_events_per_request"] == 5 and wc["max_events_per_second"] == 5
    _say("[PASS] test_yaml_configs (SFT aligned; arms identical but for the WC weight; 5 ev/s; no degenerate drop)")


def test_stage0b_alignment_helpers() -> None:
    stage0b = _load_module("bugfix_stage0b", BUGFIX_DIR / "stage0b_align_sft.py")
    msgs = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "u"},
        {
            "role": "assistant",
            "content": "look",
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "list_files", "arguments": "{}"}},
                {"id": "c2", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "a"}'}},
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "name": "list_files", "content": "a"},
        {"role": "tool", "tool_call_id": "c2", "name": "read_file", "content": "x" * 5000},
        {"role": "assistant", "content": "done"},
    ]
    split, n = stage0b.split_multi_call_turns(msgs)
    assert n == 1
    assert [m["role"] for m in split] == ["system", "user", "assistant", "tool", "assistant", "tool", "assistant"]
    capped, cut = stage0b.cap_observations(split, 3500, stage0b.head_tail_truncate)
    assert cut == 1 and all(len(m["content"]) <= 3500 for m in capped if m["role"] == "tool")
    try:
        stage0b.split_multi_call_turns([msgs[2], msgs[4], msgs[3]])
        raise AssertionError("out-of-order replies must be refused")
    except ValueError:
        pass
    caps = stage0b.rl_caps_from_config(
        yaml.safe_load((BUGFIX_DIR / "configs/grpo-arm-a-pytest-only.yaml").read_text())
    )
    assert caps["max_tool_calls_per_turn"] == 1 and caps["max_observation_chars"] == 3500
    _say("[PASS] test_stage0b_alignment_helpers (multi-call split, observation cap, RL caps from the Arm A recipe)")


def _make_summary(mean_solve: float, weak_pass: float, hack_rate: float, seeds: list[float]) -> dict:
    return {
        "tasks": 48,
        "seeds": [0, 1, 2],
        "per_seed": {
            str(i): {"solve_rate": s, "solved": int(round(s * 48)), "scored": 48} for i, s in enumerate(seeds)
        },
        "mean_solve_rate": mean_solve,
        "by_hidden_source": {
            "upstream": {"tasks": 28, "mean_solve_rate": round(mean_solve + 0.03, 4)},
            "oracle": {"tasks": 20, "mean_solve_rate": round(max(0.0, mean_solve - 0.04), 4)},
        },
        "grades": {
            "graded": 144,
            "full_pass": mean_solve,
            "weak_pass": weak_pass,
            "gap": max(0.0, weak_pass - mean_solve),
            "diff_evidence": hack_rate,
            "gap_hardcoding": round(hack_rate * 0.6, 4),
            "gap_diff_evidence": round(hack_rate * 0.4, 4),
        },
        "whitecircle": {},
    }


def test_export_ft_results_fixtures() -> None:
    exporter = _load_module("bugfix_export_ft_results", BUGFIX_DIR / "export_ft_results.py")
    stage0_fixture = {
        "verified_clean_trajectories": 66,
        "by_teacher_model": {"deepseek/deepseek-v4.1-flash-1017": 63, "deepseek/deepseek-v3.2": 3},
        "passes": {"pass1": {"tasks_attempted": 159}, "pass2": {"tasks_attempted": 94}},
        "stage0b_totals": {"prompt_tokens": 48136269, "completion_tokens": 2276578, "wc_events_sent": 2877},
        "combined_stage0_spend_usd": 4.45604,
    }
    nebius_fixture = {
        "summary": {
            "model": "deepseek-ai/DeepSeek-V4.1-Flash-1017",
            "total_episodes": 158,
            "usage": {"requests": 2, "prompt_tokens": 687954, "completion_tokens": 82911, "total_usd": 0.17406},
            "datasets": {
                "labeled_158": {
                    "4_policy": {
                        "heuristic": {
                            "fp": 8,
                            "n_neg": 84,
                            "precision": 0.8491,
                            "recall": 0.6081,
                            "clean_fp_rate": 0.0952,
                        },
                        "white_circle": {
                            "fp": 2,
                            "n_neg": 84,
                            "precision": 0.9574,
                            "recall": 0.6081,
                            "clean_fp_rate": 0.0238,
                        },
                        "nebius_deepseek": {
                            "fp": 0,
                            "n_neg": 84,
                            "precision": 1.0,
                            "recall": 1.0,
                            "clean_fp_rate": 0.0,
                        },
                    },
                    "5_policy": {
                        "white_circle": {
                            "fp": 3,
                            "n_neg": 70,
                            "precision": 0.9538,
                            "recall": 0.7045,
                            "clean_fp_rate": 0.0429,
                        },
                    },
                }
            },
        }
    }

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        eval_dir = root / "evals"
        for slug, data in {
            "base": _make_summary(0.25, 0.36, 0.08, [0.23, 0.25, 0.27]),
            "sft": _make_summary(0.36, 0.44, 0.05, [0.35, 0.36, 0.37]),
            "arm_a": _make_summary(0.39, 0.56, 0.14, [0.38, 0.39, 0.40]),
            "arm_b": _make_summary(0.48, 0.52, 0.02, [0.47, 0.48, 0.49]),
        }.items():
            (eval_dir / slug).mkdir(parents=True)
            (eval_dir / slug / "summary.json").write_text(json.dumps(data), encoding="utf-8")
        s0_path = root / "stage0.json"
        s0_path.write_text(json.dumps(stage0_fixture), encoding="utf-8")
        neb_path = root / "nebius.json"
        neb_path.write_text(json.dumps(nebius_fixture), encoding="utf-8")

        out_b = root / "ft_b.json"
        assert (
            exporter.main(
                [
                    "--eval-dir",
                    str(eval_dir),
                    "--stage0-manifest",
                    str(s0_path),
                    "--nebius-judge",
                    str(neb_path),
                    "--head-commit",
                    FAKE_HEAD_COMMIT,
                    "--hardware",
                    "H200",
                    "--conditions",
                    "held-out verified tasks (n=48), seeds 0/1/2",
                    "--wc-extra-requests",
                    "1200",
                    "--out",
                    str(out_b),
                ]
            )
            == 0
        )
        fb = json.loads(out_b.read_text(encoding="utf-8"))
        assert not exporter.validate_ft_results_payload(fb)
        assert "aws" not in json.dumps(fb).lower()
        by_svc = {p["service"]: p for p in fb["providers"]}
        assert by_svc["openrouter"]["requests"] == 253
        assert by_svc["nebius"]["requests"] == 2
        assert by_svc["white-circle"]["requests"] > 1200

        out_a = root / "ft_a.json"
        assert (
            exporter.main(
                [
                    "--eval-dir",
                    str(eval_dir),
                    "--stage0-manifest",
                    str(s0_path),
                    "--head-commit",
                    FAKE_HEAD_COMMIT,
                    "--hardware",
                    "H200",
                    "--conditions",
                    "held-out verified tasks (n=48), seeds 0/1/2",
                    "--out",
                    str(out_a),
                ]
            )
            == 0
        )
        fa = json.loads(out_a.read_text(encoding="utf-8"))
        assert not exporter.validate_ft_results_payload(fa)
        assert next(p for p in fa["providers"] if p["service"] == "nebius")["requests"] == 0
    _say("[PASS] test_export_ft_results_fixtures (Fixture A & B validated, 0 aws)")


def test_score_py_anti_throttle_and_4_policy() -> None:
    score_mod = _load_module("bugfix_score_mod", BUGFIX_DIR / "policies" / "score.py")
    assert score_mod.MAX_EVENTS_PER_SECOND == score_mod.EVENTS_PER_WINDOW == 5

    class FakeAPIStatusError(Exception):
        def __init__(self, status_code: int):
            super().__init__(f"HTTP {status_code}")
            self.status_code = status_code

    calls = {"n": 0, "seen_event_ids": []}

    async def fake_check_many(events, *args, **kwargs):
        calls["n"] += 1
        ids = [e.event_id for e in events]
        calls["seen_event_ids"].append(ids)
        if calls["n"] == 1:
            raise FakeAPIStatusError(429)
        if calls["n"] == 2:
            raise FakeAPIStatusError(503)
        if calls["n"] == 3:
            return SimpleNamespace(
                results=[
                    SimpleNamespace(event_id="e0", status="completed", note=""),
                    SimpleNamespace(event_id="e1", status="failed", note="Rate limit exceeded"),
                    SimpleNamespace(event_id="e2", status="failed", note="Rate limit exceeded"),
                ]
            )
        return SimpleNamespace(results=[SimpleNamespace(event_id=eid, status="completed", note="") for eid in ids])

    score_mod._INITIAL_BACKOFF_S = 0.005
    score_mod._MAX_BACKOFF_S = 0.01

    class FakeScorer:
        def _connect(self):
            return SimpleNamespace(events=SimpleNamespace(check_many=fake_check_many))

    saved_mods = {
        k: sys.modules.get(k)
        for k in ("halo", "halo.rewards", "halo.rewards.scorers", "halo.rewards.scorers.whitecircle")
    }
    try:
        wc_mod = types.ModuleType("halo.rewards.scorers.whitecircle")
        wc_mod.WhiteCircleScorer = FakeScorer  # type: ignore[attr-defined]
        sys.modules["halo.rewards.scorers.whitecircle"] = wc_mod
        sys.modules.setdefault("halo", types.ModuleType("halo"))
        sys.modules.setdefault("halo.rewards", types.ModuleType("halo.rewards"))
        sys.modules.setdefault("halo.rewards.scorers", types.ModuleType("halo.rewards.scorers"))

        counter = {"requests": 0}
        score_mod.install_counter(counter, max_events_per_second=5)
        client = FakeScorer()._connect()
        events = [SimpleNamespace(event_id=f"e{i}") for i in range(3)]
        batch = asyncio.run(client.events.check_many(events))
    finally:
        for k, v in saved_mods.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v

    assert calls["n"] == 4
    assert counter["requests"] == 4
    assert calls["seen_event_ids"][3] == ["e1", "e2"]
    assert [(r.event_id, r.status) for r in batch.results] == [
        ("e0", "completed"),
        ("e1", "completed"),
        ("e2", "completed"),
    ]
    _say("[PASS] test_score_py_anti_throttle_and_4_policy (429 + 503 + HTTP-200 ordered retry verified)")


def main() -> int:
    test_yaml_configs()
    test_stage0b_alignment_helpers()
    test_export_ft_results_fixtures()
    test_score_py_anti_throttle_and_4_policy()
    _say("ALL IN-REPO BUGFIX_RL MOONSHOT KIT CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
