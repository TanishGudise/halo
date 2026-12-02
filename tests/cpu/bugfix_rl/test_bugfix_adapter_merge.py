"""The eval's LoRA path: an adapter of the recipes' shape (r on all seven projections of a tied-embedding Qwen3) merges
with Halo's merge tool into a plain checkpoint whose logits are the adapted model's, which vLLM then serves like any
model (bugfix_rl/eval.sh, ``ADAPTER``)."""

import pytest
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM

from halo.checkpoint.tools.adapter_merge import merge_peft_adapter
from tests.common.grown_vocab import build_word_level_checkpoint

_PROJECTIONS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def test_a_recipe_shaped_adapter_merges_into_the_adapted_model(tmp_path):
    torch.manual_seed(0)
    base_dir, adapter_dir, merged_dir = tmp_path / "base", tmp_path / "adapter", tmp_path / "merged"
    build_word_level_checkpoint(str(base_dir), tied=True)
    base = AutoModelForCausalLM.from_pretrained(base_dir, torch_dtype=torch.float32)
    assert base.config.tie_word_embeddings
    adapted = get_peft_model(base, LoraConfig(r=8, lora_alpha=16, target_modules=_PROJECTIONS, task_type="CAUSAL_LM"))
    with torch.no_grad():
        for name, parameter in adapted.named_parameters():
            if "lora_B" in name:
                parameter.normal_(std=0.02)
    adapted.save_pretrained(adapter_dir)
    adapted.peft_config["default"].base_model_name_or_path = str(base_dir)
    adapted.peft_config["default"].save_pretrained(adapter_dir)

    merge_peft_adapter(str(adapter_dir), str(merged_dir), dtype=torch.float32, verbose=False)

    tokens = torch.randint(0, base.config.vocab_size, (2, 12))
    merged = AutoModelForCausalLM.from_pretrained(merged_dir, torch_dtype=torch.float32)
    with torch.no_grad():
        expected = adapted(input_ids=tokens).logits
        found = merged(input_ids=tokens).logits
        unadapted = AutoModelForCausalLM.from_pretrained(base_dir, torch_dtype=torch.float32)(input_ids=tokens).logits
    assert not torch.allclose(expected, unadapted, atol=1e-4), (
        "the adapter changed nothing, so the test proves nothing"
    )
    torch.testing.assert_close(found, expected, atol=1e-4, rtol=1e-4)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
