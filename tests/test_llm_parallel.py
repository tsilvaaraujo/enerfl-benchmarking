from omegaconf import OmegaConf

import llm_pipeline


def _cfg():
    return OmegaConf.create(
        {
            "name": "dummy-model",
            "quantization": 4,
            "gradient_checkpointing": True,
            "lora": {"peft_lora_r": 8, "peft_lora_alpha": 16},
        }
    )


def _patch_loaders(monkeypatch, captured):
    def fake_from_pretrained(name, **kwargs):
        captured["name"] = name
        captured["kwargs"] = kwargs
        return object()

    monkeypatch.setattr(
        llm_pipeline.AutoModelForCausalLM, "from_pretrained", fake_from_pretrained
    )
    monkeypatch.setattr(
        llm_pipeline, "prepare_model_for_kbit_training", lambda m, **k: m
    )
    monkeypatch.setattr(llm_pipeline, "get_peft_model", lambda m, c: m)


def test_device_index_sets_per_rank_device_map(monkeypatch):
    captured = {}
    _patch_loaders(monkeypatch, captured)
    llm_pipeline.get_llm_model(_cfg(), device_index=3)
    assert captured["kwargs"]["device_map"] == {"": 3}


def test_no_device_index_leaves_placement_unset(monkeypatch):
    captured = {}
    _patch_loaders(monkeypatch, captured)
    llm_pipeline.get_llm_model(_cfg())
    assert "device_map" not in captured["kwargs"]
