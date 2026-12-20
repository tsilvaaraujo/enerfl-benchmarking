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


def test_model_load_disables_hub_kernels(monkeypatch):
    captured = {}
    _patch_loaders(monkeypatch, captured)
    llm_pipeline.get_llm_model(_cfg())
    assert captured["kwargs"]["use_kernels"] is False


def test_build_phase_log_none_target_returns_none():
    assert llm_pipeline._build_phase_log(None) is None


def test_distributed_forwards_phase_log_target_to_spawn(monkeypatch):
    import torch
    import torch.multiprocessing as mp

    captured = {}

    def fake_spawn(fn, args, nprocs, join):
        captured["args"] = args
        captured["nprocs"] = nprocs
        torch.save(
            {"state": {}, "train_loss": 0.5, "phase_times": {"local_training_time": 1.0}},
            args[-1],
        )

    monkeypatch.setattr(mp, "spawn", fake_spawn)
    payload = llm_pipeline.train_llm_distributed(
        cfg=object(),
        init_state={},
        trainset=[],
        seq_length=8,
        new_lr=1e-4,
        save_path="",
        num_processes=4,
        phase_log_target=("/results/energy", "node0"),
    )
    assert captured["nprocs"] == 4
    assert captured["args"][-2] == ("/results/energy", "node0")
    assert payload["train_loss"] == 0.5
    assert payload["phase_times"]["local_training_time"] == 1.0
