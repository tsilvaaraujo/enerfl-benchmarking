import math
import os
import tempfile
from datetime import datetime
from typing import Any

import torch
from flwr.common.config import unflatten_dict
from flwr_datasets import FederatedDataset
from flwr_datasets.partitioner import IidPartitioner
from omegaconf import DictConfig
from peft import LoraConfig, get_peft_model
from peft import get_peft_model_state_dict, set_peft_model_state_dict
from peft.utils import prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTTrainer, SFTConfig

FDS = None


def replace_keys(input_dict: dict[str, Any], match: str = "-", target: str = "_") -> dict[str, Any]:
    """Recursively replace match string with target string in dictionary keys."""
    new_dict = {}
    for key, value in input_dict.items():
        new_key = key.replace(match, target)
        if isinstance(value, dict):
            new_dict[new_key] = replace_keys(value, match, target)
        else:
            new_dict[new_key] = value
    return new_dict


def build_llm_config(run_config: dict[str, Any]) -> DictConfig:
    cfg = DictConfig(replace_keys(unflatten_dict(run_config)))
    return cfg


def formatting_prompts_func(example: dict[str, Any]) -> str:
    mssg = (
        "Below is an instruction that describes a task. "
        "Write a response that appropriately completes the request."
    )
    instruction = example["instruction"]
    inp = example.get("input", "")
    resp = example.get("response") or example.get("output") or ""
    if inp:
        return (
            f"{mssg}\n### Instruction:\n{instruction}\n"
            f"### Input:\n{inp}\n### Response: {resp}"
        )
    return (
        f"{mssg}\n### Instruction:\n{instruction}\n"
        f"### Response: {resp}"
    )


def relax_protobuf_runtime_check():
    """Disable protobuf's gencode/runtime guard so the stable SentencePiece proto loads."""
    try:
        from google.protobuf import runtime_version
    except ImportError:
        return
    runtime_version.ValidateProtobufRuntimeVersion = lambda *args, **kwargs: None


def get_tokenizer_and_data_collator(model_name: str):
    relax_protobuf_runtime_check()
    tokenizer = AutoTokenizer.from_pretrained(
        model_name, use_fast=False, legacy=True, padding_side="right"
    )
    tokenizer.pad_token = tokenizer.eos_token
    return tokenizer, formatting_prompts_func


def load_llm_data(partition_id: int, num_partitions: int, dataset_name: str):
    global FDS
    if FDS is None:
        partitioner = IidPartitioner(num_partitions=num_partitions)
        FDS = FederatedDataset(
            dataset=dataset_name,
            partitioners={"train": partitioner},
            trust_remote_code=True,
        )
    client_data = FDS.load_partition(partition_id, "train")
    if "output" in client_data.column_names:
        client_data = client_data.rename_column("output", "response")
    split = client_data.train_test_split(test_size=0.2, seed=42)
    return split["train"], split["test"]


def cosine_annealing(
    current_round: int,
    total_round: int,
    lrate_max: float = 0.001,
    lrate_min: float = 0.0,
) -> float:
    cos_inner = math.pi * current_round / total_round
    return lrate_min + 0.5 * (lrate_max - lrate_min) * (1 + math.cos(cos_inner))


def get_llm_model(model_cfg: DictConfig, device_index=None):
    if model_cfg.quantization == 4:
        quantization_config = BitsAndBytesConfig(load_in_4bit=True)
    elif model_cfg.quantization == 8:
        quantization_config = BitsAndBytesConfig(load_in_8bit=True)
    else:
        raise ValueError(
            "Use 4-bit or 8-bit quantization. "
            f"You passed: {model_cfg.quantization}"
        )

    torch_dtype = getattr(model_cfg, "torch_dtype", None) or torch.bfloat16
    placement = {"device_map": {"": device_index}} if device_index is not None else {}
    model = AutoModelForCausalLM.from_pretrained(
        model_cfg.name,
        quantization_config=quantization_config,
        torch_dtype=torch_dtype,
        use_kernels=False,
        **placement,
    )

    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=model_cfg.gradient_checkpointing
    )

    peft_config = LoraConfig(
        r=model_cfg.lora.peft_lora_r,
        lora_alpha=model_cfg.lora.peft_lora_alpha,
        lora_dropout=0.075,
        task_type="CAUSAL_LM",
    )

    return get_peft_model(model, peft_config)


def get_llm_initial_arrays(cfg: DictConfig):
    model = get_llm_model(cfg.model)
    return get_peft_model_state_dict(model)


def set_llm_state(model, arrays) -> None:
    set_peft_model_state_dict(model, arrays)


def build_training_arguments(cfg: DictConfig, save_path: str) -> SFTConfig:
    args_dict = dict(cfg.train.training_arguments)

    if not save_path:
        save_path = os.path.join(tempfile.gettempdir(), "enerfl-trainer")
    os.makedirs(save_path, exist_ok=True)
    args_dict["output_dir"] = save_path
    if not torch.cuda.is_available():
        args_dict.setdefault("bf16", False)
        args_dict.setdefault("fp16", False)
        args_dict.setdefault("use_cpu", True)
    return SFTConfig(**args_dict)


def make_save_path(base_dir: str = "results") -> str:
    folder_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    save_path = os.path.join(os.getcwd(), f"{base_dir}/{folder_name}")
    os.makedirs(save_path, exist_ok=True)
    return save_path


def train_llm(
    model,
    tokenizer,
    formatting_func,
    training_args: SFTConfig,
    trainset,
    seq_length: int,
):
    training_args.max_seq_length = seq_length
    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        args=training_args,
        train_dataset=trainset,
        formatting_func=formatting_func,
    )
    return trainer.train()


def _build_phase_log(phase_log_target):
    if phase_log_target is None:
        return None
    try:
        from enerfl.energy import PhaseLogWriter

        out_dir, host = phase_log_target
        return PhaseLogWriter.for_host(out_dir, host=host)
    except Exception:
        return None


def _distributed_train_worker(
    rank, world_size, cfg, init_state, trainset, seq_length, new_lr,
    save_path, phase_log_target, result_path
):
    import time

    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29513")
    if torch.cuda.is_available():
        torch.cuda.set_device(rank)
        device_index = rank
    else:
        device_index = None

    phase_log = _build_phase_log(phase_log_target) if rank == 0 else None

    def mark(phase):
        if phase_log is not None:
            phase_log.mark(phase)

    phase_times = {}

    mark("model_creation")
    started = time.perf_counter()
    model = get_llm_model(cfg.model, device_index=device_index)
    phase_times["model_creation_time"] = time.perf_counter() - started

    mark("model_deserialization")
    started = time.perf_counter()
    set_peft_model_state_dict(model, init_state)
    tokenizer, formatting_func = get_tokenizer_and_data_collator(cfg.model.name)
    training_args = build_training_arguments(cfg, save_path)
    training_args.learning_rate = new_lr
    training_args.ddp_find_unused_parameters = False
    training_args.gradient_checkpointing_kwargs = {"use_reentrant": False}
    phase_times["model_deserialization_time"] = time.perf_counter() - started

    mark("local_training")
    started = time.perf_counter()
    results = train_llm(
        model, tokenizer, formatting_func, training_args, trainset, seq_length
    )
    phase_times["local_training_time"] = time.perf_counter() - started

    if rank == 0:
        state = {
            k: v.detach().cpu().to(torch.float32)
            for k, v in get_peft_model_state_dict(model).items()
        }
        torch.save(
            {
                "state": state,
                "train_loss": getattr(results, "training_loss", 0.0),
                "phase_times": phase_times,
            },
            result_path,
        )


def train_llm_distributed(
    cfg, init_state, trainset, seq_length, new_lr, save_path, num_processes,
    phase_log_target=None
):
    import torch.multiprocessing as mp

    result_path = os.path.join(tempfile.gettempdir(), f"enerfl-ddp-{os.getpid()}.pt")
    mp.spawn(
        _distributed_train_worker,
        args=(
            num_processes,
            cfg,
            init_state,
            trainset,
            seq_length,
            new_lr,
            save_path,
            phase_log_target,
            result_path,
        ),
        nprocs=num_processes,
        join=True,
    )
    payload = torch.load(result_path)
    os.remove(result_path)
    return payload


def evaluate_llm(
    model,
    tokenizer,
    formatting_func,
    training_args: SFTConfig,
    evalset,
    seq_length: int,
):
    training_args.max_seq_length = seq_length
    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        args=training_args,
        train_dataset=evalset,
        eval_dataset=evalset,
        formatting_func=formatting_func,
    )
    return trainer.evaluate()
