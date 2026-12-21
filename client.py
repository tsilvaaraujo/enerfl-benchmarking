import copy
import os
import socket
import torch
import torch.nn as nn
from flwr.clientapp import ClientApp
from flwr.common import ArrayRecord, Context, Message, MetricRecord, RecordDict
from peft import get_peft_model_state_dict

from llm_pipeline import (
    build_training_arguments,
    build_llm_config,
    cosine_annealing,
    evaluate_llm,
    get_llm_model,
    get_tokenizer_and_data_collator,
    load_llm_data,
    set_llm_state,
    train_llm,
    train_llm_distributed,
)
from enerfl import ClientProfiler
from feddyn_client import regularize_grads, updated_grad_state
from moon import FeatureReturningModel, contrastive_loss
from sam import SAM
from scaffold import apply_control_correction, updated_client_control
from topk import flatten, sparsify
from task import GRAPH_MODELS, get_model, load_data, get_model_params, set_model_params


def _make_phase_log():
    try:
        from enerfl.energy import PhaseLogWriter
    except Exception:
        return None
    out_dir = os.environ.get("ENERGY_EVENTS_DIR", "/results/energy")
    host = socket.gethostname().split(".")[0]
    return PhaseLogWriter.for_host(out_dir, host=host)


def _phase_log_target():
    out_dir = os.environ.get("ENERGY_EVENTS_DIR", "/results/energy")
    host = socket.gethostname().split(".")[0]
    return out_dir, host


def _mark_idle(cp: ClientProfiler) -> None:
    """Mark the client idle after a round, mirroring the server wait phase.

    The client is dormant between rounds while the server aggregates and the
    slowest peer finishes. Emitting a wait marker here closes the last work
    phase so that idle time is attributed to wait instead of inflating it.
    """
    cp.mark("wait")


def _parallel_degree(forward_model) -> int:
    ids = getattr(forward_model, "device_ids", None)
    return len(ids) if ids else 1


app = ClientApp()

_FEDDYN_STATE_KEY = "feddyn_grad_state"


def _load_feddyn_state(context, model, device):
    if _FEDDYN_STATE_KEY in context.state:
        arrays = context.state[_FEDDYN_STATE_KEY].to_numpy_ndarrays()
        return [torch.from_numpy(a).to(device) for a in arrays]
    return [torch.zeros_like(p) for p in model.parameters()]


def _store_feddyn_state(context, grad_state) -> None:
    arrays = [g.detach().cpu().numpy() for g in grad_state]
    context.state[_FEDDYN_STATE_KEY] = ArrayRecord(arrays)


_MOON_PREV_KEY = "moon_prev_model"


def _frozen_copy(model):
    clone = copy.deepcopy(model)
    clone.eval()
    clone.requires_grad_(False)
    return clone


def _load_moon_prev(context, model):
    if _MOON_PREV_KEY not in context.state:
        return None
    prev = copy.deepcopy(model)
    set_model_params(prev, context.state[_MOON_PREV_KEY].to_numpy_ndarrays())
    prev.eval()
    prev.requires_grad_(False)
    return prev


def _store_moon_prev(context, model) -> None:
    context.state[_MOON_PREV_KEY] = ArrayRecord(get_model_params(model))


_SCAFFOLD_CONTROL_KEY = "scaffold_control"


def _load_scaffold_control(context, model, device):
    if _SCAFFOLD_CONTROL_KEY in context.state:
        arrays = context.state[_SCAFFOLD_CONTROL_KEY].to_numpy_ndarrays()
        return [torch.from_numpy(a).to(device) for a in arrays]
    return [torch.zeros_like(t) for t in model.state_dict().values()]


def _store_scaffold_control(context, client_control) -> None:
    arrays = [c.detach().cpu().numpy() for c in client_control]
    context.state[_SCAFFOLD_CONTROL_KEY] = ArrayRecord(arrays)


_TOPK_RESIDUAL_KEY = "topk_residual"


def _load_topk_residual(context, dim, device):
    if _TOPK_RESIDUAL_KEY in context.state:
        array = context.state[_TOPK_RESIDUAL_KEY].to_numpy_ndarrays()[0]
        return torch.from_numpy(array).to(device)
    return torch.zeros(dim, device=device)


def _store_topk_residual(context, residual) -> None:
    context.state[_TOPK_RESIDUAL_KEY] = ArrayRecord([residual.detach().cpu().numpy()])


def _is_llm_run() -> bool:
    model_name = os.environ.get("MODEL_NAME", "").strip()
    return model_name == "OpenLLaMA"


def _is_graph_run() -> bool:
    return os.environ.get("MODEL_NAME", "").strip() in GRAPH_MODELS


def _resolve_gpu_count(device) -> int:
    if device.type != "cuda":
        return 1
    available = torch.cuda.device_count()
    want = os.environ.get("CLIENT_GPUS", "1").strip().lower()
    if want in ("all", "max"):
        return available
    try:
        requested = int(want)
    except ValueError:
        return 1
    if requested <= 0:
        return 1
    return min(requested, available)


def _forward_model(model, device, parallelizable: bool, is_graph: bool = False):
    if not parallelizable:
        return model
    count = _resolve_gpu_count(device)
    if device.type == "cuda" and count > 1:
        device_ids = list(range(count))
        if is_graph:
            from torch_geometric.nn import DataParallel as GeoDataParallel

            wrapped = GeoDataParallel(model, device_ids=device_ids)
        else:
            wrapped = nn.DataParallel(model, device_ids=device_ids)
        print(f"[device] data-parallel across {count} gpus", flush=True)
        return wrapped
    return model


def _extract_batch(batch, device, graph_parallel=False):
    if graph_parallel and isinstance(batch, list):
        labels = torch.cat([d.y for d in batch]).view(-1).long().to(device)
        return batch, labels
    if hasattr(batch, "edge_index"):
        batch = batch.to(device)
        return batch, batch.y.view(-1).long()
    if isinstance(batch, (list, tuple)):
        inputs, labels = batch
    elif isinstance(batch, dict):
        inputs = batch.get("inputs")
        if inputs is None:
            inputs = batch.get("input_ids")
        labels = batch.get("labels")
        if labels is None:
            labels = batch.get("label")
    else:
        raise ValueError("Unsupported batch type for training.")
    return inputs.to(device), labels.to(device)


def _log_device(device) -> None:
    if device.type != "cuda":
        print(f"[device] using {device}", flush=True)
        return
    count = torch.cuda.device_count()
    index = device.index if device.index is not None else torch.cuda.current_device()
    name = torch.cuda.get_device_name(index)
    print(
        f"[device] using cuda:{index} ({name}) of {count} visible gpu(s)",
        flush=True,
    )


@app.train()
def train(msg: Message, context: Context):
    show_profiler_summary = os.environ.get("PROFILER_SUMMARY", "").lower() in (
        "1",
        "true",
        "on",
    )
    algo_name = os.environ.get("ALGO", "FedAvg")
    profiler_enabled = bool(context.run_config.get("profiler-enabled", True))

    if _is_llm_run():
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")
        cp = ClientProfiler(
            algorithm_name=algo_name,
            enabled=profiler_enabled,
            phase_log=_make_phase_log(),
        )

        cfg = build_llm_config(context.run_config)
        partition_id = context.node_config.get("partition-id", 0)
        num_partitions = context.node_config.get("num-partitions", 1)
        num_rounds = context.run_config.get("num-server-rounds", 1)

        with cp.stage("data_loading"):
            trainset, _ = load_llm_data(partition_id, num_partitions, cfg.dataset.name)
            tokenizer, formatting_func = get_tokenizer_and_data_collator(cfg.model.name)

        new_lr = cosine_annealing(
            msg.content["config"]["server-round"],
            num_rounds,
            cfg.train.learning_rate_max,
            cfg.train.learning_rate_min,
        )
        save_path = msg.content["config"].get("save_path", "")
        llm_gpus = (
            _resolve_gpu_count(torch.device("cuda"))
            if torch.cuda.is_available()
            else 1
        )

        if llm_gpus > 1:
            print(f"[device] llm ddp across {llm_gpus} gpus", flush=True)
            init_state = msg.content["arrays"].to_torch_state_dict()
            payload = train_llm_distributed(
                cfg,
                init_state,
                trainset,
                cfg.train.seq_length,
                new_lr,
                save_path,
                llm_gpus,
                _phase_log_target() if profiler_enabled else None,
            )
            train_loss = payload["train_loss"]
            phase_times = payload["phase_times"]
            with cp.stage("model_serialization"):
                model_record = ArrayRecord(payload["state"])
        else:
            with cp.stage("model_creation"):
                model = get_llm_model(cfg.model)

            with cp.stage("model_deserialization"):
                set_llm_state(model, msg.content["arrays"].to_torch_state_dict())

            with cp.stage("local_training"):
                training_args = build_training_arguments(cfg, save_path)
                training_args.learning_rate = new_lr
                results = train_llm(
                    model=model,
                    tokenizer=tokenizer,
                    formatting_func=formatting_func,
                    training_args=training_args,
                    trainset=trainset,
                    seq_length=cfg.train.seq_length,
                )
            train_loss = getattr(results, "training_loss", 0.0)
            phase_times = {}

            with cp.stage("model_serialization"):
                peft_state = {
                    k: v.detach().cpu().to(torch.float32)
                    for k, v in get_peft_model_state_dict(model).items()
                }
                model_record = ArrayRecord(peft_state)

        metrics = {
            "num-examples": len(trainset),
            "train_loss": train_loss,
            "client-gpus": float(llm_gpus),
        }
        metrics.update(cp.to_metric_record())
        metrics.update(phase_times)
        metric_record = MetricRecord(metrics)
        content = RecordDict({"arrays": model_record, "metrics": metric_record})

        if show_profiler_summary:
            cp.summary()

        _mark_idle(cp)
        return Message(content=content, reply_to=msg)

    cp = ClientProfiler(
        algorithm_name=algo_name,
        enabled=profiler_enabled,
        phase_log=_make_phase_log(),
    )

    with cp.stage("model_creation"):
        model = get_model()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)
        _log_device(device)

    with cp.stage("model_deserialization"):
        ndarrays = msg.content["arrays"].to_numpy_ndarrays()
        set_model_params(model, ndarrays)

    global_params = [p.detach().clone() for p in model.parameters()]

    graph_run = _is_graph_run()
    graph_parallel = (
        graph_run
        and algo_name != "MOON"
        and device.type == "cuda"
        and _resolve_gpu_count(device) > 1
    )

    with cp.stage("data_loading"):
        partition_id = context.node_config.get("partition-id", 0)
        num_partitions = context.node_config.get("num-partitions", 1)
        trainloader, _ = load_data(
            partition_id, num_partitions, use_data_list=graph_parallel
        )

    with cp.stage("local_training"):
        model.train()
        criterion = nn.CrossEntropyLoss()
        use_sam = algo_name == "FedSAM"
        use_feddyn = algo_name == "FedDyn"
        use_moon = algo_name == "MOON"
        use_scaffold = algo_name == "SCAFFOLD"
        use_topk = algo_name == "TopK"
        forward_model = _forward_model(
            model,
            device,
            parallelizable=graph_parallel if graph_run else not use_moon,
            is_graph=graph_run,
        )
        if use_sam:
            rho = float(os.environ.get("SAM_RHO", "0.05") or 0.05)
            optimizer = SAM(
                model.parameters(), torch.optim.SGD, rho=rho, lr=0.01, momentum=0.9
            )
        else:
            optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
        proximal_mu = msg.content["config"].get("proximal-mu", 0.0)
        if use_feddyn:
            feddyn_alpha = float(os.environ.get("FEDDYN_ALPHA", "0.1") or 0.1)
            grad_state = _load_feddyn_state(context, model, device)
        if use_moon:
            moon_mu = float(os.environ.get("MOON_MU", "1.0") or 1.0)
            moon_tau = float(os.environ.get("MOON_TAU", "0.5") or 0.5)
            model_name = os.environ.get("MODEL_NAME", "EfficientNet-B0")
            moon_parallel = device.type == "cuda" and not graph_run
            global_model = _frozen_copy(model)
            prev_model = _load_moon_prev(context, model)
            moon_model = _forward_model(
                FeatureReturningModel(model, model_name),
                device,
                parallelizable=moon_parallel,
            )
            moon_global = _forward_model(
                FeatureReturningModel(global_model, model_name),
                device,
                parallelizable=moon_parallel,
            )
            moon_prev = (
                _forward_model(
                    FeatureReturningModel(prev_model, model_name),
                    device,
                    parallelizable=moon_parallel,
                )
                if prev_model is not None
                else None
            )
            forward_model = moon_model
        if use_scaffold:
            scaffold_lr = 0.01
            control = [
                torch.from_numpy(a).to(device)
                for a in msg.content["control"].to_numpy_ndarrays()
            ]
            client_control = _load_scaffold_control(context, model, device)
            global_state = [t.detach().clone() for t in model.state_dict().values()]
            scaffold_steps = 0
        if use_topk:
            topk_fraction = float(os.environ.get("TOPK_FRACTION", "0.1") or 0.1)
            topk_global_flat = flatten(list(model.state_dict().values()))
            topk_residual = _load_topk_residual(
                context, topk_global_flat.numel(), device
            )
        for batch in trainloader:
            inputs, labels = _extract_batch(batch, device, graph_parallel)
            if use_sam:
                optimizer.zero_grad()
                criterion(forward_model(inputs), labels).backward()
                optimizer.first_step(zero_grad=True)
                criterion(forward_model(inputs), labels).backward()
                optimizer.second_step(zero_grad=True)
                continue
            if use_moon:
                optimizer.zero_grad()
                logits, z = moon_model(inputs)
                loss = criterion(logits, labels)
                if moon_prev is not None:
                    with torch.no_grad():
                        _, z_global = moon_global(inputs)
                        _, z_prev = moon_prev(inputs)
                    loss = loss + moon_mu * contrastive_loss(
                        z, z_global, z_prev, moon_tau
                    )
                loss.backward()
                optimizer.step()
                continue
            if use_scaffold:
                optimizer.zero_grad()
                loss = criterion(forward_model(inputs), labels)
                loss.backward()
                apply_control_correction(model, control, client_control)
                optimizer.step()
                scaffold_steps += 1
                continue
            optimizer.zero_grad()
            outputs = forward_model(inputs)
            loss = criterion(outputs, labels)
            if proximal_mu > 0:
                proximal_term = 0.0
                for local_param, global_param in zip(
                    model.parameters(), global_params
                ):
                    proximal_term += (local_param - global_param).norm(2) ** 2
                loss = loss + (proximal_mu / 2) * proximal_term
            loss.backward()
            if use_feddyn:
                regularize_grads(
                    model.parameters(), global_params, grad_state, feddyn_alpha
                )
            optimizer.step()
        if use_feddyn:
            grad_state = updated_grad_state(
                grad_state, list(model.parameters()), global_params, feddyn_alpha
            )
            _store_feddyn_state(context, grad_state)
        if use_moon:
            _store_moon_prev(context, model)
        if use_scaffold:
            local_state = list(model.state_dict().values())
            client_control = updated_client_control(
                client_control, control, global_state, local_state, scaffold_steps, scaffold_lr
            )
            _store_scaffold_control(context, client_control)

    with cp.stage("model_serialization"):
        if use_topk:
            local_flat = flatten(list(model.state_dict().values()))
            indices, values, topk_residual = sparsify(
                local_flat - topk_global_flat, topk_residual, topk_fraction
            )
            _store_topk_residual(context, topk_residual)
            payload = {
                "topk_indices": ArrayRecord([indices.cpu().numpy()]),
                "topk_values": ArrayRecord([values.cpu().numpy()]),
            }
        else:
            payload = {"arrays": ArrayRecord(get_model_params(model))}

    metrics = {
        "num-examples": len(trainloader.dataset),
        "client-gpus": float(_parallel_degree(forward_model)),
    }
    if use_scaffold:
        metrics["scaffold-steps"] = float(scaffold_steps)
    metrics.update(cp.to_metric_record())
    metric_record = MetricRecord(metrics)
    content = RecordDict({**payload, "metrics": metric_record})

    if show_profiler_summary:
        cp.summary()

    _mark_idle(cp)
    return Message(content=content, reply_to=msg)

@app.evaluate()
def evaluate(msg: Message, context: Context):
    show_profiler_summary = False
    algo_name = os.environ.get("ALGO", "FedAvg")
    profiler_enabled = bool(context.run_config.get("profiler-enabled", True))

    if _is_llm_run():
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")
        cp = ClientProfiler(
            algorithm_name=algo_name,
            enabled=profiler_enabled,
            phase_log=_make_phase_log(),
        )

        cfg = build_llm_config(context.run_config)
        partition_id = context.node_config.get("partition-id", 0)
        num_partitions = context.node_config.get("num-partitions", 1)

        with cp.stage("data_loading"):
            _, evalset = load_llm_data(partition_id, num_partitions, cfg.dataset.name)
            tokenizer, formatting_func = get_tokenizer_and_data_collator(cfg.model.name)

        with cp.stage("model_creation"):
            model = get_llm_model(cfg.model)

        with cp.stage("model_deserialization"):
            set_llm_state(model, msg.content["arrays"].to_torch_state_dict())

        with cp.stage("local_evaluation"):
            training_args = build_training_arguments(cfg, "")
            eval_metrics = evaluate_llm(
                model=model,
                tokenizer=tokenizer,
                formatting_func=formatting_func,
                training_args=training_args,
                evalset=evalset,
                seq_length=cfg.train.seq_length,
            )
            eval_loss = float(eval_metrics.get("eval_loss", 0.0))

        metrics = {
            "num-examples": len(evalset),
            "test_logloss": eval_loss,
        }
        metrics.update(cp.to_metric_record())
        metric_record = MetricRecord(metrics)
        content = RecordDict({"metrics": metric_record})

        if show_profiler_summary:
            cp.summary()

        _mark_idle(cp)
        return Message(content=content, reply_to=msg)

    cp = ClientProfiler(
        algorithm_name=algo_name,
        enabled=profiler_enabled,
        phase_log=_make_phase_log(),
    )

    with cp.stage("model_creation"):
        model = get_model()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)
        _log_device(device)

    with cp.stage("model_deserialization"):
        ndarrays = msg.content["arrays"].to_numpy_ndarrays()
        set_model_params(model, ndarrays)

    with cp.stage("data_loading"):
        partition_id = context.node_config.get("partition-id", 0)
        num_partitions = context.node_config.get("num-partitions", 1)
        _, testloader = load_data(partition_id, num_partitions)

    with cp.stage("local_evaluation"):
        model.eval()
        criterion = nn.CrossEntropyLoss()
        loss = 0.0
        correct = 0
        total = 0
        with torch.no_grad():
            for batch in testloader:
                inputs, labels = _extract_batch(batch, device)
                outputs = model(inputs)
                loss += criterion(outputs, labels).item()
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        loss = loss / len(testloader)
        accuracy = correct / total

    metrics = {
        "num-examples": total,
        "test_logloss": loss,
        "accuracy": accuracy,
    }
    metrics.update(cp.to_metric_record())
    metric_record = MetricRecord(metrics)
    content = RecordDict({"metrics": metric_record})

    if show_profiler_summary:
        cp.summary()

    _mark_idle(cp)
    return Message(content=content, reply_to=msg)
