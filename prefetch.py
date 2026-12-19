"""Prefetch datasets and models into the offline cache for air-gapped compute nodes."""
import argparse
import os
import sys


def _hf_specs():
    from task import DATASET_REGISTRY

    return DATASET_REGISTRY


def _graph_names():
    from task import GRAPH_DATASETS

    return set(GRAPH_DATASETS)


def prefetch_hf(hf_id, subset=None):
    from flwr_datasets import FederatedDataset
    from flwr_datasets.partitioner import IidPartitioner

    fds = FederatedDataset(
        dataset=hf_id,
        subset=subset,
        partitioners={"train": IidPartitioner(num_partitions=1)},
        trust_remote_code=True,
    )
    fds.load_partition(0, "train")


def prefetch_graph(name, root):
    from ogb.graphproppred import PygGraphPropPredDataset

    from graph import register_pyg_safe_globals

    register_pyg_safe_globals()
    PygGraphPropPredDataset(name=name, root=root)


def prefetch_llm_model(model_id):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from llm_pipeline import relax_protobuf_runtime_check

    relax_protobuf_runtime_check()
    AutoTokenizer.from_pretrained(model_id, use_fast=False, legacy=True)
    AutoModelForCausalLM.from_pretrained(model_id)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Prefetch datasets and models into the offline cache."
    )
    parser.add_argument(
        "datasets",
        nargs="*",
        help="Dataset names to prefetch, or 'all'. Defaults to 'all'.",
    )
    parser.add_argument(
        "--graph-root",
        default=os.environ.get("GRAPH_DATA_ROOT", "data_graph"),
        help="Root directory for OGB graph datasets.",
    )
    parser.add_argument(
        "--llm-model",
        default=None,
        help="Hugging Face id of an LLM base model to prefetch (weights and tokenizer).",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List the known dataset names and exit.",
    )
    args = parser.parse_args(argv)

    hf_specs = _hf_specs()
    graph_names = _graph_names()
    known = sorted(set(hf_specs) | graph_names)

    if args.list:
        for name in known:
            kind = "graph" if name in graph_names else "hf"
            print(f"{name}\t{kind}")
        return 0

    requested = args.datasets or ["all"]
    if requested == ["all"]:
        requested = known

    failures = []
    for name in requested:
        try:
            if name in graph_names:
                print(f"[prefetch] graph {name} -> {args.graph_root}", flush=True)
                prefetch_graph(name, args.graph_root)
            elif name in hf_specs:
                spec = hf_specs[name]
                print(f"[prefetch] hf {name} ({spec['hf_id']})", flush=True)
                prefetch_hf(spec["hf_id"], spec.get("subset"))
            else:
                raise KeyError(f"unknown dataset {name!r}, see --list")
        except Exception as exc:
            print(f"[prefetch] FAILED {name}: {exc}", file=sys.stderr, flush=True)
            failures.append(name)

    if args.llm_model:
        try:
            print(f"[prefetch] llm model {args.llm_model}", flush=True)
            prefetch_llm_model(args.llm_model)
        except Exception as exc:
            print(
                f"[prefetch] FAILED llm model {args.llm_model}: {exc}",
                file=sys.stderr,
                flush=True,
            )
            failures.append(args.llm_model)

    if failures:
        print(
            f"[prefetch] {len(failures)} failed: {', '.join(failures)}",
            file=sys.stderr,
        )
        return 1
    print("[prefetch] done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
