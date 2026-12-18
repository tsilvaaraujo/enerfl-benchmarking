import prefetch


def _patch(monkeypatch, calls):
    monkeypatch.setattr(
        prefetch,
        "_hf_specs",
        lambda: {
            "FEMNIST": {"hf_id": "flwrlabs/femnist"},
            "Ambient Acoustic Context": {
                "hf_id": "speech_commands",
                "subset": "v0.02",
            },
        },
    )
    monkeypatch.setattr(prefetch, "_graph_names", lambda: {"ogbg-molhiv", "ogbg-ppa"})
    monkeypatch.setattr(
        prefetch,
        "prefetch_hf",
        lambda hf_id, subset=None: calls.append(("hf", hf_id, subset)),
    )
    monkeypatch.setattr(
        prefetch,
        "prefetch_graph",
        lambda name, root: calls.append(("graph", name, root)),
    )
    monkeypatch.setattr(
        prefetch,
        "prefetch_llm_model",
        lambda model_id: calls.append(("llm", model_id)),
    )


def test_dispatches_graph_and_hf_by_name(monkeypatch):
    calls = []
    _patch(monkeypatch, calls)
    rc = prefetch.main(["ogbg-ppa", "FEMNIST", "--graph-root", "/cache/ogb"])
    assert rc == 0
    assert ("graph", "ogbg-ppa", "/cache/ogb") in calls
    assert ("hf", "flwrlabs/femnist", None) in calls


def test_all_expands_to_every_known_dataset(monkeypatch):
    calls = []
    _patch(monkeypatch, calls)
    rc = prefetch.main(["all", "--graph-root", "/cache/ogb"])
    assert rc == 0
    names = {c[1] for c in calls}
    assert {"ogbg-molhiv", "ogbg-ppa", "flwrlabs/femnist", "speech_commands"} <= names


def test_subset_is_forwarded_for_audio(monkeypatch):
    calls = []
    _patch(monkeypatch, calls)
    prefetch.main(["Ambient Acoustic Context"])
    assert ("hf", "speech_commands", "v0.02") in calls


def test_unknown_dataset_is_reported_as_failure(monkeypatch):
    calls = []
    _patch(monkeypatch, calls)
    rc = prefetch.main(["not-a-dataset"])
    assert rc == 1


def test_llm_model_flag_triggers_model_prefetch(monkeypatch):
    calls = []
    _patch(monkeypatch, calls)
    rc = prefetch.main(["ogbg-molhiv", "--llm-model", "openlm-research/open_llama_7b"])
    assert rc == 0
    assert ("llm", "openlm-research/open_llama_7b") in calls
