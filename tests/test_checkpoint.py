"""The weights file: config round trip, checks, loading, and files that must be refused."""

from __future__ import annotations

import dataclasses
import json
import pickle

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from tiny import TINY, TINY_NETWORKS, random_state, tiny_config, write_file, write_tiny

import tabvd
from tabvd.architectures import ARCHITECTURES
from tabvd.checkpoint import CONFIG_KEYS, FORMAT, check_config


def test_file_round_trip(tmp_path, architecture):
    path = tmp_path / "w.safetensors"
    written, state = write_tiny(path, architecture=architecture)
    config = tabvd.load_config(path)
    assert config == written and sorted(config) == sorted(CONFIG_KEYS)
    assert config["precision"] == "fp32" and config["tasks"] == ["classification", "regression"]
    assert config["name"] == "tiny" and config["network"] == TINY_NETWORKS[architecture]
    assert config["architecture"] == architecture
    with safe_open(str(path), framework="pt") as f:
        header = f.metadata()
        assert sorted(f.keys()) == sorted(state)
    assert sorted(header) == ["config", "format", "format_version"]
    assert header["format"] == FORMAT and header["format_version"] == "1"
    assert json.loads(header["config"]) == config
    model = tabvd.load_network(path, "classification")
    loaded = model.state_dict()
    assert list(loaded) == list(state) and all(k.startswith("net.") for k in loaded)
    assert all(torch.equal(loaded[k], state[k]) for k in state)
    assert config["num_parameters"] == sum(p.numel() for p in model.parameters())


def test_load_network_builds_fresh_eval_models(arch_file):
    a = tabvd.load_network(arch_file, "classification")
    b = tabvd.load_network(arch_file, "classification")
    assert a is not b and a.net is not b.net
    assert not a.training and not a.net.training
    assert a.task == "classification" and a.num_outputs == TINY["num_classes"]
    r = tabvd.load_network(arch_file, "regression")
    assert r.task == "regression" and r.num_outputs == TINY["num_quantiles"]
    assert all(not t.is_meta for t in r.state_dict().values())


def test_load_network_leaves_the_global_generator_alone(arch_file):
    torch.manual_seed(3)
    state = torch.get_rng_state()
    tabvd.load_network(arch_file, "classification")
    assert torch.equal(torch.get_rng_state(), state)


def test_task_the_file_does_not_serve_is_refused(tmp_path):
    path = tmp_path / "cls.safetensors"
    write_tiny(path, tasks=["classification"])
    tabvd.load_network(path, "classification")
    with pytest.raises(ValueError, match="does not serve the task 'regression'"):
        tabvd.load_network(path, "regression")


def test_config_checks(architecture):
    good, network = tiny_config(architecture), TINY_NETWORKS[architecture]
    check_config(good)
    assert list(ARCHITECTURES) == ["tabvd_v0_3b", "tabvd_v1_0"]
    assert all(module.NAME == name for name, module in ARCHITECTURES.items())
    # nothing named is imported
    with pytest.raises(ValueError, match="unknown architecture .*knows tabvd_v0_3b, tabvd_v1_0"):
        check_config({**good, "architecture": "tabvd.architectures.tabvd_v0_3b:TabVDV0p3b"})
    with pytest.raises(ValueError, match="unknown architecture"):
        check_config({**good, "architecture": "tabqn_bins_readout"})  # the key before 0.2.0
    with pytest.raises(ValueError, match="unknown architecture"):
        check_config({**good, "architecture": ["tabvd_v0_3b"]})
    with pytest.raises(ValueError, match="config keys"):
        check_config({**good, "extra": {}})
    with pytest.raises(ValueError, match="config keys"):
        check_config({k: v for k, v in good.items() if k != "tasks"})
    with pytest.raises(ValueError, match="network fields"):
        check_config({**good, "network": {**network, "network": "os:system"}})
    with pytest.raises(ValueError, match="network fields"):
        check_config({**good, "network": {k: v for k, v in network.items() if k != "num_classes"}})
    with pytest.raises(ValueError, match="num_icl_layers must be an integer"):
        check_config({**good, "network": {**network, "num_icl_layers": "2"}})
    with pytest.raises(ValueError, match="num_icl_layers must be at most"):
        check_config({**good, "network": {**network, "num_icl_layers": 200_000}})
    with pytest.raises(ValueError, match="precision"):
        check_config({**good, "precision": "fp16"})
    for tasks in (["ranking"], [], ["classification", "classification"], "classification"):
        with pytest.raises(ValueError, match="tasks"):
            check_config({**good, "tasks": tasks})
    for count in ("many", -1, True):
        with pytest.raises(ValueError, match="num_parameters"):
            check_config({**good, "num_parameters": count})
    with pytest.raises(ValueError, match="name"):
        check_config({**good, "name": {"a": 1}})


def test_network_config_is_strict_and_frozen(architecture):
    module, network = ARCHITECTURES[architecture], TINY_NETWORKS[architecture]
    cfg = module.parse_config(network)
    assert isinstance(cfg, module.Config)
    assert dataclasses.asdict(cfg) == network
    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.num_classes = 3  # type: ignore[misc]
    with pytest.raises(ValueError, match="divisible"):
        module.parse_config({**network, "icl_channels": 25})
    with pytest.raises(ValueError, match="network fields"):
        module.parse_config({**network, "extra": 1})
    with pytest.raises(ValueError, match="JSON object"):
        module.parse_config([1, 2])


def test_files_that_are_not_weights_files_are_refused(tmp_path, arch_file):
    bare = tmp_path / "bare.safetensors"
    save_file({"x": torch.zeros(2)}, str(bare))
    with pytest.raises(ValueError, match="not a tabvd-weights file"):
        tabvd.load_config(bare)
    cut = tmp_path / "cut.safetensors"
    cut.write_bytes(arch_file.read_bytes()[:-100])
    with pytest.raises(ValueError, match="cut.safetensors cannot be read as a safetensors file"):
        tabvd.load_config(cut)
    pickled = tmp_path / "pickled.safetensors"
    pickled.write_bytes(pickle.dumps({"weights": [1.0, 2.0]}))
    with pytest.raises(ValueError, match="cannot be read as a safetensors file"):
        tabvd.load_network(pickled, "classification")
    with pytest.raises(ValueError, match="cannot be read as a safetensors file"):
        tabvd.load_config(tmp_path)  # a directory
    with pytest.raises(FileNotFoundError, match="no weights file"):
        tabvd.load_config(tmp_path / "missing.safetensors")


def test_tensors_that_do_not_fit_are_refused(tmp_path, architecture):
    state, count = random_state(TINY_NETWORKS[architecture], architecture=architecture)
    config = {**tiny_config(architecture), "num_parameters": count}
    name = "net.icl_block.y_lin.weight"

    def refused(tensors, match, **changes):
        path = tmp_path / "bad.safetensors"
        write_file(path, {**config, **changes}, tensors)
        with pytest.raises(ValueError, match=match):
            tabvd.load_network(path, "classification")

    refused({k: v for k, v in state.items() if k != name}, "missing .*y_lin")
    refused({**state, "net.extra": torch.zeros(1)}, "unexpected .*net.extra")
    refused({**state, name: torch.zeros(3, 3)}, "different .*y_lin")
    refused({**state, name: state[name].double()}, "different .*F64")
    refused({k: v.half() for k, v in state.items()}, "different .*F16")
    refused(state, "the header says", num_parameters=count + 1)


def test_the_weights_of_another_architecture_are_refused(tmp_path):
    """The same sizes under the other architecture name: the neighbour layers of v1.0 are missing or left over."""
    network = TINY_NETWORKS["tabvd_v1_0"]
    for held, named, match in (("tabvd_v0_3b", "tabvd_v1_0", "missing .*nl_lin"),
                               ("tabvd_v1_0", "tabvd_v0_3b", "unexpected .*nl_lin")):
        state, count = random_state(network, architecture=held)
        path = tmp_path / f"{held}.safetensors"
        write_file(path, {**tiny_config(named, **network), "num_parameters": count}, state)
        with pytest.raises(ValueError, match=match):
            tabvd.load_network(path, "classification")


def test_a_header_cannot_make_the_loader_allocate(tmp_path, architecture):
    """Sizes in the header are compared with the file's tensors before anything is allocated."""
    state, count = random_state(TINY_NETWORKS[architecture], architecture=architecture)
    path = tmp_path / "wide.safetensors"
    config = tiny_config(architecture, num_quantiles=10**9, icl_channels=2**20)
    write_file(path, {**config, "num_parameters": count}, state)
    with pytest.raises(ValueError, match="do not fit the architecture"):
        tabvd.load_network(path, "regression")


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_save_network_round_trip(tmp_path, arch_file, architecture, task):
    """A model changed after loading (as fine-tuning does) saved and loaded back: the same config and state dict."""
    model = tabvd.load_network(arch_file, task)
    with torch.no_grad():
        model.net.icl_block.y_lin.weight.add_(0.25)
    path = tmp_path / "tuned.safetensors"
    written = tabvd.save_network(path, model, name="tiny-tuned", tasks=[task], precision="bf16")
    config = tabvd.load_config(path)
    assert config == written
    assert config["name"] == "tiny-tuned" and config["architecture"] == model.architecture == architecture
    assert config["network"] == TINY_NETWORKS[architecture] == dataclasses.asdict(model.config)
    assert config["tasks"] == [task] and config["precision"] == "bf16"
    assert config["num_parameters"] == sum(p.numel() for p in model.parameters())
    back = tabvd.load_network(path, task)
    state, loaded = model.state_dict(), back.state_dict()
    assert list(loaded) == list(state)
    assert all(loaded[k].dtype == state[k].dtype and torch.equal(loaded[k], state[k]) for k in state)
    with pytest.raises(FileExistsError, match="overwrites nothing"):
        tabvd.save_network(path, model, name="tiny-tuned", tasks=[task], precision="bf16")
    with pytest.raises(ValueError, match="precision"):
        tabvd.save_network(tmp_path / "other.safetensors", model, name="x", tasks=[task], precision="fp16")
    assert not (tmp_path / "other.safetensors").exists()
