"""Measure frozen transplantation (T) and fresh-adapter continuation (F)."""

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace

import numpy as np
from peft import get_peft_model_state_dict, set_peft_model_state_dict
import torch

from audit import load_archives
from long_horizon_trajectories import copy_checkpoint, saved_config
from revision_paired_probe import checked_inputs
from revision_saved_audit import ROLES, read
from third_eye.cluster import require_compute_allocation, require_gpu_allocation
from third_eye.evaluation.final import load_final_manifest
from third_eye.evaluation.runner import generate_greedy, verify_completions
from third_eye.evaluation.verifiers import VerifierRegistry
from third_eye.io import digest, file_digest, write_json
from third_eye.training.hf_backend import HFBackend


PILOT_SEEDS = (2026110913, 2026110914, 2026110915, 2026110916)
FROZEN = "frozen_prior"


def check_zero_update(snapshot):
    matrices = {name: value for name, value in snapshot.items() if ".lora_B." in name}
    if len(matrices) * 2 != len(snapshot) or not matrices:
        raise ValueError("Expected only paired LoRA factor tensors")
    if any(torch.count_nonzero(value).item() for value in matrices.values()):
        raise ValueError("The archived parent has a nonzero LoRA weight update")


def install_prior(model, snapshot):
    """Stack a frozen adapter with PEFT's native additive LoRA forward pass."""
    model.add_adapter(FROZEN, deepcopy(model.peft_config["default"]))
    # PEFT promotes the original adapter to FP32 in get_peft_model(),
    # but add_adapter() initially uses the base layer's dtype. Match the
    # original modules before copying weights to avoid a BF16 round trip.
    for layer in model.modules():
        if not hasattr(layer, "lora_A") or FROZEN not in layer.lora_A:
            continue
        for factors in (layer.lora_A, layer.lora_B):
            factors[FROZEN].to(dtype=factors["default"].weight.dtype)
    set_peft_model_state_dict(model, snapshot, adapter_name=FROZEN)
    model.base_model.set_adapter([FROZEN, "default"])
    for name, param in model.named_parameters():
        if f".{FROZEN}." in name:
            param.requires_grad_(False)
        if param.requires_grad and ".default." not in name:
            raise ValueError(f"Unexpected trainable tensor: {name}")
    assert_prior(model, snapshot)


def assert_prior(model, snapshot):
    actual = get_peft_model_state_dict(model, adapter_name=FROZEN, save_embedding_layers=False)
    if actual.keys() != snapshot.keys() or any(
        actual[key].dtype != expected.dtype or not torch.equal(actual[key].cpu(), expected)
        for key, expected in snapshot.items()
    ):
        raise ValueError("Frozen prior adapter differs from its saved weights or dtype")


def checkpoint_path(parent, name, endpoints=None):
    root = endpoints if endpoints is not None and name.startswith("d0_") else parent
    return root / "checkpoints" / name


def load_states(backend, parent, seal, endpoints=None):
    for name in ("m0", "m1", "d0_direct", "d0_native"):
        source = checkpoint_path(parent, name, endpoints)
        expected = seal["states"][name]
        if file_digest(source / "state.json") != expected["state_sha256"]:
            raise ValueError(f"Archived state commitment differs for {name}")
        with tempfile.TemporaryDirectory() as folder:
            destination = Path(folder) / "adapter"
            metadata = copy_checkpoint(source, destination)
            backend.config = saved_config(metadata["config"])
            backend.load_checkpoint(destination)
            if backend.state_hash() != expected["adapter_hash"]:
                raise ValueError(f"Restored adapter differs for {name}")
            yield name, backend.snapshot()


def fixture_logits(backend, items):
    from third_eye.training.tokenization import format_prompt

    text = format_prompt(backend.tokenizer, items[0].prompt, backend.chat_kwargs)
    inputs = backend.tokenizer(text, return_tensors="pt", add_special_tokens=False).to(backend.device)
    with torch.inference_mode():
        return backend.model(**inputs, use_cache=False).logits[:, -1].float().cpu()


def score(backend, final, verifier, arrays, mode):
    rows = {}
    for role in ROLES:
        if role == "retention_test":
            continue
        m0, m1, native, direct = arrays[role][[0, 1, 2, 3]]
        mask = ~m0 & ~m1
        items = [item for item, take in zip(final[role], mask, strict=True) if take]
        answers = generate_greedy(backend, items, backend.config.protocol.max_new_tokens, [0] * len(items))
        passed = verify_completions(verifier, items, answers)
        rows[role] = [{"id": item.id, "m0": bool(m0[i]), "m1": bool(m1[i]),
                       "s": bool(native[i]), "d": bool(direct[i]), mode: bool(value)}
                      for item, value, i in zip(items, passed, np.flatnonzero(mask), strict=True)]
    return rows


def prepare(args, seeds=PILOT_SEEDS):
    if args.seed not in seeds:
        raise ValueError("Archived pilot is bound to its declared seeds")
    request = read(args.request)
    for field in ("manifest", "final_manifest"):
        if file_digest(request[field]) != request[field + "_sha256"]:
            raise ValueError(f"Sealed {field} differs")
    confirmation = read(args.confirmation)
    if not confirmation["passed"]:
        raise ValueError("Completed integrated confirmation required")
    parent = args.parents / str(args.seed)
    splits, batches = checked_inputs(SimpleNamespace(
        request=args.request, registry=args.registry, parent=parent,
        parent_sha256=confirmation["parent_completed_sha256"][str(args.seed)]))
    _, final = load_final_manifest(request["final_manifest"], request["manifest"])
    archive_seeds, arrays = load_archives(args.archives, read(args.audit_receipt))
    item_hashes = {r: digest([x.id for x in final[r]]) for r in ROLES}
    with np.load(args.archives[0], allow_pickle=False) as data:
        if json.loads(str(data["metadata"]))["item_hashes"] != item_hashes:
            raise ValueError("Pilot final item order does not match the cached predictions")
    cached = {r: v[archive_seeds.index(args.seed)] for r, v in arrays.items()}
    seal = read(parent / "commitment.json")
    direct, native = (seal["states"][f"d0_{arm}"] for arm in ("direct", "native"))
    donor = read(parent / "donors/0.json")
    if (direct["optimizer_seed"] != native["optimizer_seed"]
            or direct["batch_sha256"] != native["batch_sha256"]
            or direct["batch_sha256"] != donor["batch_sha256"]
            or direct["steps"] != native["steps"] or direct["steps"] != 25
            or direct["learning_rate"] != native["learning_rate"]
            or direct["start_hash"] != seal["states"]["m0"]["adapter_hash"]
            or native["start_hash"] != seal["states"]["m1"]["adapter_hash"]):
        raise ValueError("Archived direct and native training are not matched")
    cfg = saved_config(read(parent / "checkpoints/m0/state.json")["config"])
    if cfg.training.rank != 16 or cfg.model.name != "Qwen/Qwen3-4B":
        raise ValueError("Pilot requires the archived rank-16 Qwen3-4B configuration")
    return parent, splits, batches, final, cached, seal, direct, donor, cfg


def validate(args, seeds=PILOT_SEEDS, endpoints=None, binding=None):
    require_compute_allocation()
    from safetensors import safe_open
    from huggingface_hub import snapshot_download

    parent, _, _, _, _, seal, _, _, cfg = prepare(args, seeds)
    snapshot_download(cfg.model.name, revision=cfg.model.revision, local_files_only=True)
    with tempfile.TemporaryDirectory() as folder:
        for name in ("m0", "m1", "d0_direct", "d0_native"):
            source = checkpoint_path(parent, name, endpoints)
            if file_digest(source / "state.json") != seal["states"][name]["state_sha256"]:
                raise ValueError(f"Archive commitment differs for {name}")
            path = Path(folder) / name
            state = copy_checkpoint(source, path)
            with safe_open(path / "adapter_model.safetensors", framework="pt", device="cpu") as model:
                if name == "m0":
                    check_zero_update({k: model.get_tensor(k) for k in model.keys()})
            if state["adapter_hash"] != seal["states"][name]["adapter_hash"]:
                raise ValueError(f"Adapter identity differs for {name}")
    write_json(args.output, validation_record(args.seed, binding))


def validation_record(seed, binding=None):
    record = {"seed": seed, "passed": True, "source_sha256": file_digest(__file__)}
    if binding is not None:
        record["binding"] = binding
    return record


def initialize_arms(backend, states, splits):
    check_zero_update(states["m0"])
    backend.restore(states["m0"])
    before = fixture_logits(backend, splits["train"])
    backend.restore(states["m1"])
    prior = fixture_logits(backend, splits["train"])
    backend.restore(states["d0_direct"])
    direct_logits = fixture_logits(backend, splits["train"])
    backend.restore(states["m0"])
    install_prior(backend.model, states["m0"])
    if not torch.equal(before, fixture_logits(backend, splits["train"])):
        raise ValueError("Adding an inactive update changed the parent fixture logits")
    backend.restore(states["d0_direct"])
    if not torch.equal(direct_logits, fixture_logits(backend, splits["train"])):
        raise ValueError("The stacked path changed the archived direct endpoint")
    set_peft_model_state_dict(backend.model, states["m1"], adapter_name=FROZEN)
    assert_prior(backend.model, states["m1"])
    backend.restore(states["m0"])
    if not torch.equal(prior, fixture_logits(backend, splits["train"])):
        raise ValueError("Fresh-adapter initialization changed the adapted starting function")
    trainable = sum(p.numel() for p in backend.model.parameters() if p.requires_grad)
    expected = sum(t.numel() for t in states["m0"].values())
    if trainable != expected:
        raise ValueError("Trainable adapter capacity differs from the direct arm")


def run(args):
    require_gpu_allocation()
    if read(args.validated) != validation_record(args.seed):
        raise ValueError("Matching compute-node preflight receipt required")
    start = time.monotonic()
    args.output.mkdir(parents=True, exist_ok=False)
    parent, splits, batches, final, cached, seal, direct, donor, cfg = prepare(args)
    backend = HFBackend(cfg)
    states = dict(load_states(backend, parent, seal))
    backend.config = cfg
    initialize_arms(backend, states, splits)
    verifier = VerifierRegistry.from_spec("third_eye.evaluation.benchmarks:make_verifier")
    train = None
    if args.mode == "t":
        backend.restore(states["d0_direct"])
    else:
        if not all(verify_completions(verifier, [c.example for c in batches[0]],
                                      [c.completion for c in batches[0]])):
            raise ValueError("Archived donor failed reverification")
        train = backend.train(batches[0], direct["optimizer_seed"], max_steps=direct["steps"])
        if train["optimizer_steps"] != 25:
            raise ValueError("Fresh adapter optimizer budget changed")
    snapshot_hash = backend.state_hash()
    rows = score(backend, final, verifier, cached, args.mode)
    assert_prior(backend.model, states["m1"])
    if backend.state_hash() != snapshot_hash:
        raise ValueError("Scoring changed the active adapter")
    write_json(args.output / "result.json", {
        "scope": "retrospective archived pilot", "seed": args.seed, "mode": args.mode, "draw": 0,
        "job_id": os.environ["SLURM_JOB_ID"], "elapsed_seconds": time.monotonic() - start,
        "prior_adapter_hash": seal["states"]["m1"]["adapter_hash"], "active_adapter_hash": snapshot_hash,
        "archived_commitment_sha256": file_digest(parent / "commitment.json"),
        "donor_batch_sha256": donor["batch_sha256"], "training": train, "roles": rows})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["validate", "t", "f"])
    parser.add_argument("--seed", type=int, required=True)
    for arg in ("request", "confirmation", "parents", "registry", "audit-receipt", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--archives", nargs="+", type=Path, required=True)
    parser.add_argument("--validated", type=Path)
    args = parser.parse_args()
    if args.mode == "validate":
        validate(args)
    elif args.validated is None:
        parser.error("--validated is required for GPU scoring")
    else:
        run(args)


if __name__ == "__main__":
    main()

