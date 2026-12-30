"""Validate function-preserving changes of basis for rank-16 LoRA continuation."""

import argparse
from dataclasses import replace
from pathlib import Path

import torch


FACTOR_TOLERANCE = 2e-6
LOGIT_RMS_TOLERANCE = 0.02
LOGIT_MAX_TOLERANCE = 0.125
VARIANTS = ("rotation_1", "rotation_2", "signed_permutation")


def bases(rank, seed):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    result = {}
    for name in ("rotation_1", "rotation_2"):
        raw = torch.randn(rank, rank, dtype=torch.float64, generator=generator)
        q, r = torch.linalg.qr(raw)
        result[name] = q * torch.where(r.diagonal() < 0, -1, 1)
    perm = torch.randperm(rank, generator=generator)
    signs = 2 * torch.randint(2, (rank,), generator=generator, dtype=torch.int64) - 1
    result["signed_permutation"] = torch.eye(rank, dtype=torch.float64)[:, perm] * signs
    return result


def relative_product_error(a, b, new_a, new_b):
    """Measure ||BA − B'A'||_F without materializing a dense weight update."""
    left = torch.cat((b, new_b), dim=1)
    right = torch.cat((a, -new_a), dim=0)
    r_left = torch.linalg.qr(left, mode="r").R
    r_right = torch.linalg.qr(right.T, mode="r").R
    difference = torch.linalg.matrix_norm(r_left @ r_right.T)
    reference = torch.linalg.matrix_norm(
        torch.linalg.qr(b, mode="r").R @ torch.linalg.qr(a.T, mode="r").R.T
    )
    return float(difference / reference) if reference > 0 else float(difference)


def reparameterize(snapshot, q):
    rank = q.shape[0]
    eye = torch.eye(rank, dtype=torch.float64)
    if (q.shape != eye.shape or q.device.type != "cpu" or q.dtype != eye.dtype
            or not torch.allclose(q.T @ q, eye, rtol=0.0, atol=1e-12)):
        raise ValueError("Expected a CPU float64 orthogonal matrix")
    a_names = sorted(name for name in snapshot if ".lora_A." in name)
    if not a_names or 2 * len(a_names) != len(snapshot):
        raise ValueError("Expected only paired LoRA factors")
    rotated, metrics = {}, {}
    for a_name in a_names:
        b_name = a_name.replace(".lora_A.", ".lora_B.")
        a, b = snapshot[a_name], snapshot[b_name]
        if (a.ndim != 2 or b.ndim != 2 or a.shape[0] != rank or b.shape[1] != rank
                or a.dtype != torch.float32 or b.dtype != torch.float32):
            raise ValueError(f"Unexpected rank or factor dtype for {a_name}")
        a64, b64 = a.double().cpu(), b.double().cpu()
        new_a = (q.T @ a64).to(dtype=a.dtype)
        new_b = (b64 @ q).to(dtype=b.dtype)
        product_error = relative_product_error(a64, b64, new_a.double(), new_b.double())
        norm_errors = {}
        for label, old, new in (("a", a64, new_a), ("b", b64, new_b)):
            norm = torch.linalg.matrix_norm(old)
            delta = (torch.linalg.matrix_norm(new.double()) - norm).abs()
            norm_errors[label] = float(delta / norm) if norm > 0 else float(delta)
        errors = torch.tensor([product_error, *norm_errors.values()])
        if not torch.isfinite(errors).all() or errors.max() > FACTOR_TOLERANCE:
            raise ValueError(f"Rotation changed the effective update or factor norms for {a_name}")
        rotated[a_name], rotated[b_name] = new_a, new_b
        metrics[a_name] = {"relative_weight_error": product_error, "relative_norm_error": norm_errors}
    return rotated, metrics


def predictions(backend, items):
    from third_eye.training.tokenization import format_prompt

    result = {}
    backend.model.eval()
    for item in items:
        text = format_prompt(backend.tokenizer, item.prompt, backend.chat_kwargs)
        inputs = backend.tokenizer(
            text, return_tensors="pt", add_special_tokens=False, return_token_type_ids=False,
        ).to(backend.device)
        with torch.inference_mode():
            last = backend.model(**inputs, use_cache=False).logits[0, -1].float().cpu()
            tokens = backend.model.generate(
                **inputs, max_new_tokens=16, do_sample=False, use_cache=True,
                pad_token_id=backend.tokenizer.pad_token_id,
            )[0, inputs.input_ids.shape[1]:].cpu().tolist()
        result[item.id] = (last, tokens)
    return result


def check_start(reference, observed):
    if reference.keys() != observed.keys() or not reference:
        raise ValueError("Preflight prompts do not match")
    report = {}
    for item in reference:
        expected, expected_tokens = reference[item]
        actual, actual_tokens = observed[item]
        if expected.shape != actual.shape:
            raise ValueError(f"Logit shapes differ for {item}")
        difference = expected - actual
        report[item] = {
            "rms_logit_difference": float(difference.square().mean().sqrt()),
            "max_logit_difference": float(difference.abs().max()),
            "greedy_token_count": len(expected_tokens),
            "exact_greedy_tokens": bool(expected_tokens) and expected_tokens == actual_tokens,
        }
    return report


def preflight(backend, inherited, items, rank, seed):
    from third_eye.io import digest

    backend.restore(inherited)
    baseline = backend.state_hash()
    expected_count = sum(t.numel() for t in inherited.values())
    if sum(p.numel() for p in backend.model.parameters() if p.requires_grad) != expected_count:
        raise ValueError("Inherited arm trainable parameter count differs from its adapter")
    reference = predictions(backend, items)
    variants = {}
    try:
        for name, q in bases(rank, seed).items():
            rotated, factors = reparameterize(inherited, q)
            backend.restore(rotated)
            if sum(p.numel() for p in backend.model.parameters() if p.requires_grad) != expected_count:
                raise ValueError("Rotation changed the number of trainable parameters")
            checks = check_start(reference, predictions(backend, items))
            passed = all(row["exact_greedy_tokens"]
                         and row["rms_logit_difference"] <= LOGIT_RMS_TOLERANCE
                         and row["max_logit_difference"] <= LOGIT_MAX_TOLERANCE
                         for row in checks.values())
            variants[name] = {"passed": passed, "factors": factors, "starting_predictions": checks,
                              "q": q.tolist(), "q_sha256": digest(q.tolist()),
                              "rotated_adapter_hash": backend.state_hash()}
    finally:
        backend.restore(inherited)
        if backend.state_hash() != baseline:
            raise RuntimeError("Preflight did not restore the inherited adapter")
    return {"passed": all(variant["passed"] for variant in variants.values()),
            "rank": rank, "trainable_parameters": expected_count,
            "inherited_adapter_hash": baseline, "variants": variants,
            "tolerances": {"factor_relative": FACTOR_TOLERANCE, "max_logit": LOGIT_MAX_TOLERANCE,
                           "rms_logit": LOGIT_RMS_TOLERANCE}}


def screen(backend, inherited, variants, batches, final, cached, verifier, args, receipt):
    from pilot import score
    from third_eye.io import file_digest, write_json

    for name in args.arms:
        output = args.output.parent / f"{name}.json"
        if output.exists():
            raise FileExistsError(output)
        backend.restore(inherited)
        if name != "inherited":
            rotated, _ = reparameterize(inherited, torch.tensor(variants[name]["q"], dtype=torch.float64))
            backend.restore(rotated)
            if backend.state_hash() != variants[name]["rotated_adapter_hash"]:
                raise ValueError(f"{name} changed after numerical preflight")
        start_hash = backend.state_hash()
        training = backend.train(batches[0], receipt["optimizer_seed"], max_steps=receipt["steps"])
        if training["optimizer_steps"] != receipt["steps"]:
            raise ValueError(f"{name} did not use the archived optimizer budget")
        end_hash = backend.state_hash()
        roles = score(backend, final, verifier, cached, name)
        if backend.state_hash() != end_hash:
            raise ValueError(f"Scoring changed the {name} weights")
        write_json(output, {
            **receipt, "arm": name, "start_hash": start_hash, "end_hash": end_hash,
            "training": training, "roles": roles, "preflight_sha256": file_digest(args.output),
        })
        print(f"Completed {args.seed} {name}", flush=True)


def main():
    from pilot import PILOT_SEEDS, load_states, prepare
    from revision_saved_audit import read
    from third_eye.cluster import require_gpu_allocation
    from third_eye.evaluation.runner import verify_completions
    from third_eye.evaluation.verifiers import VerifierRegistry
    from third_eye.io import file_digest, write_json
    from third_eye.training.hf_backend import HFBackend

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True, choices=PILOT_SEEDS)
    for arg in ("request", "confirmation", "parents", "registry", "audit-receipt", "e1-review", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--archives", nargs=2, type=Path, required=True)
    parser.add_argument("--screen", action="store_true")
    parser.add_argument("--fp32-preflight", action="store_true")
    parser.add_argument("--fp32-screen", action="store_true")
    parser.add_argument("--arms", nargs="+", choices=("inherited", *VARIANTS),
                        default=("inherited", *VARIANTS))
    args = parser.parse_args()
    if sum((args.screen, args.fp32_preflight, args.fp32_screen)) > 1:
        parser.error("Choose a single execution mode")
    if len(set(args.arms)) != len(args.arms):
        parser.error("Screen arms must be unique")
    require_gpu_allocation()
    if read(args.e1_review).get("passed") is not True:
        raise ValueError("Function-preserving preflight requires a passing E1 review")
    if args.output.exists() and not args.fp32_screen:
        raise FileExistsError(args.output)
    parent, splits, batches, final, cached, seal, direct, donor, cfg = prepare(args)
    if cfg.training.learning_rate != direct["learning_rate"]:
        raise ValueError("Continuation learning rate differs from the archived match")
    verifier = VerifierRegistry.from_spec("third_eye.evaluation.benchmarks:make_verifier")
    if not all(verify_completions(verifier, [c.example for c in batches[0]],
                                  [c.completion for c in batches[0]])):
        raise ValueError("Archived donor failed reverification")
    backend = HFBackend(cfg)
    states = dict(load_states(backend, parent, seal))
    backend.config = cfg
    if args.fp32_preflight or args.fp32_screen:
        if cfg.model.dtype != "bfloat16" or cfg.model.quantization != "none":
            raise ValueError("Expected the unquantized archived BF16 model")
        # Promote the loaded weights so the diagnostic preserves their values.
        backend.model.to(dtype=torch.float32)
        backend.config = replace(cfg, model=replace(cfg.model, dtype="float32"))
        if backend.state_hash() != seal["states"]["d0_native"]["adapter_hash"]:
            raise ValueError("Precision promotion changed the archived adapter")
    receipt = {
        "seed": args.seed, "draw": 0, "e1_review_sha256": file_digest(args.e1_review),
        "compute_dtype": backend.config.model.dtype,
        "donor_batch_sha256": donor["batch_sha256"], "optimizer_seed": direct["optimizer_seed"],
        "optimizer": "fresh AdamW", "steps": direct["steps"], "learning_rate": direct["learning_rate"],
    }
    if args.fp32_screen:
        result = read(args.output)
        if (any(result[key] != value for key, value in receipt.items())
                or result["inherited_adapter_hash"] != seal["states"]["m1"]["adapter_hash"]
                or result["rank"] != cfg.training.rank
                or set(result["variants"]) != set(VARIANTS)
                or not all(variant["passed"] for variant in result["variants"].values())):
            raise ValueError("FP32 screen does not match its compute-node preflight")
    else:
        result = preflight(backend, states["m1"], splits["train"][:4], cfg.training.rank, args.seed)
        write_json(args.output, {**receipt, **result})
    if not result["passed"]:
        raise RuntimeError("Function-preserving preflight failed its starting-prediction check")
    if args.screen or args.fp32_screen:
        screen(backend, states["m1"], result["variants"], batches, final, cached, verifier, args, receipt)


if __name__ == "__main__":
    main()
