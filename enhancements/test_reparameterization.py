"""Regression tests for the numerical controls used by the E2 preflight."""

import torch

from reparameterization import bases, check_start, reparameterize


def test_function_preservation_and_signed_adamw_control():
    generator = torch.Generator().manual_seed(421)
    state = {
        "layer.lora_A.weight": torch.randn(16, 21, generator=generator),
        "layer.lora_B.weight": torch.randn(79, 16, generator=generator),
    }
    inputs = torch.randn(27, 21, generator=generator)
    targets = torch.randn(27, 79, generator=generator)

    def optimize(snapshot):
        a, b = (value.detach().clone().requires_grad_() for value in snapshot.values())
        optimizer = torch.optim.AdamW([a, b], lr=0.003)
        for _ in range(25):
            optimizer.zero_grad()
            torch.nn.functional.mse_loss(inputs @ a.T @ b.T, targets).backward()
            optimizer.step()
        return (b @ a).detach()

    reference = optimize(state)
    q_by_variant = bases(16, 37)
    assert not torch.equal(q_by_variant["rotation_1"], q_by_variant["rotation_2"])
    for variant, q in q_by_variant.items():
        assert torch.equal(q, bases(16, 37)[variant])
        rotated, metrics = reparameterize(state, q)
        a, b = state.values()
        new_a, new_b = rotated.values()
        torch.testing.assert_close(new_b @ new_a, b @ a, rtol=1e-5, atol=1e-5)
        error = metrics["layer.lora_A.weight"]["relative_weight_error"]
        assert error <= 2e-6
        if variant == "signed_permutation":
            torch.testing.assert_close(optimize(rotated), reference, rtol=1e-5, atol=1e-5)


def test_starting_prediction_check_detects_token_drift():
    reference = {"fixture": (torch.tensor([0.0, 1.0]), [2, 3])}
    observed = {"fixture": (torch.tensor([0.0, 1.0]), [3, 2])}
    result = check_start(reference, observed)["fixture"]
    assert result["max_logit_difference"] == 0.0
    assert not result["exact_greedy_tokens"]
