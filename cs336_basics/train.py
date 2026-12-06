import torch
import torch.nn as nn
import math
import cs336_basics.module
from collections.abc import Callable, Iterable
from typing import Optional
import numpy.typing


def cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:

    # probas = torch.logsumexp(logits, dim=-1, keepdim=True) - logits
    m = logits.max(dim=-1, keepdim=True).values
    #
    probas = -(
        logits - (m + torch.log(torch.sum(torch.exp(logits - m), dim=-1, keepdim=True)))
    )

    # probas = torch.softmax(logits, dim=-1)

    target_probas = probas[torch.arange(probas.shape[0]), targets]

    return target_probas.sum() / target_probas.numel()


class AdamW(torch.optim.Optimizer):
    def __init__(self, params, lr, betas, eps, weight_decay):

        defaults = {
            "alpha": lr,
            "beta1": betas[0],
            "beta2": betas[1],
            "eps": eps,
            "lamb": weight_decay,
        }
        super().__init__(params, defaults)

    def step(self, closure: Optional[Callable] = None):
        loss = None if closure is None else closure()
        for group in self.param_groups:
            alpha: float = group["alpha"]
            beta1: float = group["beta1"]
            beta2: float = group["beta2"]
            eps: float = group["eps"]
            lamb: float = group["lamb"]
            param: nn.Parameter

            for param in group["params"]:

                if param.grad is None:
                    continue

                state: dict = self.state[param]
                m = state.get("m", torch.zeros_like(param))
                v = state.get("v", torch.zeros_like(param))
                t = state.get("t", 1)

                alpha_t = alpha * (math.sqrt(1 - pow(beta2, t)) / (1 - pow(beta1, t)))
                param.data = param.data - alpha * lamb * param.data
                m = beta1 * m + (1 - beta1) * param.grad.data
                v = beta2 * v + (1 - beta2) * (param.grad.data**2)
                param.data = param.data - alpha_t * (m / (torch.sqrt(v) + eps))

                state["m"] = m
                state["v"] = v
                state["t"] = t + 1
        return loss


def learning_rate_schedule(
    it: int,
    max_learning_rate: float,
    min_learning_rate: float,
    warmup_iters: int,
    cosine_cycle_iters: int,
):
    def warm_up():
        a_t = max_learning_rate * it / warmup_iters
        return a_t

    def cosine_annealing():
        a_t = min_learning_rate + 0.5 * (
            1
            + math.cos(
                (it - warmup_iters)
                * math.acos(-1.0)
                / (cosine_cycle_iters - warmup_iters)
            )
        ) * (max_learning_rate - min_learning_rate)

        return a_t

    def post_annealing():
        a_t = min_learning_rate
        return a_t

    if it < warmup_iters:
        return warm_up()
    elif it > cosine_cycle_iters:
        return post_annealing()
    else:
        return cosine_annealing()


def gradient_clipping(
    parameters: Iterable[torch.nn.Parameter], max_l2_norm: float, eps=1e-6
):

    parameters = list(parameters)

    g_norm = torch.norm(
        torch.Tensor(
            [
                torch.norm(
                    torch.zeros(1) if p.grad is None else p.grad.data, keepdim=False
                ).item()
                for p in parameters
            ]
        )
    ).item()

    factor = max_l2_norm / (g_norm + eps)
    for p in parameters:

        if p.grad is None or g_norm < max_l2_norm:
            continue

        p.grad.data.mul_(factor)


def data_loading(
    dataset: numpy.typing.NDArray, batch_size: int, context_length: int, device: str
):
    device = torch.device(device)

    dataset = torch.from_numpy(dataset).to(device)
    inputs: torch.Tensor = torch.zeros(batch_size, context_length).to(device)
    labels: torch.Tensor = torch.zeros(batch_size, context_length).to(device)

    assert len(dataset) > context_length
    
    starting_indices = torch.randint(
        0,
        len(dataset) - context_length,
        (batch_size,)
    )

    for batch,i in enumerate(starting_indices.tolist()):
        if batch >= batch_size:
            break
        inputs[batch] = dataset[i : i + context_length]
        labels[batch] = dataset[i + 1 : i + context_length + 1]
        batch += 1

    return inputs, labels
