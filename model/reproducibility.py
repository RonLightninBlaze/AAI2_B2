"""Explicit RNG setup and epoch-boundary RNG restoration."""

import os
import random
import numpy as np
import torch


def seed_everything(seed: int) -> None:
    if not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32)")
    # PYTHONHASHSEED affects NEW interpreters, not the already-running one.
    # No computation or iteration order in this package depends on hash order.
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


def seed_worker(worker_id: int) -> None:
    """Top-level function so multiprocessing works on Windows as well."""
    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def capture_rng_state(generator: torch.Generator) -> dict:
    bit_generator, keys, pos, has_gauss, cached = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": {"bit_generator": bit_generator, "keys": keys.tolist(),
                  "pos": pos, "has_gauss": has_gauss, "cached_gaussian": cached},
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "loader_generator": generator.get_state(),
    }


def restore_rng_state(state: dict, generator: torch.Generator, device: torch.device) -> None:
    random.setstate(state["python"])
    n = state["numpy"]
    np.random.set_state((n["bit_generator"], np.array(n["keys"], dtype=np.uint32),
                         n["pos"], n["has_gauss"], n["cached_gaussian"]))
    torch.set_rng_state(state["torch_cpu"].cpu())
    generator.set_state(state["loader_generator"].cpu())
    if device.type == "cuda" and state["torch_cuda"]:
        if len(state["torch_cuda"]) != torch.cuda.device_count():
            import warnings
            warnings.warn("CUDA device count changed; exact RNG continuation is not guaranteed.")
        for i, rng in enumerate(state["torch_cuda"][:torch.cuda.device_count()]):
            torch.cuda.set_rng_state(rng.cpu(), device=i)
