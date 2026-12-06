"""Dataset / dataloader helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import numpy.typing as npt
import torch


def get_batch(
    dataset: npt.NDArray,
    batch_size: int,
    context_length: int,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample (inputs, labels). Labels are inputs shifted by one."""
    n = len(dataset)
    assert n > context_length, "dataset shorter than context_length"
    starts = np.random.randint(0, n - context_length, size=batch_size)
    x = np.stack([np.asarray(dataset[s : s + context_length]) for s in starts])
    y = np.stack([np.asarray(dataset[s + 1 : s + 1 + context_length]) for s in starts])
    return (
        torch.as_tensor(x, dtype=torch.long, device=device),
        torch.as_tensor(y, dtype=torch.long, device=device),
    )


def load_token_stream(path: str | Path) -> np.ndarray:
    """Load a 1-D token array (mmapped)."""
    return np.load(path, mmap_mode="r")


def save_token_stream(path: str | Path, ids: list[int] | np.ndarray) -> None:
    """Save token ids as a 1-D .npy array (uint16 if all ids fit, else uint32).

    An empty ``ids`` is saved as an empty uint16 array rather than raising.
    """
    ids = np.asarray(ids)
    dtype = np.uint16 if ids.size == 0 or ids.max() < 2**16 else np.uint32
    arr = ids.astype(dtype)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.save(path, arr)
