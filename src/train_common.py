"""Device / autocast / timing helpers.

The hardware facts below are measured on this workstation, not assumed:

  CPU : Intel Core Ultra 7 258V, 8 cores / 8 threads (4 P-core + 4 LP E-core),
        2.2 GHz, 12 MB L3.
  GPU : Intel Arc 140V iGPU, 64 EU / 8 subslice, no XMX units, 16 GB *shared*
        memory, is_integrated_gpu=True, has_fp16=True, sub_group_sizes=[16,32].
  SW  : PyTorch 2.15.0+xpu, Level Zero 1.15.38308, driver 32.0.101.8860.

Five rules are encoded here so no caller can forget them:

  1. ``foreach=False`` on AdamW and clip_grad_norm_.  The fused multi-tensor
     kernels are either ~6x slower or raise on this iGPU.
  2. Never saturate the 8 cores while an XPU run is alive.  Level Zero command
     queues and event registration need CPU time slices; a saturated CPU shows
     up as errors 39 / 40 / 20 (OUT_OF_RESOURCES, OUT_OF_DEVICE_MEMORY,
     DEVICE_LOST).  That is not a driver bug.
  3. No ``channels_last`` -- this iGPU OOMs on that memory format.
  4. bf16 autocast needs no GradScaler.  DQN TD targets are precision
     sensitive, so fp32 stays the default and bf16 is opt-in.
  5. Any timing must be preceded by ``torch.xpu.synchronize()``, and the first
     kernels pay a JIT cost, so warm up before measuring.
"""

from __future__ import annotations

import contextlib
import time

import torch


# --------------------------------------------------------------------------
# device
# --------------------------------------------------------------------------
def pick_device(prefer: str = "auto") -> torch.device:
    """Resolve a device.

    ``xpu`` is probed with a tiny allocation because some driver states only
    fail on first touch; we would rather fall back to CPU than crash a long run.
    """
    prefer = (prefer or "auto").strip().lower()
    if prefer == "cpu":
        return torch.device("cpu")
    if prefer not in ("auto", "xpu"):
        raise ValueError(f"unknown device preference: {prefer!r} (use cpu | xpu | auto)")

    if not torch.xpu.is_available():
        if prefer == "xpu":
            raise RuntimeError("XPU requested but torch.xpu.is_available() is False")
        return torch.device("cpu")

    try:
        probe = torch.randn(16, 16, device="xpu")
        torch.xpu.synchronize()
        del probe
    except Exception as exc:  # noqa: BLE001 - the driver can raise anything
        if prefer == "xpu":
            raise RuntimeError(f"XPU liveness probe failed: {exc}") from exc
        return torch.device("cpu")
    return torch.device("xpu")


def device_name(device: torch.device) -> str:
    if device.type == "xpu":
        try:
            return f"xpu:{device.index or 0} ({torch.xpu.get_device_name(device)})"
        except Exception:  # noqa: BLE001
            return "xpu"
    return str(device)


def xpu_memory_allocated_gib(device: torch.device) -> float | None:
    """Shared-memory usage is the thing to watch on an iGPU (rule: watch batch)."""
    if device.type != "xpu":
        return None
    try:
        return torch.xpu.memory_allocated(device) / 2**30
    except Exception:  # noqa: BLE001
        return None


# --------------------------------------------------------------------------
# precision
# --------------------------------------------------------------------------
def amp_context(device: torch.device, enabled: bool = False):
    """bf16 autocast on demand.

    No GradScaler: bf16 keeps fp32's exponent range (rule 4).  Enabled on CPU
    would be pointless for a 4-dim input, so it silently degrades to fp32.
    """
    if not enabled:
        return contextlib.nullcontext()
    if device.type == "xpu":
        return torch.autocast("xpu", dtype=torch.bfloat16)
    if device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


# --------------------------------------------------------------------------
# threads (rule 2)
# --------------------------------------------------------------------------
def set_threads(n: int | None) -> None:
    """Cap intra-op parallelism.

    Only effective for the intra-op pool; the env variable that matters for
    OMP/MKL must be exported by the launcher *before* the interpreter starts,
    which is why the run scripts set ``OMP_NUM_THREADS`` too.
    """
    if n is None:
        return
    torch.set_num_threads(max(1, int(n)))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        # already initialised -- harmless
        pass


# --------------------------------------------------------------------------
# optimiser / clipping (rule 1)
# --------------------------------------------------------------------------
def make_adamw(params, lr: float, weight_decay: float = 0.0) -> torch.optim.Optimizer:
    return torch.optim.AdamW(
        params, lr=lr, weight_decay=weight_decay, foreach=False
    )


def clip_grad_norm(parameters, max_norm: float) -> torch.Tensor:
    return torch.nn.utils.clip_grad_norm_(parameters, max_norm, foreach=False)


# --------------------------------------------------------------------------
# timing (rule 5)
# --------------------------------------------------------------------------
def sync(device: torch.device) -> None:
    if device.type == "xpu":
        torch.xpu.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


class SyncTimer:
    """Wall-clock timer that synchronises the accelerator first.

    Without ``synchronize`` the elapsed time only measures kernel *launch* time
    and every number comes out fake.
    """

    def __init__(self, device: torch.device):
        self.device = device
        self.elapsed = 0.0
        self._t0 = 0.0

    def __enter__(self) -> "SyncTimer":
        sync(self.device)
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        sync(self.device)
        self.elapsed = time.perf_counter() - self._t0

    @property
    def ms(self) -> float:
        return self.elapsed * 1e3


def warmup(fn, n: int = 20) -> None:
    """Pay the kernel JIT cost outside of any measurement window."""
    for _ in range(n):
        fn()


def env_report() -> dict:
    """One-line environment facts for the run log / report."""
    info = {
        "torch": torch.__version__,
        "cuda": torch.cuda.is_available(),
        "xpu_available": torch.xpu.is_available(),
        "cpu_count": torch.get_num_threads(),
    }
    if torch.xpu.is_available():
        try:
            info["xpu_name"] = torch.xpu.get_device_name(0)
            props = torch.xpu.get_device_properties(0)
            for key in (
                "is_integrated_gpu",
                "has_fp16",
                "has_bfloat16_conversions",
                "sub_group_sizes",
                "max_work_group_size",
                "local_mem_size",
            ):
                if hasattr(props, key):
                    info[f"xpu_{key}"] = str(getattr(props, key))
        except Exception:  # noqa: BLE001
            pass
    return info
