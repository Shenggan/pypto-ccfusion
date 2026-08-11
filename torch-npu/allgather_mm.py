#!/usr/bin/env python3
"""Benchmark torch_npu.npu_all_gather_base_mm against torch.mm + all_gather.

The rank-zero report separates a compute-only measurement, the sequential
``all_gather_into_tensor`` + ``torch.mm`` baseline, and the fused/pipelined
operation. HCCL does not expose the internal GEMM-completion timestamp of
``npu_all_gather_base_mm`` through the PyTorch API, so the pipelined section
reports its end-to-end completion time and derives overlap from the measured
sequential baseline.

Defaults match ``pypto-l3/allgather_mm.py``:
  - M = 8192 (total, split evenly across ranks)
  - K = 8192
  - N = 8192

Run, for example:
  torchrun --standalone --nproc_per_node=8 torch-npu/allgather_mm.py \
      --dtype fp16 --warmup 10 --iters 50 --rounds 5
"""

from __future__ import annotations

import argparse
import os
import statistics
import time
from dataclasses import dataclass
from typing import Callable

import torch
import torch.distributed as dist
import torch_npu


DEFAULT_M = 8192
DEFAULT_K = 8192
DEFAULT_N = 8192


@dataclass(frozen=True)
class BenchResult:
    median_ms: float
    mean_ms: float
    best_ms: float
    rounds_ms: tuple[float, ...]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare fused NPU AllGather+MM with all_gather_into_tensor followed by torch.mm."
    )
    parser.add_argument("--m", type=int, default=DEFAULT_M, help="Total (global) M, split evenly across ranks.")
    parser.add_argument("--k", type=int, default=DEFAULT_K)
    parser.add_argument("--n", type=int, default=DEFAULT_N)
    parser.add_argument("--dtype", choices=("fp16", "bf16"), default="fp16")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument(
        "--seed",
        type=int,
        default=2026,
        help="Each rank uses seed + global_rank so the all-gather input is non-trivial.",
    )
    parser.add_argument("--rtol", type=float, default=5)
    parser.add_argument("--atol", type=float, default=5)
    parser.add_argument(
        "--input-scale",
        type=float,
        default=0.1,
        help="Scale random inputs to reduce fp16 overflow and make correctness checks stable.",
    )
    parser.add_argument(
        "--comm-mode",
        choices=("ai_cpu", "aiv"),
        default=None,
        help="Optional torch_npu.npu_all_gather_base_mm comm_mode.",
    )
    parser.add_argument(
        "--gather-output",
        dest="gather_output",
        action="store_true",
        default=True,
        help="Request the fused op to return the gathered tensor as its second output.",
    )
    parser.add_argument(
        "--no-gather-output",
        dest="gather_output",
        action="store_false",
        help="Do not request the fused op's gathered-tensor output.",
    )
    args = parser.parse_args()

    for name in ("m", "k", "n", "iters", "rounds"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.warmup < 0:
        parser.error("--warmup must be non-negative")
    return args


def init_distributed() -> tuple[int, int, int, torch.device]:
    required = ("RANK", "WORLD_SIZE", "LOCAL_RANK")
    missing = [name for name in required if name not in os.environ]
    if missing:
        raise RuntimeError(
            "This benchmark must be launched with torchrun; missing environment variables: "
            + ", ".join(missing)
        )

    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])

    torch_npu.npu.set_device(local_rank)
    device = torch.device(f"npu:{local_rank}")
    print(device)
    dist.init_process_group(backend="hccl", init_method="env://")
    print(f"Initialized distributed process group: rank={rank}, world_size={world_size}, local_rank={local_rank}")
    return rank, world_size, local_rank, device


def get_hccl_comm_name(global_rank: int) -> str:
    """Get the HCCL communicator name used by torch_npu fused collectives.

    Torch/TorchNPU releases expose this through slightly different objects, so
    both forms used by official examples are supported here.
    """
    from torch.distributed.distributed_c10d import _get_default_group

    process_group = _get_default_group()

    if hasattr(process_group, "_get_backend"):
        backend = process_group._get_backend(torch.device("npu"))
        if hasattr(backend, "get_hccl_comm_name"):
            return backend.get_hccl_comm_name(global_rank)

    if hasattr(process_group, "get_hccl_comm_name"):
        return process_group.get_hccl_comm_name(global_rank)

    raise RuntimeError(
        "Could not obtain the HCCL communicator name. Check that the installed "
        "PyTorch, torch_npu and CANN versions are mutually compatible."
    )


def all_gather_into_tensor(output: torch.Tensor, input_: torch.Tensor) -> torch.Tensor:
    if hasattr(dist, "all_gather_into_tensor"):
        dist.all_gather_into_tensor(output, input_)
        return output
    if hasattr(dist, "_all_gather_base"):
        dist._all_gather_base(output, input_)
        return output
    raise RuntimeError("Current torch.distributed build does not expose all_gather_into_tensor support")


def max_across_ranks(value: float, device: torch.device) -> float:
    value_tensor = torch.tensor([value], dtype=torch.float32, device=device)
    dist.all_reduce(value_tensor, op=dist.ReduceOp.MAX)
    return float(value_tensor.item())


@torch.no_grad()
def benchmark(
    fn: Callable[[], object],
    *,
    warmup: int,
    iters: int,
    rounds: int,
    device: torch.device,
) -> BenchResult:
    output: object | None = None

    for _ in range(warmup):
        output = fn()
    torch_npu.npu.synchronize()
    dist.barrier()

    rounds_ms: list[float] = []
    for _ in range(rounds):
        # Align ranks before each timed batch. The barrier itself is not timed.
        dist.barrier()
        torch_npu.npu.synchronize()

        start = time.perf_counter()
        for _ in range(iters):
            output = fn()
        torch_npu.npu.synchronize()
        local_ms = (time.perf_counter() - start) * 1000.0 / iters

        # End-to-end distributed latency is determined by the slowest rank.
        rounds_ms.append(max_across_ranks(local_ms, device))

    # Keep the last result live until all queued work has completed.
    if output is None:
        raise AssertionError("benchmark produced no output")

    return BenchResult(
        median_ms=statistics.median(rounds_ms),
        mean_ms=statistics.fmean(rounds_ms),
        best_ms=min(rounds_ms),
        rounds_ms=tuple(rounds_ms),
    )


def summarize_diff(actual: torch.Tensor, expected: torch.Tensor) -> tuple[float, float]:
    actual_f32 = actual.float()
    expected_f32 = expected.float()
    abs_diff = (actual_f32 - expected_f32).abs()
    max_abs = float(abs_diff.max().item())
    max_expected = float(expected_f32.abs().max().item())
    max_rel_to_peak = max_abs / max(max_expected, 1e-12)
    return max_abs, max_rel_to_peak


@torch.no_grad()
def main() -> None:
    args = parse_args()
    rank, world_size, local_rank, device = init_distributed()

    if world_size <= 1:
        dist.destroy_process_group()
        raise RuntimeError("This benchmark requires WORLD_SIZE > 1")

    if args.m % world_size != 0:
        dist.destroy_process_group()
        raise RuntimeError(f"--m={args.m} must be divisible by world_size={world_size}")
    m_local = args.m // world_size

    dtype = torch.float16 if args.dtype == "fp16" else torch.bfloat16
    torch.manual_seed(args.seed + rank)
    torch_npu.npu.manual_seed(args.seed + rank)

    local_x = (
        torch.rand((m_local, args.k), dtype=dtype, device=device)
        .mul_(args.input_scale)
        .contiguous()
    )
    weight = (
        torch.rand((args.k, args.n), dtype=dtype, device=device)
        .mul_(args.input_scale)
        .contiguous()
    )

    global_m = args.m
    gather_shape = (global_m, args.k)
    hcom = get_hccl_comm_name(rank)

    fused_kwargs: dict[str, object] = {"gather_output": args.gather_output}
    if args.comm_mode is not None:
        fused_kwargs["comm_mode"] = args.comm_mode

    def gather_only() -> torch.Tensor:
        gathered = torch.empty(gather_shape, dtype=dtype, device=device)
        return all_gather_into_tensor(gathered, local_x)

    reference_gather = gather_only()
    torch_npu.npu.synchronize()
    dist.barrier()

    def compute_only() -> torch.Tensor:
        return torch.mm(reference_gather, weight)

    def baseline() -> torch.Tensor:
        gathered = torch.empty(gather_shape, dtype=dtype, device=device)
        all_gather_into_tensor(gathered, local_x)
        return torch.mm(gathered, weight)

    def fused() -> tuple[torch.Tensor, torch.Tensor]:
        return torch_npu.npu_all_gather_base_mm(
            local_x,
            weight,
            hcom,
            world_size,
            **fused_kwargs,
        )

    reference_output = torch.mm(reference_gather, weight)
    fused_output, fused_gather = fused()
    torch_npu.npu.synchronize()

    output_close = bool(torch.allclose(fused_output, reference_output, rtol=args.rtol, atol=args.atol))
    output_max_abs, output_max_rel = summarize_diff(fused_output, reference_output)
    if not output_close:
        dist.destroy_process_group()
        raise AssertionError(
            "Fused output does not match all_gather_into_tensor + torch.mm: "
            f"max_abs={output_max_abs:.6e}, max_rel_to_peak={output_max_rel:.6e}, "
            f"rtol={args.rtol}, atol={args.atol}"
        )

    if args.gather_output:
        gather_close = bool(torch.equal(fused_gather, reference_gather))
        if not gather_close:
            gather_max_abs, gather_max_rel = summarize_diff(fused_gather, reference_gather)
            dist.destroy_process_group()
            raise AssertionError(
                "Fused gather output does not match all_gather_into_tensor: "
                f"max_abs={gather_max_abs:.6e}, max_rel_to_peak={gather_max_rel:.6e}"
            )

    # Run compute-only, then the baseline, then fused. For publication-quality
    # measurements, repeat with the order reversed to rule out thermal effects.
    compute_result = benchmark(
        compute_only,
        warmup=args.warmup,
        iters=args.iters,
        rounds=args.rounds,
        device=device,
    )
    baseline_result = benchmark(
        baseline,
        warmup=args.warmup,
        iters=args.iters,
        rounds=args.rounds,
        device=device,
    )
    fused_result = benchmark(
        fused,
        warmup=args.warmup,
        iters=args.iters,
        rounds=args.rounds,
        device=device,
    )

    if rank == 0:
        speedup = baseline_result.median_ms / fused_result.median_ms
        local_mm_flops = 2.0 * global_m * args.k * args.n
        compute_ms = compute_result.median_ms
        sequential_ms = baseline_result.median_ms
        pipelined_ms = fused_result.median_ms
        comm_ms = max(0.0, sequential_ms - compute_ms)
        time_saved_ms = sequential_ms - pipelined_ms
        time_saved_pct = time_saved_ms / sequential_ms * 100.0
        # Fraction of the shorter sequential phase hidden by the fused call.
        # Clamp it because separate benchmark runs have normal variation.
        overlap_efficiency = (
            min(100.0, max(0.0, time_saved_ms / min(compute_ms, comm_ms) * 100.0))
            if comm_ms > 0.0
            else 0.0
        )
        compute_gflops = local_mm_flops / (compute_ms * 1e6)
        pipelined_gflops = local_mm_flops / (pipelined_ms * 1e6)
        # Decimal GB; this is per-rank payload bandwidth rather than the
        # collective algorithm's ring bandwidth.
        comm_data_gb = global_m * args.k * torch.empty((), dtype=dtype).element_size() / 1e9
        comm_bandwidth_gbs = comm_data_gb / (comm_ms / 1e3) if comm_ms > 0.0 else 0.0
        pipelined_comm_bandwidth_gbs = comm_data_gb / (pipelined_ms / 1e3)
        dtype_name = "FLOAT16" if dtype == torch.float16 else "BFLOAT16"

        print("=" * 78)
        print(f"[SUCCESS] GEMM AllGather {dtype_name} (HCCL)")
        print(
            f"  M={global_m} K={args.k} N={args.n} ranks={world_size}  "
            f"comm_data={comm_data_gb:.3f} GB/rank"
        )
        print()
        print(f"  Compute-only:   {compute_ms * 1e3:.1f} us  ({compute_gflops:.0f} GFLOPS)")
        print()
        print(f"  Sequential:     {sequential_ms * 1e3:.1f} us")
        print(f"    compute:      {compute_ms * 1e3:.1f} us  ({compute_gflops:.0f} GFLOPS)")
        print(f"    comm:         {comm_ms * 1e3:.1f} us  ({comm_bandwidth_gbs:.1f} GB/s)")
        print()
        print(f"  Pipelined:      {pipelined_ms * 1e3:.1f} us")
        print("    compute done: unavailable (not exposed by npu_all_gather_base_mm)")
        print(
            f"    comm done:    {pipelined_ms * 1e3:.1f} us  "
            f"({pipelined_comm_bandwidth_gbs:.1f} GB/s)"
        )
        print()
        print(f"  Speedup:        {speedup:.3f}x")
        print(f"  Time saved:     {time_saved_ms * 1e3:.1f} us ({time_saved_pct:.1f}%)")
        print(f"  Overlap eff:    {overlap_efficiency:.1f}%")
        print(f"  Throughput:     {pipelined_gflops * world_size:.0f} GFLOPS (total)")
        print("=" * 78)

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
