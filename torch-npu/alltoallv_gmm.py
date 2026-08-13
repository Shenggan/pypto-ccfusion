#!/usr/bin/env python3
"""Test and benchmark ``torch_npu.npu_alltoallv_gmm``.

Each rank's input is laid out as ``[destination][local_expert][tokens]``.
AllToAllV produces ``[source][local_expert][tokens]``, which is permuted to
expert-major order before grouped matmul. The correctness reference implements
these steps explicitly with ``all_to_all_single`` and ``torch.mm``.

The generated route counts are deliberately uneven, so the example exercises
the variable-size collective rather than degenerating to a regular AllToAll.

On Ascend 910B2, where ``npu_alltoallv_gmm`` is unavailable, the script emits
a warning and reports the explicit sequential AllToAllV + grouped-GEMM path.
Run on an Atlas A3 node, for example:

  torchrun --standalone --nproc_per_node=8 torch-npu/alltoallv_gmm.py \
      --experts 4 --tokens-per-route 64 --count-step 56 \
      --h 4096 --n 2048 --dtype fp16 --warmup 10 --iters 50 --rounds 5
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


SUPPORTED_WORLD_SIZES = (8, 16, 32, 64)


@dataclass(frozen=True)
class BenchResult:
    median_ms: float
    mean_ms: float
    best_ms: float
    rounds_ms: tuple[float, ...]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Check and benchmark fused NPU AllToAllV+GMM against explicit "
            "all_to_all_single and grouped matmul operations."
        )
    )
    parser.add_argument("--experts", type=int, default=4, help="Local experts per rank.")
    parser.add_argument(
        "--tokens-per-route", type=int, default=64,
        help="Minimum tokens for each source/destination/expert route.",
    )
    parser.add_argument(
        "--count-step", type=int, default=56,
        help="Route counts vary by 0, 1, 2, or 3 times this value.",
    )
    parser.add_argument("--h", type=int, default=4096, help="GMM K dimension.")
    parser.add_argument("--n", type=int, default=2048, help="GMM N dimension.")
    parser.add_argument("--dtype", choices=("fp16", "bf16"), default="fp16")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--rtol", type=float, default=5e-1)
    parser.add_argument("--atol", type=float, default=5e-1)
    parser.add_argument("--input-scale", type=float, default=0.02)
    args = parser.parse_args()

    for name in ("experts", "tokens_per_route", "h", "n", "iters", "rounds"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.count_step < 0:
        parser.error("--count-step must be non-negative")
    if args.warmup < 0:
        parser.error("--warmup must be non-negative")
    if args.input_scale <= 0:
        parser.error("--input-scale must be positive")
    return args


def init_distributed() -> tuple[int, int, torch.device]:
    required = ("RANK", "WORLD_SIZE", "LOCAL_RANK")
    missing = [name for name in required if name not in os.environ]
    if missing:
        raise RuntimeError(
            "This example must be launched with torchrun; missing: " + ", ".join(missing)
        )

    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    torch_npu.npu.set_device(local_rank)
    device = torch.device(f"npu:{local_rank}")
    dist.init_process_group(backend="hccl", init_method="env://")
    print(f"Initialized HCCL: rank={rank}, world_size={world_size}, local_rank={local_rank}")
    return rank, world_size, device


def get_device_name(device: torch.device) -> str:
    """Return a display name without making device-name lookup mandatory."""
    try:
        return str(torch_npu.npu.get_device_name(device.index))
    except (AttributeError, RuntimeError, TypeError):
        return str(device)


def fused_skip_reason(device_name: str, world_size: int) -> str | None:
    if "910B2" in device_name.upper():
        return f"npu_alltoallv_gmm is unavailable on {device_name}"
    if world_size not in SUPPORTED_WORLD_SIZES:
        return (
            "npu_alltoallv_gmm supports ep_world_size in "
            f"{SUPPORTED_WORLD_SIZES}, got {world_size}"
        )
    return None


def get_hccl_comm_name(global_rank: int) -> str:
    """Return the communicator name expected by the fused torch_npu op."""
    from torch.distributed.distributed_c10d import _get_default_group

    process_group = _get_default_group()
    if hasattr(process_group, "_get_backend"):
        backend = process_group._get_backend(torch.device("npu"))
        if hasattr(backend, "get_hccl_comm_name"):
            return backend.get_hccl_comm_name(global_rank)
    if hasattr(process_group, "get_hccl_comm_name"):
        return process_group.get_hccl_comm_name(global_rank)
    raise RuntimeError(
        "Could not obtain the HCCL communicator name. Check PyTorch, torch_npu, and CANN."
    )


def make_route_counts(
    world_size: int, experts: int, tokens_per_route: int, count_step: int,
) -> list[list[list[int]]]:
    """Build deterministic ``[source][destination][expert]`` token counts."""
    return [
        [
            [
                tokens_per_route
                + count_step * ((source * 3 + destination * 5 + expert * 2) % 4)
                for expert in range(experts)
            ]
            for destination in range(world_size)
        ]
        for source in range(world_size)
    ]


def flatten(rows: list[list[int]]) -> list[int]:
    return [value for row in rows for value in row]


def peer_splits(counts: list[int], world_size: int, experts: int) -> list[int]:
    return [
        sum(counts[peer * experts : (peer + 1) * experts])
        for peer in range(world_size)
    ]


def all_to_allv(
    gmm_x: torch.Tensor,
    send_counts: list[int],
    recv_counts: list[int],
    world_size: int,
    experts: int,
) -> torch.Tensor:
    output = torch.empty(
        (sum(recv_counts), gmm_x.shape[1]), dtype=gmm_x.dtype, device=gmm_x.device
    )
    dist.all_to_all_single(
        output,
        gmm_x,
        output_split_sizes=peer_splits(recv_counts, world_size, experts),
        input_split_sizes=peer_splits(send_counts, world_size, experts),
    )
    return output


def to_expert_major(
    alltoall_output: torch.Tensor,
    recv_counts: list[int],
    world_size: int,
    experts: int,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Permute source-major AllToAllV output to expert-major GMM input."""
    by_expert: list[list[torch.Tensor]] = [[] for _ in range(experts)]
    offset = 0
    for source in range(world_size):
        for expert in range(experts):
            count = recv_counts[source * experts + expert]
            by_expert[expert].append(alltoall_output[offset : offset + count])
            offset += count
    if offset != alltoall_output.shape[0]:
        raise AssertionError("recv_counts do not cover the AllToAllV output")

    expert_inputs = [torch.cat(parts, dim=0) for parts in by_expert]
    return torch.cat(expert_inputs, dim=0), expert_inputs


def mm_reference(
    expert_inputs: list[torch.Tensor], expert_weights: list[torch.Tensor],
) -> torch.Tensor:
    return torch.cat(
        [torch.mm(x, weight) for x, weight in zip(expert_inputs, expert_weights)], dim=0
    )


def grouped_mm(
    expert_inputs: list[torch.Tensor], expert_weights: list[torch.Tensor],
) -> torch.Tensor:
    outputs = torch_npu.npu_grouped_matmul(
        expert_inputs, expert_weights, group_type=-1
    )
    return torch.cat(outputs, dim=0)


def max_across_ranks(value: float, device: torch.device) -> float:
    value_tensor = torch.tensor([value], dtype=torch.float32, device=device)
    dist.all_reduce(value_tensor, op=dist.ReduceOp.MAX)
    return float(value_tensor.item())


@torch.no_grad()
def benchmark(
    fn: Callable[[], object], *, warmup: int, iters: int, rounds: int,
    device: torch.device,
) -> BenchResult:
    output: object | None = None
    for _ in range(warmup):
        output = fn()
    torch_npu.npu.synchronize()
    dist.barrier()

    rounds_ms: list[float] = []
    for _ in range(rounds):
        dist.barrier()
        torch_npu.npu.synchronize()
        start = time.perf_counter()
        for _ in range(iters):
            output = fn()
        torch_npu.npu.synchronize()
        local_ms = (time.perf_counter() - start) * 1000.0 / iters
        rounds_ms.append(max_across_ranks(local_ms, device))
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
    max_abs = float((actual_f32 - expected_f32).abs().max().item())
    max_expected = float(expected_f32.abs().max().item())
    return max_abs, max_abs / max(max_expected, 1e-12)


def assert_close(
    name: str, actual: torch.Tensor, expected: torch.Tensor, rtol: float, atol: float,
) -> tuple[float, float]:
    if actual.shape != expected.shape:
        raise AssertionError(
            f"{name} shape mismatch: actual={tuple(actual.shape)}, expected={tuple(expected.shape)}"
        )
    max_abs, max_rel = summarize_diff(actual, expected)
    if not torch.allclose(actual, expected, rtol=rtol, atol=atol):
        raise AssertionError(
            f"{name} mismatch: max_abs={max_abs:.6e}, max_rel_to_peak={max_rel:.6e}, "
            f"rtol={rtol}, atol={atol}"
        )
    return max_abs, max_rel


@torch.no_grad()
def main() -> None:
    args = parse_args()
    rank, world_size, device = init_distributed()
    device_name = get_device_name(device)
    skip_reason = fused_skip_reason(device_name, world_size)
    if rank == 0 and skip_reason is not None:
        print(f"[WARNING] {skip_reason}; benchmarking the sequential path instead.")

    dtype = torch.float16 if args.dtype == "fp16" else torch.bfloat16
    torch.manual_seed(args.seed + rank)
    torch_npu.npu.manual_seed(args.seed + rank)
    route_counts = make_route_counts(
        world_size, args.experts, args.tokens_per_route, args.count_step
    )
    # Required layouts: send=[destination][expert], recv=[source][expert].
    send_counts = flatten(route_counts[rank])
    recv_counts = flatten([route_counts[source][rank] for source in range(world_size)])

    gmm_x = torch.rand(
        (sum(send_counts), args.h), dtype=dtype, device=device
    ).mul_(args.input_scale).contiguous()
    gmm_weight = torch.rand(
        (args.experts, args.h, args.n), dtype=dtype, device=device
    ).mul_(args.input_scale).contiguous()
    expert_weights = list(gmm_weight.unbind(dim=0))

    def communicate_and_permute() -> tuple[torch.Tensor, list[torch.Tensor]]:
        received = all_to_allv(gmm_x, send_counts, recv_counts, world_size, args.experts)
        return to_expert_major(received, recv_counts, world_size, args.experts)

    reference_permute, reference_inputs = communicate_and_permute()
    reference_output = mm_reference(reference_inputs, expert_weights)
    sequential_gmm_output = grouped_mm(reference_inputs, expert_weights)

    def compute_only() -> torch.Tensor:
        return grouped_mm(reference_inputs, expert_weights)

    def baseline() -> torch.Tensor:
        _, expert_inputs = communicate_and_permute()
        return grouped_mm(expert_inputs, expert_weights)

    def fused(
        hcom: str, permute_out_flag: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        return torch_npu.npu_alltoallv_gmm(
            gmm_x,
            gmm_weight,
            hcom,
            world_size,
            send_counts,
            recv_counts,
            send_counts_tensor=None,
            recv_counts_tensor=None,
            mm_x=None,
            mm_weight=None,
            trans_gmm_weight=False,
            trans_mm_weight=False,
            permute_out_flag=permute_out_flag,
        )

    baseline_max_abs, _ = assert_close(
        "npu_grouped_matmul", sequential_gmm_output, reference_output, args.rtol, args.atol
    )

    compute_result = benchmark(
        compute_only, warmup=args.warmup, iters=args.iters,
        rounds=args.rounds, device=device,
    )
    baseline_result = benchmark(
        baseline, warmup=args.warmup, iters=args.iters,
        rounds=args.rounds, device=device,
    )
    fused_result: BenchResult | None = None
    fused_max_abs = 0.0
    fused_max_rel = 0.0
    if skip_reason is None:
        hcom = get_hccl_comm_name(rank)
        fused_output, _mm_output, fused_permute = fused(hcom, permute_out_flag=True)
        torch_npu.npu.synchronize()
        fused_max_abs, fused_max_rel = assert_close(
            "npu_alltoallv_gmm", fused_output, reference_output, args.rtol, args.atol
        )
        if not torch.equal(fused_permute, reference_permute):
            max_abs, max_rel = summarize_diff(fused_permute, reference_permute)
            raise AssertionError(
                "permute_out mismatch: "
                f"max_abs={max_abs:.6e}, max_rel_to_peak={max_rel:.6e}"
            )
        fused_result = benchmark(
            lambda: fused(hcom), warmup=args.warmup, iters=args.iters,
            rounds=args.rounds, device=device,
        )

    if rank == 0:
        total_rows = sum(
            route_counts[source][destination][expert]
            for source in range(world_size)
            for destination in range(world_size)
            for expert in range(args.experts)
        )
        average_rows = total_rows / world_size
        average_comm_gb = (
            average_rows * args.h * torch.empty((), dtype=dtype).element_size() / 1e9
        )
        total_flops = 2.0 * total_rows * args.h * args.n
        compute_ms = compute_result.median_ms
        sequential_ms = baseline_result.median_ms
        fused_ms = fused_result.median_ms if fused_result is not None else None
        comm_ms = max(0.0, sequential_ms - compute_ms)
        dtype_name = "FLOAT16" if dtype == torch.float16 else "BFLOAT16"

        print("=" * 78)
        title = (
            "AllToAllV GroupedMatMul"
            if fused_result is not None else "Sequential AllToAllV + GroupedMatMul"
        )
        print(f"[SUCCESS] {title} {dtype_name} (HCCL)")
        print(
            f"  device={device_name} ranks={world_size} local_experts={args.experts} "
            f"H={args.h} N={args.n}  "
            f"route_count=[{args.tokens_per_route}, "
            f"{args.tokens_per_route + 3 * args.count_step}]"
        )
        print(f"  avg_received_rows={average_rows:.1f}  avg_data={average_comm_gb:.3f} GB/rank")
        if fused_result is not None:
            print(
                f"  correctness: fused_max_abs={fused_max_abs:.6e}, "
                f"fused_max_rel={fused_max_rel:.6e}, "
                f"gmm_max_abs={baseline_max_abs:.6e}"
            )
        else:
            print(f"  correctness: gmm_max_abs={baseline_max_abs:.6e}")
            print(f"  fused op skipped: {skip_reason}")
        print()
        print(f"  Compute-only GMM:        {compute_ms * 1e3:.1f} us")
        print(f"  Sequential A2AV + GMM:  {sequential_ms * 1e3:.1f} us")
        if fused_ms is not None:
            saved_ms = sequential_ms - fused_ms
            overlap = (
                min(100.0, max(0.0, saved_ms / min(compute_ms, comm_ms) * 100.0))
                if comm_ms > 0.0 else 0.0
            )
            print(f"  Fused A2AV + GMM:       {fused_ms * 1e3:.1f} us")
            print(f"  Speedup:                 {sequential_ms / fused_ms:.3f}x")
            print(f"  Estimated overlap eff:   {overlap:.1f}%")
            print(
                f"  Fused throughput:        "
                f"{total_flops / (fused_ms * 1e6):.0f} GFLOPS (total)"
            )
        else:
            print(
                f"  Sequential throughput:   "
                f"{total_flops / (sequential_ms * 1e6):.0f} GFLOPS (total)"
            )
        print("=" * 78)

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
