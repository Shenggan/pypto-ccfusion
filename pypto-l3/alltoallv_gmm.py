#!/usr/bin/env python3
"""Correctness-first PyPTO L3 AllToAllV + grouped GEMM example.

The input of each source rank is packed as
``[destination][local_expert][token]``. Dispatch writes every route directly
into the destination rank's expert-major communication window, ordered by
source rank. The local grouped GEMM then consumes that window and writes a
compact expert-major result.

PyPTO tensors have static shapes, so ``gmm_y`` uses the maximum receive
capacity. Only the prefix containing
``sum(recv_counts[rank])`` rows is valid; the remaining rows stay zero.

The host precomputes route offsets and receive counts. After an all-rank
barrier, SPMD dispatch cores publish 8-row chunks and signal each completed
128-row M tile so grouped GEMM can overlap communication and computation. Each
completed GEMM tile is then signaled independently, allowing SPMD compaction
to overlap grouped GEMM through a shared distributed FP16 staging window.
The GEMM body matches ``hpgemm_step1_tile.py`` with 128x256x256 tiles and a
two-stage pipelined K loop.
"""

from __future__ import annotations

import argparse
import statistics

import pypto.language as pl
import pypto.language.distributed as pld
from pypto import ir
from pypto.ir.distributed_compiled_program import DistributedConfig
from pypto.runtime import RunConfig, benchmark as runtime_benchmark

import torch


LOCAL_EXPERTS = 4

# Route counts stay COMM_ROWS-aligned while intentionally producing partial
# M tiles after per-expert aggregation. The 64/120/176/232 profile gives each
# rank 9.25 MiB of FP16 traffic at world_size=2.
TOKENS_PER_ROUTE = 64
COUNT_STEP = 56
MAX_ROUTE_COUNT = TOKENS_PER_ROUTE + 3 * COUNT_STEP

HIDDEN_SIZE = 4096
OUTPUT_SIZE = 2048

COMM_ROWS = 8
COMM_PIPELINE_ROWS = COMM_ROWS // 4
M_TILE = 128
K_TILE = 256
N_TILE = 256


def make_route_counts(world_size: int) -> torch.Tensor:
    """Return deterministic ``[source, destination, expert]`` route counts."""
    return torch.tensor(
        [
            [
                [
                    TOKENS_PER_ROUTE
                    + COUNT_STEP * ((source * 3 + destination * 5 + expert * 2) % 4)
                    for expert in range(LOCAL_EXPERTS)
                ]
                for destination in range(world_size)
            ]
            for source in range(world_size)
        ],
        dtype=torch.int32,
    )


def make_program(
    world_size: int,
    dispatch_cores: int,
    gemm_cores: int,
    compact_cores: int,
):
    recv_capacity = world_size * MAX_ROUTE_COUNT
    max_rows = LOCAL_EXPERTS * recv_capacity
    max_m_tiles = (recv_capacity + M_TILE - 1) // M_TILE
    n_tiles = OUTPUT_SIZE // N_TILE
    k_tiles = HIDDEN_SIZE // K_TILE

    padded_recv_capacity = max_m_tiles * M_TILE
    padded_rows = LOCAL_EXPERTS * padded_recv_capacity
    tasks_per_expert = max_m_tiles * n_tiles
    total_tasks = LOCAL_EXPERTS * tasks_per_expert
    max_route_chunks = MAX_ROUTE_COUNT // COMM_ROWS
    total_dispatch_tasks = world_size * LOCAL_EXPERTS * max_route_chunks
    @pl.program

    class L3AllToAllVGmm:
        @pl.function(type=pl.FunctionType.InCore)
        def all_rank_barrier(
            self,
            barrier_signal: pl.InOut[
                pld.DistributedTensor[[world_size, 1], pl.INT32]
            ],
        ) -> pld.DistributedTensor[[world_size, 1], pl.INT32]:
            ctx = pld.get_comm_ctx(barrier_signal)
            my_rank = pld.rank(ctx)
            nranks = pld.nranks(ctx)

            for peer in pl.range(nranks):
                if peer != my_rank:
                    pld.system.notify(
                        target=barrier_signal,
                        peer=peer,
                        offsets=[my_rank, 0],
                        value=1,
                        op=pld.NotifyOp.AtomicAdd,
                    )

            for src in pl.range(nranks):
                if src != my_rank:
                    pld.system.wait(
                        signal=barrier_signal,
                        offsets=[src, 0],
                        expected=1,
                        cmp=pld.WaitCmp.Ge,
                    )

            return barrier_signal

        @pl.function(type=pl.FunctionType.InCore)
        def dispatch_chunks(
            self,
            packed_x: pl.Tensor[[max_rows, HIDDEN_SIZE], pl.FP16],
            send_counts: pl.Tensor[[world_size, LOCAL_EXPERTS], pl.INT32],
            source_offsets: pl.Tensor[[world_size, LOCAL_EXPERTS], pl.INT32],
            destination_offsets: pl.Tensor[[world_size, LOCAL_EXPERTS], pl.INT32],
            recv_x: pl.InOut[
                pld.DistributedTensor[[padded_rows, HIDDEN_SIZE], pl.FP16]
            ],
            recv_tile_done: pl.InOut[
                pld.DistributedTensor[[LOCAL_EXPERTS, max_m_tiles], pl.INT32]
            ],
        ) -> pld.DistributedTensor[[padded_rows, HIDDEN_SIZE], pl.FP16]:
            ctx = pld.get_comm_ctx(recv_tile_done)
            my_rank = pld.rank(ctx)
            block_idx = pl.tile.get_block_idx()
            block_num = pl.tile.get_block_num()

            for task in pl.range(block_idx, total_dispatch_tasks, block_num):
                route = task // max_route_chunks
                chunk = task % max_route_chunks
                destination_order = route // LOCAL_EXPERTS
                destination = (destination_order + my_rank) % world_size
                expert = route % LOCAL_EXPERTS
                count = pl.cast(
                    pl.read(send_counts, [destination, expert]), pl.INDEX
                )
                row_delta = chunk * COMM_ROWS

                if row_delta < count:
                    source_row = pl.cast(
                        pl.read(source_offsets, [destination, expert]), pl.INDEX
                    )
                    destination_slot = pl.cast(
                        pl.read(destination_offsets, [destination, expert]),
                        pl.INDEX,
                    )
                    destination_row = expert * padded_recv_capacity + destination_slot
                    pld.tensor.put(
                        dst=recv_x,
                        peer=destination,
                        src=packed_x,
                        dst_offsets=[destination_row + row_delta, 0],
                        src_offsets=[source_row + row_delta, 0],
                        shape=[COMM_ROWS, HIDDEN_SIZE],
                        atomic=pld.AtomicType.None_,
                        chunk_rows=COMM_PIPELINE_ROWS,
                        chunk_cols=HIDDEN_SIZE,
                        pipeline=True,
                    )
                    pl.system.fence()
                    pld.system.notify(
                        target=recv_tile_done,
                        peer=destination,
                        offsets=[expert, (destination_slot + row_delta) // M_TILE],
                        value=1,
                        op=pld.NotifyOp.AtomicAdd,
                    )

            return recv_x

        @pl.function(type=pl.FunctionType.AIC)
        def grouped_gemm(
            self,
            recv_x: pl.InOut[
                pld.DistributedTensor[[padded_rows, HIDDEN_SIZE], pl.FP16]
            ],
            recv_counts: pl.Tensor[[LOCAL_EXPERTS, 1], pl.INT32],
            weights: pl.Tensor[[LOCAL_EXPERTS * HIDDEN_SIZE, OUTPUT_SIZE], pl.FP16],
            gmm_staging: pl.InOut[
                pld.DistributedTensor[[padded_rows, OUTPUT_SIZE], pl.FP16]
            ],
            tile_done: pl.InOut[pld.DistributedTensor[[total_tasks, 1], pl.INT32]],
            recv_tile_done: pl.InOut[
                pld.DistributedTensor[[LOCAL_EXPERTS, max_m_tiles], pl.INT32]
            ],
        ) -> pld.DistributedTensor[[padded_rows, OUTPUT_SIZE], pl.FP16]:
            ctx = pld.get_comm_ctx(tile_done)
            my_rank = pld.rank(ctx)
            block_idx = pl.tile.get_block_idx()
            block_num = pl.tile.get_block_num()

            for task in pl.range(block_idx, total_tasks, block_num):
                expert = task // tasks_per_expert
                local_task = task % tasks_per_expert
                m_block = local_task // n_tiles
                n_block = local_task % n_tiles
                m0 = m_block * M_TILE
                n0 = n_block * N_TILE
                expert_count = pl.cast(pl.read(recv_counts, [expert, 0]), pl.INDEX)

                if m0 < expert_count:
                    valid_rows = pl.min(M_TILE, expert_count - m0)
                    expected_chunks = pl.cast(valid_rows // COMM_ROWS, pl.INT32)
                    pld.system.wait(
                        signal=recv_tile_done,
                        offsets=[expert, m_block],
                        expected=expected_chunks,
                        cmp=pld.WaitCmp.Ge,
                    )
                    acc = pl.create_tile(
                        [M_TILE, N_TILE],
                        dtype=pl.FP32,
                        target_memory=pl.Mem.Acc,
                    )
                    for k_block in pl.pipeline(0, k_tiles, stage=2):
                        k0 = k_block * K_TILE
                        x_mat = pl.load(
                            recv_x,
                            [expert * padded_recv_capacity + m0, k0],
                            [M_TILE, K_TILE],
                            target_memory=pl.MemorySpace.Mat,
                        )
                        w_mat = pl.load(
                            weights,
                            [expert * HIDDEN_SIZE + k0, n0],
                            [K_TILE, N_TILE],
                            target_memory=pl.MemorySpace.Mat,
                        )
                        if k_block == 0:
                            acc = pl.matmul(x_mat, w_mat)
                        else:
                            acc = pl.matmul_acc(acc, x_mat, w_mat)

                    # acc is FP32 in Acc/L0C while staging is FP16. Every store
                    # is a full M tile, so FixPipe can cast directly to FP16.
                    gmm_staging = pl.store(
                        acc,
                        [expert * padded_recv_capacity + m0, n0],
                        gmm_staging,
                    )
                    # Complete the FIX writeback before signaling compaction.
                    # This keeps automatic synchronization for the pipelined K loop.
                    pl.system.barrier(pipe=pl.PipeType.ALL)
                    pld.system.notify(
                        target=tile_done,
                        peer=my_rank,
                        offsets=[task, 0],
                        value=1,
                        op=pld.NotifyOp.AtomicAdd,
                    )

            return gmm_staging


        @pl.function(type=pl.FunctionType.InCore)
        def compact_gmm_output(
            self,
            gmm_staging: pl.InOut[
                pld.DistributedTensor[[padded_rows, OUTPUT_SIZE], pl.FP16]
            ],
            recv_counts: pl.Tensor[[LOCAL_EXPERTS, 1], pl.INT32],
            tile_done: pl.InOut[pld.DistributedTensor[[total_tasks, 1], pl.INT32]],
            gmm_y: pl.Out[pl.Tensor[[max_rows, OUTPUT_SIZE], pl.FP16]],
        ) -> pl.Tensor[[max_rows, OUTPUT_SIZE], pl.FP16]:
            block_idx = pl.tile.get_block_idx()
            block_num = pl.tile.get_block_num()

            for task in pl.range(block_idx, total_tasks, block_num):
                expert = task // tasks_per_expert
                local_task = task % tasks_per_expert
                m_block = local_task // n_tiles
                n_block = local_task % n_tiles
                count = pl.read(recv_counts, [expert, 0])
                expert_count = pl.cast(count, pl.INDEX)
                m0 = m_block * M_TILE

                if m0 < expert_count:
                    compact_offset = pl.const(0, pl.INT32)
                    for previous_expert in pl.range(expert):
                        compact_offset = compact_offset + pl.read(
                            recv_counts, [previous_expert, 0]
                        )
                    compact_row = pl.cast(compact_offset, pl.INDEX)
                    valid_rows = pl.min(M_TILE, expert_count - m0)
                    row_blocks = valid_rows // COMM_ROWS
                    n0 = n_block * N_TILE
                    pld.system.wait(
                        signal=tile_done,
                        offsets=[task, 0],
                        expected=1,
                        cmp=pld.WaitCmp.Ge,
                    )

                    for row_block in pl.range(row_blocks):
                        row_delta = row_block * COMM_ROWS
                        result_tile = pl.load(
                            gmm_staging,
                            [
                                expert * padded_recv_capacity + m0 + row_delta,
                                n0,
                            ],
                            [COMM_ROWS, N_TILE],
                        )
                        gmm_y = pl.store(
                            result_tile,
                            [compact_row + m0 + row_delta, n0],
                            gmm_y,
                        )
            return gmm_y

        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_orch(
            self,
            packed_x: pl.Tensor[[max_rows, HIDDEN_SIZE], pl.FP16],
            weights: pl.Tensor[[LOCAL_EXPERTS * HIDDEN_SIZE, OUTPUT_SIZE], pl.FP16],
            send_counts: pl.Tensor[[world_size, LOCAL_EXPERTS], pl.INT32],
            source_offsets: pl.Tensor[[world_size, LOCAL_EXPERTS], pl.INT32],
            destination_offsets: pl.Tensor[[world_size, LOCAL_EXPERTS], pl.INT32],
            gmm_y: pl.Out[pl.Tensor[[max_rows, OUTPUT_SIZE], pl.FP16]],
            permute_out: pl.Out[pl.Tensor[[max_rows, HIDDEN_SIZE], pl.FP16]],
            recv_counts: pl.Tensor[[LOCAL_EXPERTS, 1], pl.INT32],
            recv_x: pl.InOut[
                pld.DistributedTensor[[padded_rows, HIDDEN_SIZE], pl.FP16]
            ],
            gmm_staging: pl.InOut[
                pld.DistributedTensor[[padded_rows, OUTPUT_SIZE], pl.FP16]
            ],
            recv_tile_done: pl.InOut[
                pld.DistributedTensor[[LOCAL_EXPERTS, max_m_tiles], pl.INT32]
            ],
            tile_done: pl.InOut[pld.DistributedTensor[[total_tasks, 1], pl.INT32]],
            barrier_signal: pl.InOut[
                pld.DistributedTensor[[world_size, 1], pl.INT32]
            ],
        ) -> tuple[
            pl.Tensor[[max_rows, OUTPUT_SIZE], pl.FP16],
            pl.Tensor[[max_rows, HIDDEN_SIZE], pl.FP16],
            pl.Tensor[[LOCAL_EXPERTS, 1], pl.INT32],
        ]:
            with pl.manual_scope():
                barrier_signal, barrier_tid = pl.submit(
                    self.all_rank_barrier,
                    barrier_signal,
                )
                _recv_x, _ = pl.spmd_submit(
                    self.dispatch_chunks,
                    packed_x,
                    send_counts,
                    source_offsets,
                    destination_offsets,
                    recv_x,
                    recv_tile_done,
                    core_num=dispatch_cores,
                    timing_slot=0,
                    deps=[barrier_tid],
                )
                _gmm_staging, _ = pl.spmd_submit(
                    self.grouped_gemm,
                    recv_x,
                    recv_counts,
                    weights,
                    gmm_staging,
                    tile_done,
                    recv_tile_done,
                    core_num=gemm_cores,
                    timing_slot=0,
                    deps=[barrier_tid],
                )
                gmm_y, _ = pl.spmd_submit(
                    self.compact_gmm_output,
                    gmm_staging,
                    recv_counts,
                    tile_done,
                    gmm_y,
                    core_num=compact_cores,
                    timing_slot=0,
                    deps=[barrier_tid],
                )
            return gmm_y, permute_out, recv_counts

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(
            self,
            packed_inputs: pl.Tensor[[world_size, max_rows, HIDDEN_SIZE], pl.FP16],
            weights: pl.Tensor[
                [world_size, LOCAL_EXPERTS * HIDDEN_SIZE, OUTPUT_SIZE], pl.FP16
            ],
            send_counts: pl.Tensor[[world_size, world_size, LOCAL_EXPERTS], pl.INT32],
            source_offsets: pl.Tensor[
                [world_size, world_size, LOCAL_EXPERTS], pl.INT32
            ],
            destination_offsets: pl.Tensor[[world_size, world_size, LOCAL_EXPERTS], pl.INT32],
            gmm_y: pl.Out[pl.Tensor[[world_size, max_rows, OUTPUT_SIZE], pl.FP16]],
            permute_out: pl.Out[pl.Tensor[[world_size, max_rows, HIDDEN_SIZE], pl.FP16]],
            recv_counts: pl.Tensor[[world_size, LOCAL_EXPERTS, 1], pl.INT32],
        ) -> tuple[
            pl.Tensor[[world_size, max_rows, OUTPUT_SIZE], pl.FP16],
            pl.Tensor[[world_size, max_rows, HIDDEN_SIZE], pl.FP16],
            pl.Tensor[[world_size, LOCAL_EXPERTS, 1], pl.INT32],
        ]:
            recv_x_buf = pld.alloc_window_buffer([padded_rows, HIDDEN_SIZE], dtype=pl.FP16)
            gmm_staging_buf = pld.alloc_window_buffer(
                [padded_rows, OUTPUT_SIZE], dtype=pl.FP16
            )
            recv_tile_done_buf = pld.alloc_window_buffer(
                [LOCAL_EXPERTS, max_m_tiles], dtype=pl.INT32
            )
            tile_done_buf = pld.alloc_window_buffer([total_tasks, 1], dtype=pl.INT32)

            barrier_signal_buf = pld.alloc_window_buffer([world_size, 1], dtype=pl.INT32)
            for rank in pl.range(pld.world_size()):
                recv_x = pld.window(
                    recv_x_buf,
                    [padded_rows, HIDDEN_SIZE],
                    dtype=pl.FP16,
                )
                tile_done = pld.window(tile_done_buf, [total_tasks, 1], dtype=pl.INT32)
                gmm_staging = pld.window(
                    gmm_staging_buf,
                    [padded_rows, OUTPUT_SIZE],
                    dtype=pl.FP16,
                )
                recv_tile_done = pld.window(
                    recv_tile_done_buf,
                    [LOCAL_EXPERTS, max_m_tiles],
                    dtype=pl.INT32,
                )
                barrier_signal = pld.window(
                    barrier_signal_buf, [world_size, 1], dtype=pl.INT32
                )
                self.chip_orch(
                    packed_inputs[rank],
                    weights[rank],
                    send_counts[rank],
                    source_offsets[rank],
                    destination_offsets[rank],
                    gmm_y[rank],
                    permute_out[rank],
                    recv_counts[rank],
                    recv_x,
                    gmm_staging,
                    recv_tile_done,
                    tile_done,
                    barrier_signal,
                    device=rank,
                )
            return gmm_y, permute_out, recv_counts

    return L3AllToAllVGmm


def build_inputs(
    world_size: int,
    seed: int,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Create inputs and host-precomputed AllToAllV route metadata."""
    torch.manual_seed(seed)
    counts = make_route_counts(world_size)
    max_rows = LOCAL_EXPERTS * world_size * MAX_ROUTE_COUNT
    source_offsets = torch.zeros_like(counts)
    destination_offsets = torch.zeros_like(counts)
    destination_rows = torch.zeros((world_size, LOCAL_EXPERTS), dtype=torch.int32)
    packed_inputs = torch.zeros((world_size, max_rows, HIDDEN_SIZE), dtype=torch.float16)
    weights = torch.rand(
        (world_size, LOCAL_EXPERTS * HIDDEN_SIZE, OUTPUT_SIZE),
        dtype=torch.float32,
    ).mul_(0.02).to(torch.float16)

    for source in range(world_size):
        active_rows = int(counts[source].sum().item())
        packed_inputs[source, :active_rows] = torch.rand(
            (active_rows, HIDDEN_SIZE),
            dtype=torch.float32,
        ).mul_(0.02).to(torch.float16)
    for source in range(world_size):
        source_row = 0
        for destination in range(world_size):
            for expert in range(LOCAL_EXPERTS):
                count = int(counts[source, destination, expert].item())
                source_offsets[source, destination, expert] = source_row
                destination_offsets[source, destination, expert] = destination_rows[
                    destination, expert
                ]
                source_row += count
                destination_rows[destination, expert] += count

    recv_counts = destination_rows.unsqueeze(-1).contiguous()
    return (
        packed_inputs,
        weights,
        counts,
        source_offsets,
        destination_offsets,
        recv_counts,
    )


def expected_outputs(
    packed_inputs: torch.Tensor,
    weights: torch.Tensor,
    send_counts: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Replay source-rank-ordered AllToAllV, permutation, and grouped matmul."""
    world_size = packed_inputs.shape[0]
    max_rows = packed_inputs.shape[1]
    expected_y = torch.zeros((world_size, max_rows, OUTPUT_SIZE), dtype=torch.float16)
    expected_permute = torch.zeros_like(packed_inputs)
    expected_counts = torch.zeros((world_size, LOCAL_EXPERTS, 1), dtype=torch.int32)

    source_offsets = torch.zeros_like(send_counts)
    for source in range(world_size):
        offset = 0
        for destination in range(world_size):
            for expert in range(LOCAL_EXPERTS):
                source_offsets[source, destination, expert] = offset
                offset += int(send_counts[source, destination, expert].item())

    for destination in range(world_size):
        compact_offset = 0
        for expert in range(LOCAL_EXPERTS):
            parts = []
            for source in range(world_size):
                count = int(send_counts[source, destination, expert].item())
                offset = int(source_offsets[source, destination, expert].item())
                parts.append(packed_inputs[source, offset : offset + count])
            expert_input = torch.cat(parts, dim=0)
            count = expert_input.shape[0]
            expected_counts[destination, expert, 0] = count
            expected_permute[destination, compact_offset : compact_offset + count] = expert_input
            expert_weight = weights[
                destination,
                expert * HIDDEN_SIZE : (expert + 1) * HIDDEN_SIZE,
            ]
            expert_output = torch.matmul(
                expert_input.to(torch.float32),
                expert_weight.to(torch.float32),
            ).to(torch.float16)
            expected_y[destination, compact_offset : compact_offset + count] = expert_output
            compact_offset += count

    return expected_y, expected_permute, expected_counts


def summarize_us(samples: list[float]) -> str:
    if not samples:
        return "n/a"
    stdev = statistics.stdev(samples) if len(samples) > 1 else 0.0
    return (
        f"min={min(samples):.1f} median={statistics.median(samples):.1f} "
        f"mean={statistics.fmean(samples):.1f} max={max(samples):.1f} stdev={stdev:.1f}"
    )


def task_timing_slot_per_round_us(stats, slot: int) -> list[float]:
    """Return the slowest rank's tagged device interval for each L3 round."""
    span_name = f"chip.run.runner_run.device_wall.task_slot_{slot}"

    def invocation_us(invocation) -> float | None:
        span = invocation.by_name().get(span_name)
        return span.dur_us if span is not None else None

    if stats.rounds_dispatches:
        per_round = []
        for ranks in stats.rounds_dispatches:
            rank_us = []
            for dispatches in ranks.values():
                samples = [sample for invocation in dispatches if (sample := invocation_us(invocation)) is not None]
                if samples:
                    rank_us.append(max(samples))
            if rank_us:
                per_round.append(max(rank_us))
        return per_round

    return [sample for invocation in stats.invocations if (sample := invocation_us(invocation)) is not None]


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a PyPTO L3 AllToAllV + grouped GEMM example.")
    parser.add_argument(
        "-p",
        "--platform",
        default="a2a3",
        choices=["a2a3", "a2a3sim", "a5", "a5sim"],
    )
    parser.add_argument(
        "-d",
        "--device",
        default="0,1",
        help="comma-separated device IDs; rank count is inferred from the list",
    )
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--compact-cores", type=int, default=4)
    parser.add_argument("--dispatch-cores", type=int, default=4)
    parser.add_argument(
        "--gemm-cores",
        type=int,
        help="SPMD cores for the grouped GEMM (28 on two A5 devices, otherwise 8)",
    )
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--rtol", type=float, default=5e-2)
    parser.add_argument("--atol", type=float, default=3e-2)
    parser.add_argument("--enable-chip-swimlane", action="store_true")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--benchmark-rounds", type=int, default=20)
    parser.add_argument("--benchmark-warmup", type=int, default=5)
    args = parser.parse_args()

    device_ids = [int(device) for device in args.device.split(",") if device]
    world_size = len(device_ids)
    if world_size < 2:
        parser.error(f"need at least 2 devices, got {device_ids}")
    a5_pair = args.platform == "a5" and world_size == 2
    if args.gemm_cores is None:
        args.gemm_cores = 28 if a5_pair else 8
    if args.gemm_cores <= 0:
        parser.error("--gemm-cores must be positive")
    if args.dispatch_cores <= 0:
        parser.error("--dispatch-cores must be positive")
    if args.compact_cores <= 0:
        parser.error("--compact-cores must be positive")
    if args.benchmark_rounds <= 0:
        parser.error("--benchmark-rounds must be positive")
    if args.benchmark_warmup < 0:
        parser.error("--benchmark-warmup must be non-negative")
    if HIDDEN_SIZE % K_TILE != 0 or OUTPUT_SIZE % N_TILE != 0:
        parser.error("HIDDEN_SIZE and OUTPUT_SIZE must be divisible by their tile sizes")
    if TOKENS_PER_ROUTE % COMM_ROWS != 0 or COUNT_STEP % COMM_ROWS != 0:
        parser.error("all generated route counts must be divisible by COMM_ROWS")

    program = make_program(
        world_size,
        args.dispatch_cores,
        args.gemm_cores,
        args.compact_cores,
    )
    compiled = ir.compile(
        program,
        platform=args.platform,
        distributed_config=DistributedConfig(device_ids=device_ids, num_sub_workers=0),
    )
    if args.compile_only:
        return 0

    (
        packed_inputs,
        weights,
        send_counts,
        source_offsets,
        destination_offsets,
        recv_counts,
    ) = build_inputs(world_size, args.seed)
    max_rows = LOCAL_EXPERTS * world_size * MAX_ROUTE_COUNT
    gmm_y = torch.zeros((world_size, max_rows, OUTPUT_SIZE), dtype=torch.float16)
    permute_out = torch.zeros((world_size, max_rows, HIDDEN_SIZE), dtype=torch.float16)
    if args.benchmark:
        for tensor in (
            packed_inputs,
            weights,
            send_counts,
            source_offsets,
            destination_offsets,
            recv_counts,
            gmm_y,
            permute_out,
        ):
            tensor.share_memory_()

    run_config = RunConfig(platform=args.platform, enable_chip_swimlane=args.enable_chip_swimlane)
    compiled(
        packed_inputs,
        weights,
        send_counts,
        source_offsets,
        destination_offsets,
        gmm_y,
        permute_out,
        recv_counts,
        config=run_config,
    )

    expected_y, _expected_permute, expected_counts = expected_outputs(
        packed_inputs,
        weights,
        send_counts,
    )
    if not torch.equal(recv_counts, expected_counts):
        print(f"receive-count mismatch: got={recv_counts.tolist()} expected={expected_counts.tolist()}")
        return 1

    max_gmm_diff = 0.0
    for rank in range(world_size):
        valid_rows = int(expected_counts[rank].sum().item())

        got_y = gmm_y[rank, :valid_rows]
        ref_y = expected_y[rank, :valid_rows]
        rank_diff = (got_y.float() - ref_y.float()).abs().max().item()
        max_gmm_diff = max(max_gmm_diff, rank_diff)
        if not torch.allclose(got_y, ref_y, rtol=args.rtol, atol=args.atol):
            abs_diff = (got_y.float() - ref_y.float()).abs()
            max_flat = int(abs_diff.argmax().item())
            max_row, max_col = divmod(max_flat, OUTPUT_SIZE)
            expert_offset = 0
            max_expert = 0
            expert_row = max_row
            for expert in range(LOCAL_EXPERTS):
                expert_count = int(expected_counts[rank, expert, 0].item())
                if max_row < expert_offset + expert_count:
                    max_expert = expert
                    expert_row = max_row - expert_offset
                    break
                expert_offset += expert_count
            close = torch.isclose(got_y, ref_y, rtol=args.rtol, atol=args.atol)
            bad_rows = torch.nonzero(~close.all(dim=1), as_tuple=False).flatten().tolist()
            print(
                f"grouped-GEMM mismatch at rank {rank}: max diff={rank_diff:.6f}, "
                f"compact_row={max_row}, expert={max_expert}, expert_row={expert_row}, "
                f"column={max_col}, actual={got_y[max_row, max_col].item():.6f}, "
                f"expected={ref_y[max_row, max_col].item():.6f}"
            )
            print(f"failing compact rows at rank {rank}: {bad_rows}")
            return 1

    print(
        "PyPTO L3 AllToAllV + grouped GEMM passed: "
        f"ranks={world_size}, experts={LOCAL_EXPERTS}, H={HIDDEN_SIZE}, N={OUTPUT_SIZE}, "
        f"max_gmm_diff={max_gmm_diff:.6f}"
    )

    if args.benchmark:
        stats = runtime_benchmark(
            compiled,
            (
                packed_inputs,
                weights,
                send_counts,
                source_offsets,
                destination_offsets,
                gmm_y,
                permute_out,
                recv_counts,
            ),
            rounds=args.benchmark_rounds,
            warmup=args.benchmark_warmup,
            config=run_config,
        )
        print(
            f"benchmark rounds={stats.rounds} warmup={stats.warmup} "
            f"gemm_cores={args.gemm_cores} dispatch_cores={args.dispatch_cores} "
            f"compact_cores={args.compact_cores}"
        )
        device_us = task_timing_slot_per_round_us(stats, 0)
        print(f"benchmark measured_device_us (task_slot_0): {summarize_us(device_us)}")
        host_us = stats.per_round("host")
        if host_us:
            print(f"benchmark host_round_us: {summarize_us(host_us)}")
        union_us = stats.per_round("union")
        if union_us:
            print(f"benchmark union_round_us: {summarize_us(union_us)}")

        if not device_us:
            print("benchmark note: task timing span is unavailable; fall back to host/union timing")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
