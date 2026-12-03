#!/usr/bin/env python3
"""N-rank chunked L3 allgather + GEMM example.

This keeps the example intentionally small and explicit:

1. Specialize the distributed setup to the requested rank count.
2. Split each rank-local ``A`` shard into ``M_TILE`` row tiles.
3. Publish each chunk with explicit ``pld.tensor.put``.
4. Run one merged AIC kernel via ``pl.spmd_submit`` so multiple cores:
   - split the local chunk GEMMs across cores first
   - then wait on the exact remote ``[src_rank, chunk_idx]`` signal cell
     and compute the matching remote chunk.

The structure stays close to the earlier version: manual submit for
communication and one merged ``gemm_from_gathered`` compute kernel.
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

MAT_M = 8192
MAT_K = 8192
MAT_N = 8192

M_TILE = 128
K_TILE = 256
N_TILE = 256
L0_K_TILE = 64
COMM_CHUNK_ROWS = 2
K_TILES = MAT_K // K_TILE
N_TILES = MAT_N // N_TILE

# Slot 0 brackets the measured L3 work: the runtime reports the interval from
# the first tagged task dispatch to the final tagged task completion as
# ``*.runner_run.device_wall.task_slot_0``.  ``timing_slot`` intentionally
# requires an integer literal, so use ``0`` directly at each submit site.


def mat_m_local(world_size: int, m_tile: int = M_TILE) -> int:
    if MAT_M % world_size != 0:
        raise ValueError(f"MAT_M={MAT_M} must be divisible by world_size={world_size}")
    local = MAT_M // world_size
    if local % m_tile != 0:
        raise ValueError(f"MAT_M_LOCAL={local} must be divisible by M_TILE={m_tile}")
    return local


def make_program(
    world_size: int,
    comm_cores: int,
    gemm_cores: int,
    *,
    m_tile: int = M_TILE,
    comm_chunk_rows: int = COMM_CHUNK_ROWS,
):
    MAT_M_LOCAL = mat_m_local(world_size, m_tile)
    M_TILE = m_tile
    M_TILES = MAT_M_LOCAL // M_TILE

    @pl.program
    class L3AllGatherGemm:
        @pl.function(type=pl.FunctionType.InCore)
        def all_rank_barrier(
            self,
            barrier_signal: pl.InOut[pld.DistributedTensor[[world_size, 1], pl.INT32]],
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
        def comm_local_shard(
            self,
            local_a: pl.Tensor[[MAT_M_LOCAL, MAT_K], pl.FP16],
            gathered: pl.InOut[pld.DistributedTensor[[MAT_M, MAT_K], pl.FP16]],
            signal: pl.InOut[pld.DistributedTensor[[world_size, M_TILES], pl.INT32]],
        ) -> pld.DistributedTensor[[MAT_M, MAT_K], pl.FP16]:
            ctx = pld.get_comm_ctx(gathered)
            my_rank = pld.rank(ctx)
            nranks = pld.nranks(ctx)
            rank_row_offset = my_rank * MAT_M_LOCAL

            block_idx = pl.tile.get_block_idx()
            block_num = pl.tile.get_block_num()
            peer_count = nranks - 1

            # skip for local chunk, which is already in place in the local buffer
            # for chunk_idx in pl.range(block_idx, M_TILES, block_num):
            #     local_row_offset = chunk_idx * M_TILE
            #     global_row_offset = rank_row_offset + local_row_offset

            #     for kb in pl.range(K_TILES):
            #         k0 = kb * K_TILE
            #         local_chunk = pl.load(local_a, [local_row_offset, k0], [M_TILE, K_TILE])
            #         gathered = pl.store(local_chunk, [global_row_offset, k0], gathered)

            # Give each peer a core group; extra cores split that peer's
            # chunks cyclically so low-index chunks are published early.
            base_peer_cores = block_num // peer_count
            extra_peer_cores = block_num % peer_count
            for peer in pl.range(nranks):
                if peer != my_rank:
                    peer_slot = peer 
                    if peer >= my_rank:
                        peer_slot = peer - 1
                    group_begin = peer_slot * base_peer_cores
                    group_size = base_peer_cores
                    if peer_slot < extra_peer_cores:
                        group_begin = group_begin + peer_slot
                        group_size = group_size + 1
                    else:
                        group_begin = group_begin + extra_peer_cores
                    if block_idx >= group_begin and block_idx < group_begin + group_size:
                        chunk_lane = block_idx - group_begin
                        for chunk_idx in pl.range(chunk_lane, M_TILES, group_size):
                            local_row_offset = chunk_idx * M_TILE
                            global_row_offset = rank_row_offset + local_row_offset
                            pld.tensor.put(
                                gathered,
                                peer=peer,
                                src=local_a,
                                dst_offsets=[global_row_offset, 0],
                                src_offsets=[local_row_offset, 0],
                                shape=[M_TILE, MAT_K],
                                atomic=pld.AtomicType.None_,
                                chunk_rows=comm_chunk_rows,
                                chunk_cols=MAT_K,
                                pipeline=True,
                            )
                            pl.system.fence()
                            pld.system.notify(
                                target=signal,
                                peer=peer,
                                offsets=[my_rank, chunk_idx],
                                value=1,
                                op=pld.NotifyOp.AtomicAdd,
                            )

            return gathered

        @pl.function(type=pl.FunctionType.AIC)
        def gemm_from_gathered(
            self,
            local_a: pl.Tensor[[MAT_M_LOCAL, MAT_K], pl.FP16],
            gathered: pl.InOut[pld.DistributedTensor[[MAT_M, MAT_K], pl.FP16]],
            signal: pl.InOut[pld.DistributedTensor[[world_size, M_TILES], pl.INT32]],
            weight: pl.Tensor[[MAT_K, MAT_N], pl.FP16],
            out: pl.Out[pl.Tensor[[MAT_M, MAT_N], pl.FP16]],
        ) -> pl.Tensor[[MAT_M, MAT_N], pl.FP16]:
            ctx = pld.get_comm_ctx(gathered)
            my_rank = pld.rank(ctx)
            nranks = pld.nranks(ctx)

            block_idx = pl.tile.get_block_idx()
            block_num = pl.tile.get_block_num()

            gemm_tasks = M_TILES * N_TILES
            l0_tiles = K_TILE // L0_K_TILE

            # Prime the accumulator handoff and both ping-pong slots.
            pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.M, 1)
            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 0)
            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 1)
            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0)
            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1)

            # local chunk GEMM first, partitioned across (chunk_idx, nb) tasks.
            for task_idx in pl.range(block_idx, gemm_tasks, block_num):
                chunk_idx = task_idx // N_TILES
                nb = task_idx % N_TILES
                local_row_offset = chunk_idx * M_TILE
                global_row_offset = my_rank * MAT_M_LOCAL + local_row_offset
                n0 = nb * N_TILE
                acc = pl.create_tile([M_TILE, N_TILE], dtype=pl.FP32, target_memory=pl.Mem.Acc)

                pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.M, 1)

                mat_slot = 1
                for kb in pl.range(0, K_TILES):
                    mat_slot = (mat_slot + 1) % 2
                    k0 = kb * K_TILE

                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, mat_slot)

                    ak_mat: pl.Tile[[M_TILE, K_TILE], pl.FP16, pl.MemRef("ak_mat_pool", slots=2)[mat_slot], pl.Mem.Mat] = pl.load(
                        local_a,
                        [local_row_offset, k0],
                        [M_TILE, K_TILE],
                        target_memory=pl.MemorySpace.Mat,
                    )
                    wk_mat: pl.Tile[[K_TILE, N_TILE], pl.FP16, pl.MemRef("wk_mat_pool", slots=2)[mat_slot], pl.Mem.Mat] = pl.load(
                        weight,
                        [k0, n0],
                        [K_TILE, N_TILE],
                        target_memory=pl.MemorySpace.Mat,
                    )
                    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, mat_slot)
                    pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, mat_slot)

                    l0_slot = 1
                    for ko_idx in pl.range(0, l0_tiles):
                        ko = ko_idx * L0_K_TILE
                        l0_slot = (l0_slot + 1) % 2

                        pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, l0_slot)

                        ak_left: pl.Tile[[M_TILE, L0_K_TILE], pl.FP16, pl.MemRef("ak_left_pool", slots=2)[l0_slot], pl.Mem.Left] = pl.tile.extract(
                            ak_mat,
                            0,
                            ko,
                            [M_TILE, L0_K_TILE],
                            target_memory=pl.Mem.Left,
                        )
                        wk_right: pl.Tile[[L0_K_TILE, N_TILE], pl.FP16, pl.MemRef("wk_right_pool", slots=2)[l0_slot], pl.Mem.Right] = pl.tile.extract(
                            wk_mat,
                            ko,
                            0,
                            [L0_K_TILE, N_TILE],
                            target_memory=pl.Mem.Right,
                        )
                        pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, l0_slot)
                        pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, l0_slot)

                        if kb == 0 and ko_idx == 0:
                            acc = pl.matmul(ak_left, wk_right)
                        else:
                            acc = pl.matmul_acc(acc, ak_left, wk_right)
                        pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, l0_slot)

                    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, mat_slot)

                pl.system.set_flag(pl.PipeType.M, pl.PipeType.FIX, 0)
                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.FIX, 0)
                out = pl.store(acc, [global_row_offset, n0], out)
                pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.M, 1)

            # remote chunk GEMMs: wait on the M-only signal cell, then compute the
            # assigned remote (chunk_idx, nb) tile.
            for src_rank in pl.range(nranks):
                if src_rank != my_rank:
                    for task_idx in pl.range(block_idx, gemm_tasks, block_num):
                        chunk_idx = task_idx // N_TILES
                        nb = task_idx % N_TILES
                        remote_row_offset = chunk_idx * M_TILE
                        remote_global_row_offset = src_rank * MAT_M_LOCAL + remote_row_offset
                        n0 = nb * N_TILE

                        pld.system.wait(
                            signal=signal,
                            offsets=[src_rank, chunk_idx],
                            expected=1,
                            cmp=pld.WaitCmp.Ge,
                        )

                        acc = pl.create_tile([M_TILE, N_TILE], dtype=pl.FP32, target_memory=pl.Mem.Acc)

                        pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.M, 1)

                        mat_slot = 1
                        for kb in pl.range(0, K_TILES):
                            mat_slot = (mat_slot + 1) % 2
                            k0 = kb * K_TILE

                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, mat_slot)

                            ak_mat: pl.Tile[[M_TILE, K_TILE], pl.FP16, pl.MemRef("ak_mat_pool", slots=2)[mat_slot], pl.Mem.Mat] = pl.load(
                                gathered,
                                [remote_global_row_offset, k0],
                                [M_TILE, K_TILE],
                                target_memory=pl.MemorySpace.Mat,
                            )
                            wk_mat: pl.Tile[[K_TILE, N_TILE], pl.FP16, pl.MemRef("wk_mat_pool", slots=2)[mat_slot], pl.Mem.Mat] = pl.load(
                                weight,
                                [k0, n0],
                                [K_TILE, N_TILE],
                                target_memory=pl.MemorySpace.Mat,
                            )
                            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, mat_slot)
                            pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, mat_slot)

                            l0_slot = 1
                            for ko_idx in pl.range(0, l0_tiles):
                                ko = ko_idx * L0_K_TILE
                                l0_slot = (l0_slot + 1) % 2

                                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, l0_slot)

                                ak_left: pl.Tile[[M_TILE, L0_K_TILE], pl.FP16, pl.MemRef("ak_left_pool", slots=2)[l0_slot], pl.Mem.Left] = pl.tile.extract(
                                    ak_mat,
                                    0,
                                    ko,
                                    [M_TILE, L0_K_TILE],
                                    target_memory=pl.Mem.Left,
                                )
                                wk_right: pl.Tile[[L0_K_TILE, N_TILE], pl.FP16, pl.MemRef("wk_right_pool", slots=2)[l0_slot], pl.Mem.Right] = pl.tile.extract(
                                    wk_mat,
                                    ko,
                                    0,
                                    [L0_K_TILE, N_TILE],
                                    target_memory=pl.Mem.Right,
                                )
                                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, l0_slot)
                                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, l0_slot)

                                if kb == 0 and ko_idx == 0:
                                    acc = pl.matmul(ak_left, wk_right)
                                else:
                                    acc = pl.matmul_acc(acc, ak_left, wk_right)
                                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, l0_slot)

                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, mat_slot)

                        pl.system.set_flag(pl.PipeType.M, pl.PipeType.FIX, 0)
                        pl.system.wait_flag(pl.PipeType.M, pl.PipeType.FIX, 0)
                        out = pl.store(acc, [remote_global_row_offset, n0], out)
                        pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.M, 1)

            pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.M, 1)
            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 0)
            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 1)
            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0)
            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1)

            return out

        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_orch(
            self,
            local_a: pl.Tensor[[MAT_M_LOCAL, MAT_K], pl.FP16],
            weight: pl.Tensor[[MAT_K, MAT_N], pl.FP16],
            out: pl.Out[pl.Tensor[[MAT_M, MAT_N], pl.FP16]],
            gathered: pl.InOut[pld.DistributedTensor[[MAT_M, MAT_K], pl.FP16]],
            barrier_signal: pl.InOut[pld.DistributedTensor[[world_size, 1], pl.INT32]],
            signal: pl.InOut[pld.DistributedTensor[[world_size, M_TILES], pl.INT32]],
        ) -> pl.Tensor[[MAT_M, MAT_N], pl.FP16]:

            with pl.manual_scope():
                barrier_signal, barrier_tid = pl.submit(self.all_rank_barrier, barrier_signal)
                _gathered, _ = pl.spmd_submit(
                    self.comm_local_shard,
                    local_a,
                    gathered,
                    signal,
                    core_num=comm_cores,
                    timing_slot=0,
                    deps=[barrier_tid],
                )
                out, _ = pl.spmd_submit(
                    self.gemm_from_gathered,
                    local_a,
                    gathered,
                    signal,
                    weight,
                    out,
                    core_num=gemm_cores,
                    timing_slot=0,
                    deps=[barrier_tid],
                )

            return out

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(
            self,
            inputs: pl.Tensor[[world_size, MAT_M_LOCAL, MAT_K], pl.FP16],
            weight: pl.Tensor[[MAT_K, MAT_N], pl.FP16],
            outputs: pl.Out[pl.Tensor[[world_size, MAT_M, MAT_N], pl.FP16]],
        ) -> pl.Tensor[[world_size, MAT_M, MAT_N], pl.FP16]:
            gathered_buf = pld.alloc_window_buffer([MAT_M, MAT_K], dtype=pl.FP16)
            signal_buf = pld.alloc_window_buffer([world_size, M_TILES], dtype=pl.INT32)
            barrier_signal_buf = pld.alloc_window_buffer([world_size, 1], dtype=pl.INT32)
            
            for rank in pl.range(pld.world_size()):
                gathered = pld.window(gathered_buf, [MAT_M, MAT_K], dtype=pl.FP16)
                signal = pld.window(signal_buf, [world_size, M_TILES], dtype=pl.INT32)
                barrier_signal = pld.window(barrier_signal_buf, [world_size, 1], dtype=pl.INT32)
                self.chip_orch(inputs[rank], weight, outputs[rank], gathered, barrier_signal, signal, device=rank)

            return outputs

    return L3AllGatherGemm


def build_inputs(world_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(0)

    mat_m_local_size = mat_m_local(world_size)
    rank_inputs = []
    for _rank in range(world_size):
        shard = torch.randn((mat_m_local_size, MAT_K), dtype=torch.float32) * 0.1
        rank_inputs.append(shard.to(torch.float16))

    weight = (torch.randn((MAT_K, MAT_N), dtype=torch.float32) * 0.1).to(torch.float16)
    return torch.stack(rank_inputs), weight


def expected_outputs(inputs: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    world_size = inputs.shape[0]
    gathered = inputs.reshape(world_size * mat_m_local(world_size), MAT_K).to(torch.float32)
    expected = torch.matmul(gathered, weight.to(torch.float32))
    return expected.unsqueeze(0).expand(world_size, -1, -1).contiguous()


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
    parser = argparse.ArgumentParser(description="Run an N-rank chunked TPUT allgather + GEMM example.")
    parser.add_argument(
        "-p",
        "--platform",
        type=str,
        default="a2a3",
        choices=["a2a3", "a2a3sim", "a5", "a5sim"],
    )
    parser.add_argument(
        "-d",
        "--device",
        type=str,
        default="0,1",
        help="comma-separated device IDs; rank count is inferred from the list length",
    )
    parser.add_argument("--compile-only", action="store_true", default=False)
    parser.add_argument(
        "--m-tile",
        type=int,
        choices=(128, 256),
        help="Rows per GEMM output tile and communication signal (256 on two A5 devices, otherwise 128)",
    )
    parser.add_argument(
        "--comm-chunk-rows",
        type=int,
        default=COMM_CHUNK_ROWS,
        help="Full-width rows in each of the two communication UB staging buffers",
    )
    parser.add_argument(
        "--comm-cores",
        type=int,
        default=4,
        help="SPMD cores for comm_local_shard",
    )
    parser.add_argument(
        "--gemm-cores",
        type=int,
        help="SPMD cores for gemm_from_gathered (28 on two A5 devices, otherwise 8)",
    )
    parser.add_argument("--enable-chip-swimlane", action="store_true", default=False)
    parser.add_argument("--benchmark", action="store_true", default=False)
    parser.add_argument(
        "--benchmark-rounds",
        type=int,
        default=20,
        help="measured benchmark rounds (warmup excluded)",
    )
    parser.add_argument(
        "--benchmark-warmup",
        type=int,
        default=5,
        help="warmup launches discarded before benchmark measurement",
    )
    args = parser.parse_args()

    device_ids = [int(device) for device in args.device.split(",") if device]
    world_size = len(device_ids)
    if world_size < 2:
        parser.error(f"need at least 2 devices for this example, got {device_ids}")
    a5_pair = args.platform == "a5" and world_size == 2
    if args.m_tile is None:
        args.m_tile = 256 if a5_pair else M_TILE
    if args.gemm_cores is None:
        args.gemm_cores = 28 if a5_pair else 8
    if args.comm_cores <= 0:
        parser.error(f"--comm-cores must be > 0, got {args.comm_cores}")
    if args.comm_chunk_rows <= 0:
        parser.error(f"--comm-chunk-rows must be > 0, got {args.comm_chunk_rows}")
    if args.gemm_cores <= 0:
        parser.error(f"--gemm-cores must be > 0, got {args.gemm_cores}")
    if args.benchmark_rounds <= 0:
        parser.error(f"--benchmark-rounds must be > 0, got {args.benchmark_rounds}")
    if args.benchmark_warmup < 0:
        parser.error(f"--benchmark-warmup must be >= 0, got {args.benchmark_warmup}")

    m_tiles = mat_m_local(world_size, args.m_tile) // args.m_tile
    if args.comm_cores > m_tiles:
        print(
            f"warning: --comm-cores={args.comm_cores} > M_TILES={m_tiles}; "
            "extra comm cores will be idle",
        )
    gemm_tasks = m_tiles * N_TILES
    if args.gemm_cores > gemm_tasks:
        print(
            f"warning: --gemm-cores={args.gemm_cores} > gemm_tasks={gemm_tasks}; "
            "extra gemm cores will be idle",
        )

    program = make_program(
        world_size,
        args.comm_cores,
        args.gemm_cores,
        m_tile=args.m_tile,
        comm_chunk_rows=args.comm_chunk_rows,
    )
    compiled = ir.compile(
        program,
        platform=args.platform,
        distributed_config=DistributedConfig(
            device_ids=device_ids,
            num_sub_workers=0,
        ),
    )

    if args.compile_only:
        return 0

    inputs, weight = build_inputs(world_size)
    outputs = torch.zeros((world_size, MAT_M, MAT_N), dtype=torch.float16)
    if args.benchmark:
        inputs.share_memory_()
        weight.share_memory_()
        outputs.share_memory_()
    run_config = RunConfig(
        platform=args.platform,
        enable_chip_swimlane=args.enable_chip_swimlane,
    )
    compiled(inputs, weight, outputs, config=run_config)

    expected = expected_outputs(inputs, weight).to(torch.float16)
    max_diff = (outputs - expected).abs().max().item()
    passed = torch.allclose(outputs, expected, rtol=1e-2, atol=1e-2)

    print(f"max diff vs torch reference: {max_diff:.6f}")

    if not passed:
        print("chunked TPUT allgather GEMM mismatch")
        return 1

    print("chunked TPUT allgather GEMM passed")

    if args.benchmark:
        outputs.zero_()
        try:
            stats = runtime_benchmark(
                compiled,
                (inputs, weight, outputs),
                rounds=args.benchmark_rounds,
                warmup=args.benchmark_warmup,
                config=run_config,
                persistent=True,
                reset_persistent_windows=True,
            )
        except RuntimeError as exc:
            print(f"benchmark unavailable: {exc}")
            return 1

        print(
            f"benchmark rounds={stats.rounds} warmup={stats.warmup} "
            f"tile={args.m_tile}x{N_TILE} gemm_cores={args.gemm_cores} "
            f"comm_cores={args.comm_cores} comm_chunk_rows={args.comm_chunk_rows}"
        )

        device_us = task_timing_slot_per_round_us(stats, 0)
        print(
            f"benchmark allgather_gemm_device_us "
            f"(task_slot_0): {summarize_us(device_us)}"
        )

        host_round_us = stats.per_round("host")
        if host_round_us:
            print(f"benchmark host_round_us: {summarize_us(host_round_us)}")

        union_round_us = stats.per_round("union")
        if union_round_us:
            print(f"benchmark union_round_us: {summarize_us(union_round_us)}")

        if not device_us:
            print(
                "benchmark note: task timing span is unavailable; on *sim platforms or non-STRACE runtimes, "
                "fall back to host/union timing"
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
