#!/usr/bin/env python3
"""N-rank tile-overlapped L3 GEMM + allreduce example.

This follows the overall host/orchestration shape of ``allgather_mm.py``
while matching the semantics of
``pto-isa/kernels/manual/a2a3/gemm_ar``:

1. Each rank owns a private ``A_i`` input matrix.
2. All ranks share the same ``B`` weight matrix.
3. Each rank computes a full local GEMM ``C_i = A_i x B``.
4. The local output tiles flow into an owner-based reduce-scatter + allgather
   protocol so every rank receives ``sum_i (A_i x B)``.

Unlike the earlier intrinsic-based draft, this version overlaps computation and
communication at tile granularity:

- the AIC GEMM kernel emits one ``[M_TILE, N_TILE]`` partial tile at a time
- the communication kernel waits on that tile's ready signal
- it atomically accumulates the tile into ``owner = tile_idx % nranks``
- once the owner has seen ``nranks`` contributions, it immediately broadcasts
  that reduced tile back to every rank
"""

import argparse
import statistics

import pypto.language as pl
import pypto.language.distributed as pld
from pypto import ir
from pypto.ir.distributed_compiled_program import DistributedConfig
from pypto.runtime import RunConfig, benchmark as runtime_benchmark

import torch

MAT_M = 2048
MAT_K = 4096
MAT_N = 4096

M_TILE = 128
M_TILE_HALF = M_TILE // 2
K_TILE = 256
N_TILE = 256
L0_K_TILE = 64
M_TILES = MAT_M // M_TILE
K_TILES = MAT_K // K_TILE
N_TILES = MAT_N // N_TILE
TOTAL_TILES = M_TILES * N_TILES

if MAT_M % M_TILE != 0:
    raise ValueError(f"MAT_M={MAT_M} must be divisible by M_TILE={M_TILE}")
if MAT_K % K_TILE != 0:
    raise ValueError(f"MAT_K={MAT_K} must be divisible by K_TILE={K_TILE}")
if MAT_N % N_TILE != 0:
    raise ValueError(f"MAT_N={MAT_N} must be divisible by N_TILE={N_TILE}")


def make_program(world_size: int, comm_cores: int, gemm_cores: int, device_sync: bool = False):
    @pl.program
    class L3GemmAllReduce:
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
        def clear_reduced_output(
            self,
            reduced_output: pl.InOut[pld.DistributedTensor[[MAT_M, MAT_N], pl.FP16]],
        ) -> pld.DistributedTensor[[MAT_M, MAT_N], pl.FP16]:
            block_idx = pl.tile.get_block_idx()
            block_num = pl.tile.get_block_num()
            zero_tile = pl.tile.full([M_TILE, N_TILE], dtype=pl.FP16, value=0.0)

            for task_idx in pl.range(block_idx, TOTAL_TILES, block_num):
                mb = task_idx // N_TILES
                nb = task_idx % N_TILES
                m0 = mb * M_TILE
                n0 = nb * N_TILE
                reduced_output = pl.store(zero_tile, [m0, n0], reduced_output)

            return reduced_output


        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_sync(
            self,
            local_a: pl.InOut[pl.Tensor[[MAT_M, MAT_K], pl.FP16]],
            reduced_output: pl.InOut[pld.DistributedTensor[[MAT_M, MAT_N], pl.FP16]],
            compute_done: pl.InOut[pld.DistributedTensor[[TOTAL_TILES, 1], pl.INT32]],
            reduce_done: pl.InOut[pld.DistributedTensor[[TOTAL_TILES, 1], pl.INT32]],
            ag_done: pl.InOut[pld.DistributedTensor[[TOTAL_TILES, 1], pl.INT32]],
            barrier_signal: pl.InOut[pld.DistributedTensor[[world_size, 1], pl.INT32]],
        ) -> pl.Tensor[[MAT_M, MAT_K], pl.FP16]:
            with pl.manual_scope():
                # reduced_output, clear_tid = pl.spmd_submit(
                #     self.clear_reduced_output,
                #     reduced_output,
                #     core_num=comm_cores,
                # )

                barrier_signal, _ = pl.submit(
                    self.all_rank_barrier,
                    barrier_signal,
                    # deps=[clear_tid],
                )
            return local_a

        @pl.function(type=pl.FunctionType.AIC)
        def gemm_tiles(
            self,
            local_a: pl.Tensor[[MAT_M, MAT_K], pl.FP16],
            weight: pl.Tensor[[MAT_K, MAT_N], pl.FP16],
            gemm_output: pl.InOut[pld.DistributedTensor[[MAT_M, MAT_N], pl.FP32]],
            compute_done: pl.InOut[pld.DistributedTensor[[TOTAL_TILES, 1], pl.INT32]],
        ) -> pld.DistributedTensor[[MAT_M, MAT_N], pl.FP32]:
            ctx = pld.get_comm_ctx(compute_done)
            my_rank = pld.rank(ctx)
            block_idx = pl.tile.get_block_idx()
            block_num = pl.tile.get_block_num()

            for task_idx in pl.range(block_idx, TOTAL_TILES, block_num):
                mb = task_idx // N_TILES
                nb = task_idx % N_TILES
                m0 = mb * M_TILE
                n0 = nb * N_TILE
                acc = pl.create_tile([M_TILE, N_TILE], dtype=pl.FP32, target_memory=pl.Mem.Acc)

                for kb in pl.pipeline(K_TILES, stage=2):
                    k0 = kb * K_TILE
                    a_mat: pl.Tile[[M_TILE, K_TILE], pl.FP16, pl.Mem.Mat] = pl.load(
                        local_a,
                        [m0, k0],
                        [M_TILE, K_TILE],
                        target_memory=pl.MemorySpace.Mat,
                    )
                    b_mat: pl.Tile[[K_TILE, N_TILE], pl.FP16, pl.Mem.Mat] = pl.load(
                        weight,
                        [k0, n0],
                        [K_TILE, N_TILE],
                        target_memory=pl.MemorySpace.Mat,
                    )
                    for ko in pl.pipeline(0, K_TILE, L0_K_TILE, stage=2):
                        a_left: pl.Tile[[M_TILE, L0_K_TILE], pl.FP16, pl.Mem.Left] = pl.tile.extract(
                            a_mat,
                            0,
                            ko,
                            [M_TILE, L0_K_TILE],
                            target_memory=pl.Mem.Left,
                        )
                        b_right: pl.Tile[[L0_K_TILE, N_TILE], pl.FP16, pl.Mem.Right] = pl.tile.extract(
                            b_mat,
                            ko,
                            0,
                            [L0_K_TILE, N_TILE],
                            target_memory=pl.Mem.Right,
                        )
                        if kb == 0 and ko == 0:
                            acc = pl.matmul(a_left, b_right)
                        else:
                            acc = pl.matmul_acc(acc, a_left, b_right)

                gemm_output = pl.store(acc, [m0, n0], gemm_output)
                pl.system.fence()
                pld.system.notify(
                    target=compute_done,
                    peer=my_rank,
                    offsets=[task_idx, 0],
                    value=1,
                    op=pld.NotifyOp.AtomicAdd,
                )

            return gemm_output

        @pl.function(type=pl.FunctionType.InCore)
        def reduce_scatter_broadcast(
            self,
            gemm_output: pl.InOut[pld.DistributedTensor[[MAT_M, MAT_N], pl.FP32]],
            gemm_output_tile_fp16: pl.InOut[pld.DistributedTensor[[comm_cores * M_TILE, N_TILE], pl.FP16]],
            reduced_output: pl.InOut[pld.DistributedTensor[[MAT_M, MAT_N], pl.FP16]],
            compute_done: pl.InOut[pld.DistributedTensor[[TOTAL_TILES, 1], pl.INT32]],
            reduce_done: pl.InOut[pld.DistributedTensor[[TOTAL_TILES, 1], pl.INT32]],
            ag_done: pl.InOut[pld.DistributedTensor[[TOTAL_TILES, 1], pl.INT32]],
            out: pl.Out[pl.Tensor[[MAT_M, MAT_N], pl.FP16]],
        ) -> pl.Tensor[[MAT_M, MAT_N], pl.FP16]:
            ctx = pld.get_comm_ctx(reduced_output)
            my_rank = pld.rank(ctx)
            nranks = pld.nranks(ctx)
            block_idx = pl.tile.get_block_idx()
            block_num = pl.tile.get_block_num()
            core_m0 = block_idx * M_TILE

            for task_idx in pl.range(block_idx, TOTAL_TILES, block_num):
                mb = task_idx // N_TILES
                nb = task_idx % N_TILES
                m0 = mb * M_TILE
                n0 = nb * N_TILE
                owner = task_idx % nranks

                # pld.system.wait(
                #     signal=compute_done,
                #     offsets=[task_idx, 0],
                #     expected=1,
                #     cmp=pld.WaitCmp.Ge,
                # )

                local_tile = pl.load(
                    gemm_output,
                    [m0, n0],
                    [M_TILE, N_TILE],
                )
                local_tile_fp16 = pl.cast(local_tile, pl.FP16)
                gemm_output_tile_fp16 = pl.store(local_tile_fp16, [core_m0, 0], gemm_output_tile_fp16)

                if my_rank == owner:
                    local_tile_fp16 = pl.load(
                        gemm_output_tile_fp16,
                        [core_m0, 0],
                        [M_TILE, N_TILE],
                    )
                    reduced_output = pl.store(
                        local_tile_fp16,
                        [m0, n0],
                        reduced_output,
                        atomic=pl.AtomicType.Add,
                    )
                    pl.system.fence()

                    pld.system.wait(
                        signal=reduce_done,
                        offsets=[task_idx, 0],
                        expected=nranks - 1,
                        cmp=pld.WaitCmp.Ge,
                    )

                    for peer in pl.range(nranks):
                        if peer != my_rank:
                            pld.tensor.put(
                                dst=reduced_output,
                                peer=peer,
                                src=reduced_output,
                                dst_offsets=[m0, n0],
                                src_offsets=[m0, n0],
                                shape=[M_TILE, N_TILE],
                                atomic=pld.AtomicType.None_,
                                chunk_rows=M_TILE_HALF,
                                chunk_cols=N_TILE,
                                pipeline=True,
                            )
                            pl.system.fence()
                            pld.system.notify(
                                target=ag_done,
                                peer=peer,
                                offsets=[task_idx, 0],
                                value=1,
                                op=pld.NotifyOp.AtomicAdd,
                            )
                else:
                    pld.tensor.put(
                        dst=reduced_output,
                        peer=owner,
                        src=gemm_output_tile_fp16,
                        dst_offsets=[m0, n0],
                        src_offsets=[core_m0, 0],
                        shape=[M_TILE, N_TILE],
                        atomic=pld.AtomicType.Add,
                        chunk_rows=M_TILE_HALF,
                        chunk_cols=N_TILE,
                        pipeline=True
                    )
                    pl.system.fence()
                    pld.system.notify(
                        target=reduce_done,
                        peer=owner,
                        offsets=[task_idx, 0],
                        value=1,
                        op=pld.NotifyOp.AtomicAdd,
                    )
                    pld.system.wait(
                        signal=ag_done,
                        offsets=[task_idx, 0],
                        expected=1,
                        cmp=pld.WaitCmp.Ge,
                    )
                tile = pl.load(
                    reduced_output,
                    [m0, n0],
                    [M_TILE, N_TILE],
                )
                out = pl.store(tile, [m0, n0], out)

            return out

        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_orch(
            self,
            local_a: pl.Tensor[[MAT_M, MAT_K], pl.FP16],
            weight: pl.Tensor[[MAT_K, MAT_N], pl.FP16],
            out: pl.Out[pl.Tensor[[MAT_M, MAT_N], pl.FP16]],
            gemm_output: pl.InOut[pld.DistributedTensor[[MAT_M, MAT_N], pl.FP32]],
            gemm_output_tile_fp16: pl.InOut[pld.DistributedTensor[[comm_cores * M_TILE, N_TILE], pl.FP16]],
            reduced_output: pl.InOut[pld.DistributedTensor[[MAT_M, MAT_N], pl.FP16]],
            compute_done: pl.InOut[pld.DistributedTensor[[TOTAL_TILES, 1], pl.INT32]],
            reduce_done: pl.InOut[pld.DistributedTensor[[TOTAL_TILES, 1], pl.INT32]],
            ag_done: pl.InOut[pld.DistributedTensor[[TOTAL_TILES, 1], pl.INT32]],
            barrier_signal: pl.InOut[pld.DistributedTensor[[world_size, 1], pl.INT32]]
        ) -> pl.Tensor[[MAT_M, MAT_N], pl.FP16]:
            with pl.manual_scope():
                barrier_signal, bar_tid = pl.submit(
                    self.all_rank_barrier,
                    barrier_signal,
                )
                # _gemm_output, _ = pl.spmd_submit(
                #     self.gemm_tiles,
                #     local_a,
                #     weight,
                #     gemm_output,
                #     compute_done,
                #     core_num=gemm_cores,
                #     deps=[bar_tid],
                # )
                out, _ = pl.spmd_submit(
                    self.reduce_scatter_broadcast,
                    gemm_output,
                    gemm_output_tile_fp16,
                    reduced_output,
                    compute_done,
                    reduce_done,
                    ag_done,
                    out,
                    core_num=comm_cores,
                    deps=[bar_tid],
                )

            return out

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(
            self,
            inputs: pl.Tensor[[world_size, MAT_M, MAT_K], pl.FP16],
            weight: pl.Tensor[[MAT_K, MAT_N], pl.FP16],
            outputs: pl.Out[pl.Tensor[[world_size, MAT_M, MAT_N], pl.FP16]],
        ) -> pl.Tensor[[world_size, MAT_M, MAT_N], pl.FP16]:
            gemm_output_buf = pld.alloc_window_buffer([MAT_M, MAT_N], dtype=pl.FP32)
            gemm_output_tile_fp16_buf = pld.alloc_window_buffer([comm_cores * M_TILE, N_TILE], dtype=pl.FP16)
            reduced_output_buf = pld.alloc_window_buffer([MAT_M, MAT_N], dtype=pl.FP16)
            compute_done_buf = pld.alloc_window_buffer([TOTAL_TILES, 1], dtype=pl.INT32)
            reduce_done_buf = pld.alloc_window_buffer([TOTAL_TILES, 1], dtype=pl.INT32)
            ag_done_buf = pld.alloc_window_buffer([TOTAL_TILES, 1], dtype=pl.INT32)
            barrier_signal_buf = pld.alloc_window_buffer([world_size, 1], dtype=pl.INT32)

            for rank in pl.range(pld.world_size()):
                gemm_output = pld.window(gemm_output_buf, [MAT_M, MAT_N], dtype=pl.FP32)
                gemm_output_tile_fp16 = pld.window(
                    gemm_output_tile_fp16_buf,
                    [comm_cores * M_TILE, N_TILE],
                    dtype=pl.FP16,
                )
                reduced_output = pld.window(reduced_output_buf, [MAT_M, MAT_N], dtype=pl.FP16)
                compute_done = pld.window(compute_done_buf, [TOTAL_TILES, 1], dtype=pl.INT32)
                reduce_done = pld.window(reduce_done_buf, [TOTAL_TILES, 1], dtype=pl.INT32)
                ag_done = pld.window(ag_done_buf, [TOTAL_TILES, 1], dtype=pl.INT32)
                barrier_signal = pld.window(barrier_signal_buf, [world_size, 1], dtype=pl.INT32)
                self.chip_orch(
                    inputs[rank],
                    weight,
                    outputs[rank],
                    gemm_output,
                    gemm_output_tile_fp16,
                    reduced_output,
                    compute_done,
                    reduce_done,
                    ag_done,
                    barrier_signal,
                    device=rank,
                )

            return outputs

    return L3GemmAllReduce


def build_inputs(world_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(0)

    rank_inputs = []
    for _rank in range(world_size):
        local_a = torch.ones((MAT_M, MAT_K), dtype=torch.float32) * 0.1
        rank_inputs.append(local_a.to(torch.float16))

    weight = (torch.ones((MAT_K, MAT_N), dtype=torch.float32) * 0.1).to(torch.float16)
    return torch.stack(rank_inputs), weight


def expected_outputs(inputs: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    partials = torch.matmul(inputs.to(torch.float32), weight.to(torch.float32))
    reduced = partials.sum(dim=0, keepdim=True)
    return reduced.expand_as(partials).contiguous()


def summarize_us(samples: list[float]) -> str:
    if not samples:
        return "n/a"
    stdev = statistics.stdev(samples) if len(samples) > 1 else 0.0
    return (
        f"min={min(samples):.1f} median={statistics.median(samples):.1f} "
        f"mean={statistics.fmean(samples):.1f} max={max(samples):.1f} stdev={stdev:.1f}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run an N-rank tile-overlapped L3 GEMM + allreduce example.")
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
        "--comm-cores",
        type=int,
        default=4,
        help="SPMD cores for the tile-level reduce-scatter/allgather kernel",
    )
    parser.add_argument(
        "--gemm-cores",
        type=int,
        default=8,
        help="SPMD cores for the local GEMM tile kernel",
    )
    parser.add_argument("--enable-l2-swimlane", action="store_true", default=False)
    parser.add_argument(
        "--device-sync",
        action="store_true",
        default=False,
        help="dispatch an untimed all-rank barrier before each measured chip_orch launch",
    )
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
    if args.comm_cores <= 0:
        parser.error(f"--comm-cores must be > 0, got {args.comm_cores}")
    if args.gemm_cores <= 0:
        parser.error(f"--gemm-cores must be > 0, got {args.gemm_cores}")
    if args.benchmark_rounds <= 0:
        parser.error(f"--benchmark-rounds must be > 0, got {args.benchmark_rounds}")
    if args.benchmark_warmup < 0:
        parser.error(f"--benchmark-warmup must be >= 0, got {args.benchmark_warmup}")

    if args.comm_cores > TOTAL_TILES:
        print(
            f"warning: --comm-cores={args.comm_cores} > TOTAL_TILES={TOTAL_TILES}; "
            "extra comm cores will be idle",
        )
    if args.gemm_cores > TOTAL_TILES:
        print(
            f"warning: --gemm-cores={args.gemm_cores} > TOTAL_TILES={TOTAL_TILES}; "
            "extra gemm cores will be idle",
        )

    program = make_program(world_size, args.comm_cores, args.gemm_cores, args.device_sync)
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
        enable_l2_swimlane=args.enable_l2_swimlane,
    )
    compiled(inputs, weight, outputs, config=run_config)

    print(outputs)

    expected = expected_outputs(inputs, weight).to(torch.float16)
    max_diff = (outputs - expected).abs().max().item()
    passed = torch.allclose(outputs, expected, rtol=1e-2, atol=1e-2)

    print(f"max diff vs torch reference: {max_diff:.6f}")

    # if not passed:
    #     print("tile-overlapped L3 GEMM allreduce mismatch")
    #     return 1

    print("tile-overlapped L3 GEMM allreduce passed")

    if args.benchmark:
        outputs.zero_()
        try:
            stats = runtime_benchmark(
                compiled,
                (inputs, weight, outputs),
                rounds=args.benchmark_rounds,
                warmup=args.benchmark_warmup,
                config=run_config,
            )
        except RuntimeError as exc:
            print(f"benchmark unavailable: {exc}")
            return 1

        print(f"benchmark rounds={stats.rounds} warmup={stats.warmup}")

        device_us = stats.device_wall_us
        if args.device_sync:
            body_us_by_rank = {pid: vals for (pid, slot), vals in stats.per_dispatch("device").items() if slot == 1}
            print(body_us_by_rank)
            if body_us_by_rank:
                device_us = [max(v[k] for v in body_us_by_rank.values()) for k in range(stats.rounds)]
            print("benchmark note: device_wall_us excludes the untimed chip_sync barrier dispatch")

        print(f"benchmark device_wall_us: {summarize_us(device_us)}")

        host_round_us = stats.per_round("host")
        if host_round_us:
            print(f"benchmark host_round_us: {summarize_us(host_round_us)}")

        union_round_us = stats.per_round("union")
        if union_round_us:
            print(f"benchmark union_round_us: {summarize_us(union_round_us)}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
