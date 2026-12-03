#!/usr/bin/env python3
"""N-rank tile-overlapped L3 GEMM + reduce-scatter example.

This follows the overall host/orchestration shape of ``mm_allreduce.py``,
which itself matches the semantics of ``pto-isa/kernels/manual/a2a3/gemm_ar``:

1. Each rank owns a private ``A_i`` input matrix.
2. All ranks share the same ``B`` weight matrix.
3. Each rank computes a full local GEMM ``C_i = A_i x B``.

Where ``mm_allreduce.py`` runs an owner-based reduce-scatter followed by an
all-gather/broadcast so every rank ends up with the full ``sum_i (A_i x B)``,
this kernel stops after the reduce-scatter half: each rank owns one
contiguous block of ``M`` rows (``rank r`` owns rows
``[r*MAT_M_LOCAL, (r+1)*MAT_M_LOCAL)``) and ends up with only
``sum_i (A_i x B)[r*MAT_M_LOCAL:(r+1)*MAT_M_LOCAL, :]`` -- matching the row
partitioning of ``torch.distributed.reduce_scatter_tensor`` /
``torch_npu.npu_mm_reduce_scatter_base``.

The AIC GEMM kernel signals each partial output tile. The communication
kernel waits for adjacent N tiles in a group, then atomically accumulates
the group in the owning rank's local shard. The owner copies the reduced
group into its local output after all ranks have contributed.
"""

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
K_TILES = MAT_K // K_TILE
N_TILES = MAT_N // N_TILE

# Tiles per communication step. The GEMM signals one [M_TILE, N_TILE] tile at
# a time, but a tile's rows are only N_TILE*2 = 512 contiguous bytes, which is
# far too small a descriptor for the RDMA engine to reach link speed. Sending
# GROUP_TILES tiles that are adjacent in N as one transfer widens each row
# segment to GROUP_TILES*N_TILE*2 bytes; the cost is that a group cannot start
# moving until all of its tiles are computed.
COMM_GROUP_TILES = 1
# Target size of one RDMA staging chunk (two are kept in flight).
COMM_CHUNK_BYTES = 32 * 1024

# Row-major zigzag (boustrophedon) tile swizzle, ported from pto-isa's gemm_ar
# reference kernel (SwizzleTileIndex in gemm_compute_kernel.cpp): sweep all N
# tiles of one M row, reversing direction every other row, so the A tile for
# that row stays resident in L1/L2 across the whole N sweep.
ENABLE_TILE_SWIZZLE = True

# Each communication core sends its contribution for a group, then waits for
# that group's full reduction before copying it to the owner's output RS_LAG
# iterations later. The intervening sends give peer contributions time to arrive.
RS_LAG = 3
if RS_LAG < 0:
    raise ValueError(f"RS_LAG ({RS_LAG}) must be >= 0")

if MAT_K % K_TILE != 0:
    raise ValueError(f"MAT_K={MAT_K} must be divisible by K_TILE={K_TILE}")
if MAT_N % N_TILE != 0:
    raise ValueError(f"MAT_N={MAT_N} must be divisible by N_TILE={N_TILE}")


def tile_counts(m_tile: int = M_TILE) -> tuple[int, int]:
    """(M_TILES, TOTAL_TILES) for an output tile height of ``m_tile`` rows."""
    if m_tile <= 0 or MAT_M % m_tile != 0:
        raise ValueError(f"M_TILE must be positive and divide MAT_M={MAT_M}, got {m_tile}")
    m_tiles = MAT_M // m_tile
    return m_tiles, m_tiles * N_TILES


def default_chunk_rows(m_tile: int, group_tiles: int) -> int:
    """Rows per RDMA staging chunk, sized so one chunk is about 32 KiB."""
    rows = COMM_CHUNK_BYTES // (group_tiles * N_TILE * 2)
    return max(1, min(m_tile, rows))


def make_program(
    world_size: int,
    comm_cores: int,
    gemm_cores: int,
    *,
    m_tile: int = M_TILE,
    comm_group_tiles: int = COMM_GROUP_TILES,
    comm_chunk_rows: int | None = None,
):
    M_TILE = m_tile
    GROUP_TILES = comm_group_tiles
    if GROUP_TILES <= 0 or N_TILES % GROUP_TILES != 0:
        raise ValueError(f"GROUP_TILES must be positive and divide N_TILES={N_TILES}, got {GROUP_TILES}")
    M_TILES, TOTAL_TILES = tile_counts(m_tile)
    CHUNK_ROWS = default_chunk_rows(m_tile, GROUP_TILES) if comm_chunk_rows is None else comm_chunk_rows
    TOTAL_GROUPS = TOTAL_TILES // GROUP_TILES
    # Precomputed: arithmetic inside a traced body becomes IR, and put's
    # chunk_cols has to be a plain Python int.
    GROUP_COLS = GROUP_TILES * N_TILE

    if MAT_M % world_size != 0:
        raise ValueError(f"MAT_M={MAT_M} must be divisible by world_size={world_size}")
    MAT_M_LOCAL = MAT_M // world_size
    if M_TILES % world_size != 0:
        raise ValueError(f"M_TILES={M_TILES} must be divisible by world_size={world_size}")
    M_TILES_LOCAL = M_TILES // world_size

    @pl.program
    class L3GemmReduceScatter:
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

        @pl.function(type=pl.FunctionType.AIC)
        def gemm_tiles(
            self,
            local_a: pl.Tensor[[MAT_M, MAT_K], pl.FP16],
            weight: pl.Tensor[[MAT_K, MAT_N], pl.FP16],
            gemm_output: pl.InOut[pld.DistributedTensor[[MAT_M, MAT_N], pl.FP16]],
            compute_done: pl.InOut[pld.DistributedTensor[[TOTAL_TILES, 1], pl.INT32]],
        ) -> pld.DistributedTensor[[MAT_M, MAT_N], pl.FP16]:
            ctx = pld.get_comm_ctx(compute_done)
            my_rank = pld.rank(ctx)
            block_idx = pl.tile.get_block_idx()
            block_num = pl.tile.get_block_num()

            l0_tiles = K_TILE // L0_K_TILE

            # Prime the accumulator handoff and both ping-pong slots.
            pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.M, 1)
            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 0)
            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 1)
            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0)
            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1)

            # Contiguous block partitioning, ported from pto-isa's gemm_ar
            # (GEMM_AR_BLOCK_START_TILE / GEMM_AR_BLOCK_TILE_COUNT in
            # gemm_ar_config.h): each core gets one contiguous slice of the
            # linear tile order instead of a round-robin stride, so consecutive
            # tiles processed by the SAME core share the same M row (see the
            # swizzle below) and reuse A in L1/L2. The remainder tile count is
            # spread across the first `remainder` blocks so every block gets
            # either floor(TOTAL_TILES/block_num) or one more.
            base_tile_count = TOTAL_TILES // block_num
            remainder = TOTAL_TILES % block_num
            if block_idx < remainder:
                my_tile_count = base_tile_count + 1
                my_start_tile = block_idx * (base_tile_count + 1)
            else:
                my_tile_count = base_tile_count
                my_start_tile = remainder * (base_tile_count + 1) + (block_idx - remainder) * base_tile_count

            for local_idx in pl.range(0, my_tile_count):
                task_idx = my_start_tile + local_idx
                if ENABLE_TILE_SWIZZLE:
                    # Row-major zigzag (boustrophedon), ported from gemm_ar's
                    # SwizzleTileIndex: sweep all N tiles of one M row
                    # left-to-right, then right-to-left on the next row, so the
                    # A tile for that row stays resident across the whole N
                    # sweep and the row-boundary tile is reused instead of
                    # restarting at n=0.
                    mb = task_idx // N_TILES
                    local_n = task_idx % N_TILES
                    odd_row = (mb % 2) == 1
                    if odd_row:
                        nb = N_TILES - 1 - local_n
                    else:
                        nb = local_n
                else:
                    mb = task_idx // N_TILES
                    nb = task_idx % N_TILES
                m0 = mb * M_TILE
                n0 = nb * N_TILE
                acc = pl.create_tile([M_TILE, N_TILE], dtype=pl.FP32, target_memory=pl.Mem.Acc)

                pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.M, 1)

                mat_slot = 1
                for kb in pl.range(0, K_TILES):
                    mat_slot = (mat_slot + 1) % 2
                    k0 = kb * K_TILE

                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, mat_slot)

                    a_mat: pl.Tile[[M_TILE, K_TILE], pl.FP16, pl.MemRef("a_mat_pool", slots=2)[mat_slot], pl.Mem.Mat] = pl.load(
                        local_a,
                        [m0, k0],
                        [M_TILE, K_TILE],
                        target_memory=pl.MemorySpace.Mat,
                    )
                    b_mat: pl.Tile[[K_TILE, N_TILE], pl.FP16, pl.MemRef("b_mat_pool", slots=2)[mat_slot], pl.Mem.Mat] = pl.load(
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

                        a_left: pl.Tile[[M_TILE, L0_K_TILE], pl.FP16, pl.MemRef("a_left_pool", slots=2)[l0_slot], pl.Mem.Left] = pl.tile.extract(
                            a_mat,
                            0,
                            ko,
                            [M_TILE, L0_K_TILE],
                            target_memory=pl.Mem.Left,
                        )
                        b_right: pl.Tile[[L0_K_TILE, N_TILE], pl.FP16, pl.MemRef("b_right_pool", slots=2)[l0_slot], pl.Mem.Right] = pl.tile.extract(
                            b_mat,
                            ko,
                            0,
                            [L0_K_TILE, N_TILE],
                            target_memory=pl.Mem.Right,
                        )
                        pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, l0_slot)
                        pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, l0_slot)

                        if kb == 0 and ko_idx == 0:
                            acc = pl.matmul(a_left, b_right)
                        else:
                            acc = pl.matmul_acc(acc, a_left, b_right)
                        pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, l0_slot)

                    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, mat_slot)

                pl.system.set_flag(pl.PipeType.M, pl.PipeType.FIX, 0)
                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.FIX, 0)
                # acc is FP32 (Acc/L0C) but gemm_output is FP16: this store lowers
                # to the FixPipe TSTORE-with-cast path (Acc source, dtype
                # mismatch is only permitted for Acc-sourced stores -- see
                # pto-isa TStore.hpp's CheckStaticAcc/GetCastPreQuantModeGm), the
                # same hardware feature pto-isa's gemm_ar reference kernel uses
                # to cast L0C FP32 straight to FP16 on the GM write. This avoids
                # ever materializing gemm_output in FP32, so the comm kernel
                # below never needs its own fp32->fp16 cast step.
                gemm_output = pl.store(acc, [m0, n0], gemm_output)
                # Drain the FIX writeback before the scalar pipe publishes the tile.
                pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.S, 7)
                pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.S, 7)
                pld.system.notify(
                    target=compute_done,
                    peer=my_rank,
                    offsets=[task_idx, 0],
                    value=1,
                    op=pld.NotifyOp.AtomicAdd,
                )
                pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.M, 1)

            pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.M, 1)
            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 0)
            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 1)
            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0)
            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1)

            return gemm_output

        @pl.function(type=pl.FunctionType.InCore)
        def reduce_scatter(
            self,
            gemm_output: pl.InOut[pld.DistributedTensor[[MAT_M, MAT_N], pl.FP16]],
            reduced_output: pl.InOut[pld.DistributedTensor[[MAT_M_LOCAL, MAT_N], pl.FP16]],
            compute_done: pl.InOut[pld.DistributedTensor[[TOTAL_TILES, 1], pl.INT32]],
            reduce_done: pl.InOut[pld.DistributedTensor[[TOTAL_TILES, 1], pl.INT32]],
            out: pl.Out[pl.Tensor[[MAT_M_LOCAL, MAT_N], pl.FP16]],
        ) -> pl.Tensor[[MAT_M_LOCAL, MAT_N], pl.FP16]:
            ctx = pld.get_comm_ctx(reduced_output)
            my_rank = pld.rank(ctx)
            nranks = pld.nranks(ctx)
            block_idx = pl.tile.get_block_idx()
            block_num = pl.tile.get_block_num()

            # Give each communication core a contiguous slice of group indices.
            # A group uses its first task index for reduction signals and all
            # its task indices for GEMM readiness.
            #
            # One comm step covers GROUP_TILES tiles that are adjacent in N
            # (never crossing an M row, since GROUP_TILES divides N_TILES), so
            # the remote send below is one transfer whose rows are
            # GROUP_TILES*N_TILE elements of contiguous memory. With
            # GROUP_TILES=1 each row segment is only N_TILE*2 = 512 bytes and
            # the link runs at roughly half its achievable rate; widening the
            # segment is what makes the RDMA engine's descriptors large enough
            # to saturate it, at the cost of waiting for GROUP_TILES GEMM
            # tiles instead of one before anything can be sent.
            base_group_count = TOTAL_GROUPS // block_num
            remainder = TOTAL_GROUPS % block_num
            if block_idx < remainder:
                my_group_count = base_group_count + 1
                my_start_group = block_idx * (base_group_count + 1)
            else:
                my_group_count = base_group_count
                my_start_group = remainder * (base_group_count + 1) + (block_idx - remainder) * base_group_count

            # Send/finalize staggered by RS_LAG groups in a single loop (see the
            # module-level comment on RS_LAG): iteration i sends this rank's
            # contribution for local group i (no wait) and, once i >= RS_LAG,
            # also finalizes local group (i - RS_LAG) (the wait + copy into
            # `out`, only when this rank owns that group). Both group indices
            # need their own mb/nb/owner/m0/n0 -- they name different groups
            # whenever RS_LAG > 0.
            for local_idx in pl.range(0, my_group_count + RS_LAG):
                if local_idx < my_group_count:
                    rs_group_idx = my_start_group + local_idx
                    rs_task_idx = rs_group_idx * GROUP_TILES
                    rs_mb = rs_task_idx // N_TILES
                    rs_local_n = rs_task_idx % N_TILES
                    if ENABLE_TILE_SWIZZLE:
                        # Row-major zigzag -- see the matching comment in
                        # gemm_tiles. A group's GROUP_TILES consecutive task
                        # indices stay adjacent in N under the zigzag; on an
                        # odd row they are simply mirrored, so the group starts
                        # GROUP_TILES tiles before the mirrored first index.
                        rs_odd_row = (rs_mb % 2) == 1
                        if rs_odd_row:
                            rs_nb = N_TILES - GROUP_TILES - rs_local_n
                        else:
                            rs_nb = rs_local_n
                    else:
                        rs_nb = rs_local_n
                    rs_m0 = rs_mb * M_TILE
                    rs_n0 = rs_nb * N_TILE
                    # Contiguous-block ownership (rank r owns M rows
                    # [r*MAT_M_LOCAL, (r+1)*MAT_M_LOCAL)), matching the row
                    # chunks torch.distributed.reduce_scatter_tensor /
                    # torch_npu.npu_mm_reduce_scatter_base produce -- unlike
                    # mm_allreduce.py's round-robin `task_idx % nranks`
                    # ownership, which is fine there because it is always
                    # followed by a broadcast that reconstructs the full
                    # matrix on every rank.
                    rs_owner = rs_mb // M_TILES_LOCAL
                    rs_local_m0 = rs_m0 - rs_owner * MAT_M_LOCAL

                    # Every tile of the group has to be in gemm_output before
                    # the group can move, so wait on each of its signal cells.
                    for rs_tile in pl.range(0, GROUP_TILES):
                        pld.system.wait(
                            signal=compute_done,
                            offsets=[rs_task_idx + rs_tile, 0],
                            expected=1,
                            cmp=pld.WaitCmp.Ge,
                        )

                    if my_rank == rs_owner:
                        # the local atomic-add below just needs an
                        # on-chip tile. No wait here, the finalize
                        # side (RS_LAG iterations later) does the wait.
                        # A whole group does not fit in UB, so the local path
                        # stays tile-by-tile -- it never touches the link.
                        for rs_tile in pl.range(0, GROUP_TILES):
                            rs_tile_n0 = rs_n0 + rs_tile * N_TILE
                            local_tile_fp16 = pl.load(
                                gemm_output,
                                [rs_m0, rs_tile_n0],
                                [M_TILE, N_TILE],
                            )
                            reduced_output = pl.store(
                                local_tile_fp16,
                                [rs_local_m0, rs_tile_n0],
                                reduced_output,
                                atomic=pl.AtomicType.Add,
                            )
                    else:
                        # Non-owner path is a pure RDMA transfer straight out of
                        # gemm_output (this core's own already-FP16 group at
                        # [rs_m0, rs_n0]) to the remote owner's reduced_output --
                        # no on-chip load or per-core staging copy needed, since
                        # pld.tensor.put's src can address any window
                        # buffer/offset directly.
                        pld.tensor.put(
                            dst=reduced_output,
                            peer=rs_owner,
                            src=gemm_output,
                            dst_offsets=[rs_local_m0, rs_n0],
                            src_offsets=[rs_m0, rs_n0],
                            shape=[M_TILE, GROUP_COLS],
                            atomic=pld.AtomicType.Add,
                            chunk_rows=CHUNK_ROWS,
                            chunk_cols=GROUP_COLS,
                            pipeline=True,
                        )
                        pld.system.notify(
                            target=reduce_done,
                            peer=rs_owner,
                            offsets=[rs_task_idx, 0],
                            value=1,
                            op=pld.NotifyOp.AtomicAdd,
                        )

                if local_idx >= RS_LAG:
                    fin_group_idx = my_start_group + (local_idx - RS_LAG)
                    fin_task_idx = fin_group_idx * GROUP_TILES
                    fin_mb = fin_task_idx // N_TILES
                    fin_local_n = fin_task_idx % N_TILES
                    if ENABLE_TILE_SWIZZLE:
                        fin_odd_row = (fin_mb % 2) == 1
                        if fin_odd_row:
                            fin_nb = N_TILES - GROUP_TILES - fin_local_n
                        else:
                            fin_nb = fin_local_n
                    else:
                        fin_nb = fin_local_n
                    fin_n0 = fin_nb * N_TILE
                    fin_owner = fin_mb // M_TILES_LOCAL

                    # Only this tile's owner rank has anything to finalize;
                    # other ranks never receive this tile's reduced result
                    # (there is no broadcast step in reduce-scatter).
                    if my_rank == fin_owner:
                        fin_local_m0 = fin_mb * M_TILE - fin_owner * MAT_M_LOCAL

                        pld.system.wait(
                            signal=reduce_done,
                            offsets=[fin_task_idx, 0],
                            expected=nranks - 1,
                            cmp=pld.WaitCmp.Ge,
                        )

                        for fin_tile in pl.range(0, GROUP_TILES):
                            fin_tile_n0 = fin_n0 + fin_tile * N_TILE
                            tile = pl.load(
                                reduced_output,
                                [fin_local_m0, fin_tile_n0],
                                [M_TILE, N_TILE],
                            )
                            out = pl.store(tile, [fin_local_m0, fin_tile_n0], out)

            return out

        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_orch(
            self,
            local_a: pl.Tensor[[MAT_M, MAT_K], pl.FP16],
            weight: pl.Tensor[[MAT_K, MAT_N], pl.FP16],
            out: pl.Out[pl.Tensor[[MAT_M_LOCAL, MAT_N], pl.FP16]],
            gemm_output: pl.InOut[pld.DistributedTensor[[MAT_M, MAT_N], pl.FP16]],
            reduced_output: pl.InOut[pld.DistributedTensor[[MAT_M_LOCAL, MAT_N], pl.FP16]],
            compute_done: pl.InOut[pld.DistributedTensor[[TOTAL_TILES, 1], pl.INT32]],
            reduce_done: pl.InOut[pld.DistributedTensor[[TOTAL_TILES, 1], pl.INT32]],
            barrier_signal: pl.InOut[pld.DistributedTensor[[world_size, 1], pl.INT32]]
        ) -> pl.Tensor[[MAT_M_LOCAL, MAT_N], pl.FP16]:
            with pl.manual_scope():
                barrier_signal, bar_tid = pl.submit(
                    self.all_rank_barrier,
                    barrier_signal,
                )
                _gemm_output, _ = pl.spmd_submit(
                    self.gemm_tiles,
                    local_a,
                    weight,
                    gemm_output,
                    compute_done,
                    core_num=gemm_cores,
                    timing_slot=0,
                    deps=[bar_tid],
                )
                out, _ = pl.spmd_submit(
                    self.reduce_scatter,
                    gemm_output,
                    reduced_output,
                    compute_done,
                    reduce_done,
                    out,
                    core_num=comm_cores,
                    timing_slot=0,
                    deps=[bar_tid],
                )

            return out

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(
            self,
            inputs: pl.Tensor[[world_size, MAT_M, MAT_K], pl.FP16],
            weight: pl.Tensor[[MAT_K, MAT_N], pl.FP16],
            outputs: pl.Out[pl.Tensor[[world_size, MAT_M_LOCAL, MAT_N], pl.FP16]],
        ) -> pl.Tensor[[world_size, MAT_M_LOCAL, MAT_N], pl.FP16]:
            gemm_output_buf = pld.alloc_window_buffer([MAT_M, MAT_N], dtype=pl.FP16)
            reduced_output_buf = pld.alloc_window_buffer([MAT_M_LOCAL, MAT_N], dtype=pl.FP16)
            compute_done_buf = pld.alloc_window_buffer([TOTAL_TILES, 1], dtype=pl.INT32)
            reduce_done_buf = pld.alloc_window_buffer([TOTAL_TILES, 1], dtype=pl.INT32)
            barrier_signal_buf = pld.alloc_window_buffer([world_size, 1], dtype=pl.INT32)

            for rank in pl.range(pld.world_size()):
                gemm_output = pld.window(gemm_output_buf, [MAT_M, MAT_N], dtype=pl.FP16)
                reduced_output = pld.window(reduced_output_buf, [MAT_M_LOCAL, MAT_N], dtype=pl.FP16)
                compute_done = pld.window(compute_done_buf, [TOTAL_TILES, 1], dtype=pl.INT32)
                reduce_done = pld.window(reduce_done_buf, [TOTAL_TILES, 1], dtype=pl.INT32)
                barrier_signal = pld.window(barrier_signal_buf, [world_size, 1], dtype=pl.INT32)
                self.chip_orch(
                    inputs[rank],
                    weight,
                    outputs[rank],
                    gemm_output,
                    reduced_output,
                    compute_done,
                    reduce_done,
                    barrier_signal,
                    device=rank,
                )

            return outputs

    return L3GemmReduceScatter


def build_inputs(world_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(0)

    rank_inputs = []
    for _rank in range(world_size):
        local_a = torch.rand((MAT_M, MAT_K), dtype=torch.float32) * 0.1
        rank_inputs.append(local_a.to(torch.float16))

    weight = (torch.rand((MAT_K, MAT_N), dtype=torch.float32) * 0.1).to(torch.float16)
    return torch.stack(rank_inputs), weight


def expected_outputs(inputs: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    world_size = inputs.shape[0]
    mat_m_local = MAT_M // world_size
    partials = torch.matmul(inputs.to(torch.float32), weight.to(torch.float32))
    reduced = partials.sum(dim=0)
    return reduced.reshape(world_size, mat_m_local, MAT_N).contiguous()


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
    parser = argparse.ArgumentParser(description="Run an N-rank tile-overlapped L3 GEMM + reduce-scatter example.")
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
        help="Rows per GEMM output tile and per comm signal (256 on two A5 devices, otherwise 128)",
    )
    parser.add_argument(
        "--comm-group-tiles",
        type=int,
        help="N-adjacent GEMM tiles sent as one transfer (8 on two A5 devices, otherwise 1)",
    )
    parser.add_argument(
        "--comm-chunk-rows",
        type=int,
        help="Rows per RDMA staging chunk in the comm kernel (default: ~32 KiB per chunk)",
    )
    parser.add_argument(
        "--comm-cores",
        type=int,
        default=4,
        help="SPMD cores for the tile-level reduce-scatter kernel",
    )
    parser.add_argument(
        "--gemm-cores",
        type=int,
        help="SPMD cores for the local GEMM tile kernel (24 on two A5 devices, otherwise 8)",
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
        args.gemm_cores = 24 if a5_pair else 8
    if args.comm_group_tiles is None:
        args.comm_group_tiles = 8 if a5_pair else COMM_GROUP_TILES
    if args.comm_cores <= 0:
        parser.error(f"--comm-cores must be > 0, got {args.comm_cores}")
    if args.gemm_cores <= 0:
        parser.error(f"--gemm-cores must be > 0, got {args.gemm_cores}")
    if args.comm_group_tiles <= 0 or N_TILES % args.comm_group_tiles != 0:
        parser.error(
            f"--comm-group-tiles must be > 0 and divide N_TILES={N_TILES}, got {args.comm_group_tiles}"
        )
    if args.comm_chunk_rows is None:
        args.comm_chunk_rows = default_chunk_rows(args.m_tile, args.comm_group_tiles)
    if args.comm_chunk_rows <= 0 or args.m_tile % args.comm_chunk_rows != 0:
        parser.error(
            f"--comm-chunk-rows must be > 0 and divide --m-tile={args.m_tile}, got {args.comm_chunk_rows}"
        )
    if args.benchmark_rounds <= 0:
        parser.error(f"--benchmark-rounds must be > 0, got {args.benchmark_rounds}")
    if args.benchmark_warmup < 0:
        parser.error(f"--benchmark-warmup must be >= 0, got {args.benchmark_warmup}")
    if MAT_M % world_size != 0:
        parser.error(f"MAT_M={MAT_M} must be divisible by world_size={world_size}")
    m_tiles, total_tiles = tile_counts(args.m_tile)
    if m_tiles % world_size != 0:
        parser.error(f"M_TILES={m_tiles} must be divisible by world_size={world_size}")

    total_groups = total_tiles // args.comm_group_tiles
    if args.comm_cores > total_groups:
        print(
            f"warning: --comm-cores={args.comm_cores} > TOTAL_GROUPS={total_groups}; "
            "extra comm cores will be idle",
        )
    if args.gemm_cores > total_tiles:
        print(
            f"warning: --gemm-cores={args.gemm_cores} > TOTAL_TILES={total_tiles}; "
            "extra gemm cores will be idle",
        )

    program = make_program(
        world_size,
        args.comm_cores,
        args.gemm_cores,
        m_tile=args.m_tile,
        comm_group_tiles=args.comm_group_tiles,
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

    mat_m_local = MAT_M // world_size
    inputs, weight = build_inputs(world_size)
    outputs = torch.zeros((world_size, mat_m_local, MAT_N), dtype=torch.float16)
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
        print("tile-overlapped L3 GEMM reduce-scatter mismatch")
        return 1

    print("tile-overlapped L3 GEMM reduce-scatter passed")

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

        print(
            f"benchmark rounds={stats.rounds} warmup={stats.warmup} "
            f"tile={args.m_tile}x{N_TILE} gemm_cores={args.gemm_cores} "
            f"comm_cores={args.comm_cores} comm_group_tiles={args.comm_group_tiles} "
            f"comm_chunk_rows={args.comm_chunk_rows}"
        )

        device_us = task_timing_slot_per_round_us(stats, 0)
        print(f"benchmark measured_device_us (task_slot_0): {summarize_us(device_us)}")

        host_round_us = stats.per_round("host")
        if host_round_us:
            print(f"benchmark host_round_us: {summarize_us(host_round_us)}")

        union_round_us = stats.per_round("union")
        if union_round_us:
            print(f"benchmark union_round_us: {summarize_us(union_round_us)}")

        if not device_us:
            print("benchmark note: task timing span is unavailable; fall back to host/union timing")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
