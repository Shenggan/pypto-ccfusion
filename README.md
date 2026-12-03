# pypto-ccfusion

PyPTO kernels for fusing communication and computation on Ascend NPUs, plus
`torch_npu` baselines to benchmark against.

- [`torch-npu/`](torch-npu/) — benchmarks for `torch_npu`'s built-in fused
  communication+GEMM ops (`npu_all_gather_base_mm`, `npu_mm_all_reduce_base`,
  `npu_mm_reduce_scatter_base`, `npu_alltoallv_gmm`) implemented by Ascend C.
- [`pypto-l3/`](pypto-l3/) — hand-written PyPTO L3 kernels that implement the
  corresponding distributed GEMM dataflows with tile-granularity overlap.

## Layout

```
pypto-ccfusion/
├── torch-npu/
│   ├── allgather_mm.py      # npu_all_gather_base_mm
│   ├── alltoallv_gmm.py     # npu_alltoallv_gmm
│   ├── mm_allreduce.py      # npu_mm_all_reduce_base
│   └── mm_reducescatter.py  # npu_mm_reduce_scatter_base
└── pypto-l3/
    ├── allgather_mm.py      # PyPTO tile-overlapped AllGather + GEMM kernel
    ├── alltoallv_gmm.py     # Tile-pipelined EP dispatch + grouped GEMM + compact
    ├── mm_allreduce.py      # PyPTO tile-overlapped GEMM + AllReduce kernel
    └── mm_reducescatter.py  # PyPTO tile-overlapped GEMM + ReduceScatter kernel
```

## `torch-npu/`

These scripts benchmark `torch_npu`'s fused collective ops against the
equivalent sequential (unfused) baseline, and report a compute-only reference
point, a speedup, and an estimated compute/communication overlap efficiency.

Requires `torch`, `torch_npu`, and an Ascend NPU environment (HCCL). Launch
with `torchrun`:

```bash
# AllGather + MM: torch_npu.npu_all_gather_base_mm vs all_gather_into_tensor + torch.mm
torchrun --standalone --nproc_per_node=8 torch-npu/allgather_mm.py \
    --dtype fp16 --warmup 10 --iters 50 --rounds 5

# MM + AllReduce: torch_npu.npu_mm_all_reduce_base vs torch.mm + all_reduce
torchrun --standalone --nproc_per_node=8 torch-npu/mm_allreduce.py \
    --m 4096 --k 4096 --n 4096 --dtype fp16 --warmup 10 --iters 50 --rounds 5

# MM + ReduceScatter: torch_npu.npu_mm_reduce_scatter_base vs torch.mm + reduce_scatter
torchrun --standalone --nproc_per_node=8 torch-npu/mm_reducescatter.py \
    --m 8192 --k 8192 --n 8192 --dtype fp16 --warmup 10 --iters 50 --rounds 5

# AllToAllV + GMM: torch_npu.npu_alltoallv_gmm vs all_to_all_single + grouped matmul
torchrun --standalone --nproc_per_node=8 torch-npu/alltoallv_gmm.py \
    --experts 4 --tokens-per-route 64 --count-step 56 \
    --h 4096 --n 2048 --dtype fp16 --warmup 10 --iters 50 --rounds 5
```

Each script first verifies the fused op's output against the unfused
reference, then times: compute-only, sequential (unfused), and fused
(pipelined). Since HCCL doesn't expose the fused ops' internal GEMM-completion
timestamp, the pipelined phase is reported end-to-end and overlap is derived
from the measured sequential baseline.

Key flags (all three scripts): `--dtype {fp16,bf16}`, `--warmup`, `--iters`,
`--rounds`, `--seed`, `--rtol`/`--atol`. `allgather_mm.py`
additionally supports `--comm-mode {ai_cpu,aiv}` and
`--gather-output`/`--no-gather-output`.

## `pypto-l3/`

These are PyPTO programs, compiled and run on simulated or real Ascend
devices via `pypto.ir.compile` — not launched with `torchrun`. Requires the
`pypto` package.

```bash
# Chunked AllGather + GEMM: split each rank's shard into row tiles, publish
# via pld.tensor.put, and run one merged AIC kernel that computes local
# chunks first and waits on remote chunk signals for the rest.
python pypto-l3/allgather_mm.py --platform a2a3 --device 0,1 --benchmark

# Tile-overlapped GEMM + AllReduce: each rank computes a full local GEMM
# C_i = A_i x B, then owner-based reduce-scatter + broadcast per output tile
# so every rank ends up with sum_i(A_i x B), overlapped at tile granularity.
python pypto-l3/mm_allreduce.py --platform a2a3 --device 0,1 --benchmark

# Tile-overlapped GEMM + ReduceScatter: same as mm_allreduce.py, but each
# rank's output tile only goes to its contiguous M-row owner, and there's no
# broadcast back -- each rank ends up with just its own row-block of
# sum_i(A_i x B), overlapped at tile granularity.
python pypto-l3/mm_reducescatter.py --platform a2a3 --device 0,1 --benchmark

# Tile-pipelined AllToAllV dispatch + grouped GEMM + output compaction.
python pypto-l3/alltoallv_gmm.py --platform a2a3 --device 0,1 \
    --dispatch-cores 4 --gemm-cores 24 --compact-cores 4 --benchmark
```

Common flags include `-p/--platform {a2a3,a2a3sim,a5,a5sim}`, `-d/--device`
(comma-separated device IDs that determine the rank count), `--compile-only`,
`--gemm-cores`, `--benchmark`, `--benchmark-rounds`, and `--benchmark-warmup`.

`allgather_mm.py`, `mm_allreduce.py`, and `mm_reducescatter.py` also accept
`--comm-cores`, `--m-tile {128,256}` (rows per GEMM output tile), and
`--comm-chunk-rows` (rows per RDMA staging chunk). The two reduction examples
accept `--comm-group-tiles` to send adjacent GEMM tiles in the N dimension as
one transfer. Grouping widens each transfer's contiguous row segment beyond
the 512 bytes of one tile. By default, each reduction stages up to 32 KiB per
chunk, which is 8 rows for a group of 8 tiles.

These defaults apply when `--platform a5` is used with exactly two device IDs.

| Example            | Two-device A5 defaults                                                    |
| ------------------ | ------------------------------------------------------------------------- |
| `allgather_mm`     | `--m-tile 256 --gemm-cores 28 --comm-cores 4 --comm-chunk-rows 2`            |
| `mm_allreduce`     | `--m-tile 256 --gemm-cores 28 --comm-cores 4 --comm-group-tiles 8`           |
| `mm_reducescatter` | `--m-tile 256 --gemm-cores 24 --comm-cores 4 --comm-group-tiles 8`           |
| `alltoallv_gmm`    | `--gemm-cores 28 --dispatch-cores 4 --compact-cores 4`                       |

Each script validates the compiled kernel's output against a plain PyTorch
reference (`torch.matmul`) before reporting max diff, and prints
device/host/union timing breakdowns when `--benchmark` is passed.

## Benchmark Results

Pipelined end-to-end latency (μs, lower is better) across NPU counts, comparing
the PyPTO tile-overlapped kernels (`pypto-l3/`) against the `torch_npu` fused
baseline (`torch-npu/`) and a raw PTO-ISA implementation:

| Workload         | NPUs |      pypto |    pto-isa | torch-npu (fused) | torch-npu (sequential) |
| ---------------- | ---: | ---------: | ---------: | ----------------: | ---------------------: |
| allgather-mm     |    8 | **4215.3** |     7209.7 |            4370.4 |                 4725.4 |
| allgather-mm     |    4 | **4106.6** |     6032.0 |            4593.2 |                 5682.1 |
| allgather-mm     |    2 | **3896.8** |     7687.4 |            5324.9 |                 7292.8 |
| mm-allreduce     |    8 |     5118.7 | **4700.4** |            5215.6 |                 5778.4 |
| mm-allreduce     |    4 |     5121.0 | **4674.9** |            5604.8 |                 7536.5 |
| mm-allreduce     |    2 |     7748.4 | **7323.4** |            8406.2 |                11025.6 |
| mm-reducescatter |    8 | **4631.4** |          / |            4689.3 |                 4841.4 |
| mm-reducescatter |    4 | **4746.1** |          / |            5146.7 |                 5865.5 |
| mm-reducescatter |    2 | **4766.3** |          / |            5071.4 |                 7479.7 |



PyPTO beats the `torch_npu` fused baseline in every configuration. It also
beats `pto-isa` on `allgather-mm`, while `pto-isa` edges out PyPTO on
`mm-allreduce`.

## License

Apache License 2.0 — see [LICENSE](LICENSE).
