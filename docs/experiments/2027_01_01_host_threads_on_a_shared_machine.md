# Host threads and batch size on a shared machine

**Date:** 2027-01-01 · **Issue:** [#69](https://github.com/michal-hradis/pero_training/issues/69) · **PR:**
[#70](https://github.com/michal-hradis/pero_training/pull/70)

## Question

Two CTC runs on a shared multi-GPU machine kept their GPUs only 50–55% busy, with data wait near zero. What
holds them back, and what raises the lines per second without changing what is trained?

## Setup

- **Machine:** 8× RTX PRO 6000 Blackwell Max-Q, 64 CPU cores. Other users' jobs ran on four of the GPUs; the load
  average was 64 during the first runs and 8–35 later. PyTorch 2.16 with CUDA 13.2, BF16 autocast.
- **Training:** the default CTC model (17.3M parameters) from scratch, on a mixture of 22 printed line datasets
  (2.3M training lines) with the `printed` augmentation preset and crop margins, 12 loader workers.
- **Observation** during the two runs (64 lines per batch): each training process used about 7 cores, and
  each loader worker ran 66 threads.
- **Benchmark:** [bench.sh](2027_01_01_host_threads_on_a_shared_machine/bench.sh) runs 500 steps and reports the
  median lines/s after step 200, on the free GPUs.
  - The load of the machine changed between measurements, so variants are compared only with a variant that ran
    at the same time on the other GPU (the pairs in the tables).
  - Threads were first limited with environment variables, then with this pull request.

## Results

**Threads** (pairs ran side by side):

| Pair | Variant | Lines/s |
|---|---|---|
| 1 | 64 lines per batch, no limits | 458 |
| 1 | 64 lines, `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `OPENCV_FOR_THREADS_NUM` = 1 | 592 (+29%) |
| 2 | 128 lines, only OpenCV limited | 729 |
| 2 | 128 lines, all three limited | 888 |
| 3 | 128 lines, only `torch.set_num_threads(1)` in the training process | 829 |
| 3 | 128 lines, OMP and MKL limited in all processes | 829 |
| 4 | 128 lines, no limits | 698 |
| 4 | 128 lines, `torch.set_num_threads(1)` in the training process | 798 (+14%) |

- **The training process's torch threads are what matters.** Its intra-op pool (one thread per core) spins on
  the small CPU operations of a step. Limiting it to one thread gives the whole gain: +14% at moderate load
  and +29% under heavy load.
- **The workers matter less.** They already use one torch thread each (PyTorch sets it in DataLoader
  workers). Limiting OpenCV alone recovers part of the gain, and all limits together add little over the
  training process's limit.

**Batch size and GPUs** (threads limited; pairs 5 and 6 ran side by side):

| Pair | Variant | Lines/s |
|---|---|---|
| 5 | 64 lines, 24 workers | 600–660 |
| 5 | 128 lines (12 Mpx), 12 workers | 910 |
| – | 256 lines (24 Mpx) | 1,074 |
| – | 2 GPUs (DDP), 128 lines per GPU | 1,352 in total |

- **The host cost of a step hardly depends on its size.** So 128 lines per batch train about 1.5× the lines
  per second of 64, and 256 about 1.8×.
- **More workers do not help** (the data wait stays near 2 ms).
- **DDP on two GPUs** trains 1.5× the lines of one, on a busy machine. Two independent runs use the GPUs better.

**This pull request** (`training.host_threads: 1`, no environment variables; main and this branch side by
side, load average 8–15):

| Lines per batch | main | this branch |
|---|---|---|
| 64 | 544 | 575 (+6%) |
| 128 | 733 | 838 (+14%) |

**Not adopted: one OpenCV thread per worker.** `cv2.setNumThreads(1)` in the workers' `worker_init_fn` deadlocked
the test suite. A forked worker whose parent had already used OpenCV's thread pool hung on a futex. The sophie4
benchmark had not shown this. The limit gained nothing measurable over the training process's limit (pair 3),
so the workers keep OpenCV's default.

## Conclusion

- One torch thread for a training process that trains on a GPU is the right default (+6–29%). It changes nothing that
  is computed, and it gains more the busier the machine is. CPU training keeps PyTorch's default.
- The larger lever is the batch size. It changes the optimization, so a batch of 128 lines or more needs a
  comparison of quality per line seen before it becomes a recommendation for a given model.
- Training stays limited by the host at 64 lines per batch.
