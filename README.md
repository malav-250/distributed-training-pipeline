# Distributed GPU Training Pipeline

Parallel video preprocessing and multi-GPU training benchmarks for video
anomaly detection, built as a two-person graduate project for CSYE 7105 (High
Performance Computing) at Northeastern University.

**This repository is documentation.** It holds the write-up and the measured
results; it does not contain source code. The implementation is a joint
academic submission and is not published here.

---

## The problem

Video is an expensive training input. Decoding MP4 on every epoch starves the
GPUs long before the model becomes the bottleneck, so the useful question is
not "how do I train faster" but "which bottleneck am I actually paying for."
That splits in two: getting frames into a form a GPU can stream, and then
finding out which parallelism strategy earns its coordination overhead on a
single multi-GPU node.

## Pipeline

A 950-video subset of UCF-Crime (~60.6 hours) is sampled at every 15th frame,
capped at 300 frames per clip and resized to 224x224, then pushed through a
pre-trained ResNet-50 with its classification head removed into 2048-dimensional
feature vectors, written to a single HDF5 store. Training then streams tensors
instead of decoding video.

Frame extraction is parallelised across worker processes with Joblib and Dask.
The model is a multi-task head over those features, with separate branches for
binary anomaly detection and action classification.

| | |
|---|---|
| Videos processed | 950 (500 normal / 450 anomalous) |
| Footage | ~60.6 hours |
| Frames retained | 166,756 of 2,493,073 (**6.7%**) |
| Feature store | one HDF5 file of 2048-d ResNet-50 vectors |
| Evaluation split | stratified 760 / 190 at **video** level, seed 42 |

The reduction from raw video to feature store is a **lossy derived
representation**, not compression: temporal subsampling, a frame cap, resizing
and feature extraction all discard information by design. Size ratios between
the two are not a compression ratio and not a measure of retrieval speed.

## Measured results

Every figure below is read from a chart or results file that the benchmark code
itself generated, with the values embedded as data labels.

### Preprocessing — Joblib vs Dask across CPU counts

**What this benchmark measures.** A decode-and-load pass: walk the nine dataset
directories, decode each video with OpenCV sampling every 30th frame, resize
each sampled frame to 224x224, load the pose JSON files, and collect the results
into dataframes. The retained notebook's own captured run covered **917 videos
and 151 JSON files** and found no pose pickle directory. Its timings differ from
the chart's at every CPU count, so the chart comes from a separate execution of
the same code whose run log was not retained: the scope figures describe the
code and the captured run, not a verified property of the charted run.

It is **not** the full feature pipeline. Feature extraction, ResNet-50
initialisation, HDF5 writing and the 300-frame cap are all outside the timed
region, and the frame sampling here is every 30th frame rather than the
pipeline's every 15th. Disk I/O is inside the timed region. Both
implementations run worker **processes**, one per CPU — Joblib through its
default process backend, Dask through a local cluster at one thread per worker.

| CPUs | Joblib | Dask |
|---:|---:|---:|
| 1 | 962.0 s | 482.2 s |
| 2 | 728.1 s | 414.1 s |
| 4 | 429.5 s | 416.0 s |

Within each implementation, against its own one-CPU configuration:

| CPUs | Joblib speedup | Joblib time reduction | Dask speedup | Dask time reduction |
|---:|---:|---:|---:|---:|
| 1 | 1.00x | — | 1.00x | — |
| 2 | 1.32x | 24.3% | 1.16x | 14.1% |
| 4 | **2.24x** | **55.4%** | 1.16x | 13.7% |

Joblib scales across the measured range. Dask does not: its lowest measured
time is at two CPUs, and the four-CPU configuration came in 1.9 seconds
*slower* (+0.5%), so no improvement was observed from the extra parallelism.
These are single observations with no repetition, so that 1.9-second difference
is not distinguishable from run-to-run variation, and no cause is claimed for
it.

### Reading these numbers honestly

- **Single observations.** One run per configuration. No repeats, no averaging,
  no variance. Nothing here supports a claim of statistical significance.
- **The two implementations are not timed symmetrically.** Dask constructs and
  tears down a local cluster *inside* its timed region; Joblib does not. Part
  of the cross-implementation gap is fixed setup cost rather than throughput.
- **Output equivalence was never checked.** Neither run asserts that the two
  produce the same results, so the comparison rests on both calling the same
  decode function rather than on verified equivalence.
- **"4 workers per CPU" in the chart title is a label, not a configuration.**
  The code runs one worker process per CPU — so 1, 2 and 4 workers at the three
  points. The string is carried through print statements and the figure title
  and is contradicted by the code it describes.
- **CPU allocation was not controlled.** No affinity pinning, no reserved cores.
- Because of the asymmetry above, each implementation's scaling is reported
  against its own baseline. Neither is presented as universally faster.

### DDP — real feature store

| GPUs | Speedup | Efficiency |
|---:|---:|---:|
| 1 | 1.00x | 100% |
| 2 | ~1.30x | ~65.2% |
| 3 | ~1.41x | ~47.2% |

Adding the third GPU raises the speedup figure by about 8.5% in relative terms
(1.30x to 1.41x), which corresponds to roughly a **7.8% reduction in elapsed
training time** over the two-GPU run. Scaling efficiency falls about 18
percentage points over the same step, from ~65.2% to ~47.2%. The third GPU is
doing real work and most of it is being spent on coordination.

### FSDP — real feature store, fp16 mixed precision

| GPUs | Speedup |
|---:|---:|
| 1 | 1.00x |
| 2 | ~1.35x |
| 3 | ~1.65x |

That is a **~39% reduction in training time** from 1 to 3 GPUs. It is a
wall-clock measurement. The codebase contains no GPU-memory instrumentation, so
no memory claim is made here.

### DataParallel — synthetic workload

| GPUs | Time |
|---:|---:|
| 1 | 388.7 s |
| 2 | 315.9 s |
| 3 | 261.0 s |

**This benchmark does not share a workload with the other two.** It runs a
synthetic tensor dataset through a deliberately heavy compute model, while DDP
and FSDP train the real anomaly head on the HDF5 feature store. Its timings
describe scaling behaviour and cannot be ranked against DDP or FSDP in either
direction.

## What these numbers do and do not establish

- **GPU counts.** The DDP, FSDP and DataParallel charts explicitly measure 1, 2
  and 3 GPUs; those counts are established. The academic report describes the
  machine as carrying 4x Tesla V100 plus an RTX A5000, while the presentation
  notes describe three V100s, so the **physical inventory and the exact device
  model behind each run are not settled** — only the number of devices each
  benchmark used.
- **Single node.** All runs are on one multi-GPU machine. Multi-node execution
  was listed as future work and never run.
- **Two variables move together.** The training set is fixed and sharded with a
  `DistributedSampler`, but the harness also changes batch size with GPU count,
  so the global batch grows as devices are added. Batch-size effects are
  therefore not separated from parallelism effects. Holding the global batch
  fixed would be the cleaner comparison and was not run.
- **Mixed precision** (fp16 autocast plus a gradient scaler) exists only in the
  FSDP path. It is not part of the DDP or DataParallel runs.
- **FSDP sharding strategy.** The implementation defaults to `FULL_SHARD` and
  exposes the strategy as a command-line argument. The value used in the
  measured run was written to a results file that has not survived, so the
  speedups above are attributed to no particular sharding strategy.
- **Classification metrics are not published here.** The reported accuracy,
  precision, recall and F1 from the original write-up are not mutually
  consistent as a single binary evaluation, and no checkpoint or per-epoch
  metric history survives to explain why.
- **Visual modality only.** The pipeline was designed to fuse pose-estimation
  features alongside the visual ones, but the preprocessing run logs show the
  pose directory was absent and no alternative was found, so the executed
  pipeline used ResNet-50 visual features alone.

### On reproducibility

The figures above are **recorded measurements** backed by surviving benchmark
charts and results files. They are not an independently reproducible benchmark
suite: the cluster environment, the exact per-run configuration and the command
lines that produced each chart were not retained, and the processed feature
store is not published. The retained notebook source sweeps a narrower set of
CPU counts than the chart shows, and its captured run logs different timings at
every CPU count (962.0/728.1/429.5 s on the chart against 607.89/469.57/251.24 s
in the log). The chart therefore comes from a session whose configuration no
longer exists, and no surviving artifact ties the charted numbers to a specific
dataset scope. Re-running these experiments would require rebuilding the
dataset and re-deriving the configuration, and the numbers would not be
expected to match.

## Stack

`Python` · `PyTorch` · `DDP` · `FSDP` · `DataParallel` · `NCCL` ·
`Joblib` · `Dask` · `HDF5 / h5py` · `OpenCV` · `ResNet-50` · `Weights & Biases`

## Links

- [Case study](https://malavgajera.is-a.dev/projects/distributed-training-infra)
- [UCF Crime Dataset](https://www.crcv.ucf.edu/projects/real-world/)
- [Distributed Training in PyTorch](https://pytorch.org/tutorials/beginner/dist_overview.html)
- [FSDP Documentation](https://pytorch.org/docs/stable/fsdp.html)

## Contributors

- Vanshi Patel
- Malav Gajera

A two-person graduate project. The preprocessing pipeline, feature store and
distributed training benchmarks were built and run as team work; the surviving
records do not attribute individual components, so no split is claimed here.
