# synthmorph memory: feasibility runs (FreeSurfer 8.1.0)

Workflow: `.github/workflows/synthmorph-mem.yml`, script `.github/synthmorph-mem/run.sh`.
Input: `subjects/fsaverage/mri/T1.mgz` -> `average/mni305.cor.mgz`, default threads.
Memory: macOS `/usr/bin/time -l` (max RSS, peak memory footprint), Linux `/usr/bin/time -v`.

| variant (runner, RAM) | fspython | rigid | affine | joint | raw data |
|---|---|---|---|---|---|
| linux-x86_64 (ubuntu, 16 GB) | py3.8, TF 2.13.1, CPU | RSS 9.3 GB, 28 s | RSS 9.3 GB, 25 s | RSS 14.9 GB, 451 s, ok | run-49756309903-1/linux-x86_64 |
| mac-x86_64-intel (i7-8700B, 14 GB) | py3.8, TF 2.13.1, CPU | footprint 4.5 GB (RSS 4.9), 89 s | footprint 4.5 GB, 66 s | footprint 12.3 GB (RSS 10.5), 1472 s, ok | run-49756309903-1/mac-x86_64-intel |
| mac-arm64-native (M1 virtual, 7 GB) | py3.8, tensorflow-macos 2.13.0 + **tensorflow-metal 1.0.1**, CPU+**GPU** | footprint **9.5 GB** (RSS 2.4), 136 s | footprint **9.5 GB** (RSS 3.0), 104 s | footprint **>=18.3 GB**, 455 s, **OOM on GPU** | run-49756309903-1/mac-arm64-native |
| mac-arm64-native, 2nd run (M1 virtual, 7 GB) | same | footprint 9.1 GB (RSS 2.5), 84 s | footprint 9.1 GB (RSS 3.2), 58 s | footprint >=17.3 GB, 320 s, **OOM on GPU** | run-49900901360-1/mac-arm64-native |
| mac-x86_64-rosetta (M1 virtual, 7 GB) | x86_64 fspython, TF 2.13.1 | **abort at TF import: no AVX** | same | same | run-49900901360-1, run-49991426776-1 |

Notes
- The official darwin_arm64 fspython ships `tensorflow-metal==1.0.1`; TF places the model on the Metal GPU
  even on the virtualized M1 runner. Most of that memory is not in RSS, only in the peak footprint.
- Joint on arm64 fails with `ResourceExhaustedError: OOM when allocating tensor with
  shape[1,128,128,128,512] ... on device:GPU:0 by allocator Simple allocator` in `concatenate_4`.
- Rigid/affine on arm64 use ~2x the memory of Intel macOS (9.5 vs 4.5 GB footprint).
- Under Rosetta the official x86_64 TensorFlow aborts at import: "The TensorFlow library was compiled to
  use AVX instructions, but these aren't available on your machine." `ROSETTA_ADVERTISE_AVX=1` did not help
  on the virtualized M1 runner (`hw.optional.avx1_0` stays 0 for x86_64 processes).

## Metal GPU on/off (same arm64 runner, same official fspython) - run-49994159805-1

`mac-arm64-nogpu` runs the installed `mri_synthmorph` through a launcher that calls
`tf.config.set_visible_devices([], 'GPU')` first (visible devices: CPU:0 only).

| model | GPU hidden (CPU) | as installed (Metal GPU) | Intel macOS (CPU), for reference |
|---|---|---|---|
| rigid | footprint 4.6 GB, 45 s | footprint 9.1 GB, 55 s | 4.5 GB |
| affine | footprint 4.6 GB, 41 s | footprint 9.1 GB, 48 s | 4.5 GB |
| joint | footprint 12.3 GB, 2797 s, **ok** (7 GB RAM, swapping) | footprint >=17.3 GB, **OOM on GPU** | 12.3 GB, ok |

Conclusion: with the Metal GPU hidden, the arm64 fspython uses the same memory as on Intel macOS.
The extra memory (about 2x for rigid/affine, OOM for joint) comes from running on the Metal device
via `tensorflow-metal` 1.0.1.

## mri_synthseg (fsaverage T1, 256^3, default --threads 1)

| platform / mode | default | --parc --robust | raw data |
|---|---|---|---|
| Intel macOS (CPU, 14 GB) | footprint 11.7 GB, ok, 999 s | footprint 13.8 GB, ok, 1446 s | run-50007608235-1 |
| Linux (CPU, 16 GB), stock | OOM in `mklcpu` allocator at ~14.2 GB RSS | same | run-50007608235-1 |
| Linux, `TF_MKL_ALLOC_MAX_BYTES=64 GiB` + 24 GB swap | RSS 15.1 GB, ok, 309 s | RSS 15.2 GB, ok, 591 s | run-50018225674-1 |
| arm64 as installed (Metal) | **OOM on GPU** (`shape[1,256,256,256,72]`, Simple allocator), footprint 11.3 GB | **OOM on GPU**, 9.3 GB | run-50029372994-1 |
| arm64 with `--cpu` | **OOM on GPU** (same error: `--cpu` only sets CUDA_VISIBLE_DEVICES) | **OOM on GPU** | run-50029372994-1 |
| arm64 GPU hidden (launcher) | footprint 11.8 GB, **ok**, 647 s | footprint 13.8 GB, **ok**, 1818 s | run-50029372994-1 |

Notes
- On Linux, TF's oneDNN CPU allocator caps itself at physical RAM, so swap is never used; that OOM is
  unrelated to Apple Silicon.
- On arm64 with the Metal GPU hidden, synthseg uses the same memory as on Intel macOS and completes.
  As installed, and even with `--cpu`, it runs on the Metal GPU and fails with OOM.

## mri_synthstrip (fsaverage T1, PyTorch 2.1.2) - run-50045869338

`mri_synthstrip` uses PyTorch, not TensorFlow; without `-g` it explicitly runs on `torch.device('cpu')`.
`synthstrip-mac-arm64-mps` runs the installed script with the device replaced by `mps` (launcher
`SM_TORCH_MPS=1`, FreeSurfer files untouched).

| platform | default | --no-csf | -t 1 | raw data |
|---|---|---|---|---|
| Linux x86_64 (CPU, 16 GB) | RSS 7.7 GB, 27 s, ok | RSS 7.7 GB, 28 s, ok | RSS 7.7 GB, 47 s, ok | run-50045869338-1 |
| Intel macOS (CPU, 14 GB) | footprint 7.4 GB (RSS 8.1), 59 s, ok | 7.4 GB, 53 s, ok | 7.4 GB, 62 s, ok | run-50045869338-1 |
| **arm64 as installed (CPU)** | footprint **~44 GB**, **killed** after 1034 s | ~44 GB, killed after 944 s | ~44 GB, killed after 980 s | run-50045869338-2 |
| arm64, torch on MPS | **`RuntimeError: Conv3D is not supported on MPS`** | same | - | run-50045869338-2 |

Notes
- The arm64 CPU runs never finish the first forward pass: the footprint reaches ~29 GB within ~2 min in
  the first full-resolution conv layers (swap grows to ~14 GB on the 7 GB runner), peaks at ~44 GB and
  the process is killed by a signal (`time: command terminated abnormally`).
- Confirmation on macos-26 (same run, job 154301816878; its results commit was lost in a git conflict with
  the macos-15 job, numbers from the job log): footprint 46.6 GB, killed after 1478-1658 s in all three
  cases; MPS: `Conv3D is not supported on MPS` after 8-16 s.
- Cause (confirmed below): the macOS arm64 PyTorch wheels have no oneDNN/MKLDNN, so `F.conv3d` on CPU
  uses `slow_conv3d`, which unfolds the input (vol2col): 27 x 16 channels x 256^3 x 4 B ~ 29 GB for a
  single full-resolution conv, matching the samples. On x86_64 oneDNN computes the conv without it.
- Unlike synthmorph/synthseg this is not a Metal/TF issue: `tensorflow-metal` is not involved and
  `torch.device('cpu')` is honored. MPS is no workaround with torch 2.1.2 (no Conv3D on MPS).
- Bug in these CSVs: the torch/devices columns are split over several lines (fixed in run.sh at 11b04d9b4e).

### Conv3d probe (one 3x3x3 conv forward pass) - run-50074999257

`.github/synthmorph-mem/probe.sh` + `conv3d_probe.py`: one `Conv3d(cin, cout, 3, padding=1)` on
`1 x cin x N^3`, each case in its own process. `vol2col` = 27 x cin x N^3 x 4 B (the slow_conv3d buffer).
Peak: footprint on macOS, max RSS on Linux.

| platform, torch | oneDNN | 128^3, 16->16 | same, channels_last_3d | same, oneDNN off | 160^3, 16->16 | same, oneDNN off | vol2col 128^3 / 160^3 |
|---|---|---|---|---|---|---|---|
| Linux x86_64, fspython 2.1.2 | yes | 0.6 GB, 0.2 s | 0.47 GB | **3.9 GB**, 1.7 s | 0.96 GB, 0.4 s | **7.5 GB**, 3.4 s | 3.5 / 6.75 GB |
| Intel macOS, fspython 2.1.2 | yes | 0.53 GB, 1.9 s | 0.40 GB | **3.9 GB**, 16 s | 0.9 GB, 1.5 s | **7.4 GB**, 26 s | 3.5 / 6.75 GB |
| **arm64, fspython 2.1.2** | **no** | **3.9 GB**, 18 s | 3.9 GB | 3.9 GB | **7.4 GB**, 101 s | 7.4 GB | 3.5 / 6.75 GB |
| **arm64, torch 2.15.0 (PyPI)** | **no** | **3.9 GB**, 19 s | 3.9 GB | 3.9 GB | **7.4 GB**, 59 s | 7.4 GB | 3.5 / 6.75 GB |

(raw data: run-50074999257-1/probe-{linux,mac}-x86_64*-probe, run-50074999257-3/probe-mac-arm64-probe)

Findings
- **Hypothesis confirmed.** `torch.backends.mkldnn.is_available()` is `False` on macOS arm64 (BLAS =
  Accelerate) for both the fspython torch 2.1.2 and the latest torch 2.15.0, and `True` on both x86_64
  builds. Without oneDNN the peak of one conv is input + vol2col buffer, on arm64 always and on x86_64 only
  when oneDNN is disabled; with oneDNN it is about 6-7x smaller (and 8-17x faster).
- `channels_last_3d` does not avoid the buffer on arm64. **Upgrading torch does not help** (2.15.0 behaves
  the same).
- MPS: torch 2.1.2 has no Conv3D on MPS; torch 2.15.0 refuses the runner's paravirtual GPU ("MPS backend is
  unavailable: no supported Metal GPU was found"), so MPS Conv3D with a newer torch could not be tested on
  GitHub runners (needs a real Apple Silicon Mac).
- The full synthstrip run with torch 2.15.0 did not reach inference: surfa 0.6.3 fails with numpy 2.5
  (`np.fromstring` binary mode removed); not related to the memory issue.

Possible fixes for mri_synthstrip on arm64 CPU (not implemented)
1. **Slab-wise conv (exact):** wrap the 3x3x3 convs so that on CPU without oneDNN the input is split
   along one axis into slabs with a 1-voxel halo, convolved and concatenated. Output is identical; the
   vol2col buffer shrinks by the number of slabs (e.g. 8 slabs: ~29 GB -> ~3.6 GB per conv at 256^3),
   at some speed cost. Can be done in `mri_synthstrip` alone (`ConvBlock.forward`).
2. Tiled inference over the whole UNet with overlap: also cuts memory but the large receptive field
   (7 levels) needs big overlaps and may change results at tile borders; less attractive than 1.
3. Other runtimes with an efficient arm64 3D conv (ONNX Runtime, Core ML, newer torch MPS on real
   hardware): bigger change, not tested.

### Fix: slab-wise conv3d in mri_synthstrip - run-50153301281

`mri_synthstrip` (commit 366c84e236) now runs each 3x3x3 conv in slabs along depth with a 1-voxel halo
(`conv3d_slabs`, vol2col buffer capped at ~1 GiB) when on CPU without oneDNN; otherwise the code path is
unchanged. Test: `.github/synthmorph-mem/slab_test.sh` (+ `slab_layer_test.py`, `slab_compare.py`); the
original script is the version at 39b0a2e794. Input: fsaverage T1 (256^3) and the same T1 with everything
outside a centered 170^3 box zeroed (conformed to 192^3, the minimum).

Identity
- Linux (torch 2.1.2, MKL), single conv layer, 75 cases: **bitwise identical** with 2 and 1 threads.
- Linux, whole model at 192^3, oneDNN off, `-t 1`: original vs slabs **bitwise identical** (SDT, mask,
  stripped image).
- Linux 256^3 with oneDNN: patched == original bitwise (same code path). Slab path (oneDNN off) vs
  original with oneDNN: mask and stripped image identical, SDT max |diff| 1.3e-5.
- arm64 (torch 2.1.2, Accelerate), single conv layer: 25/75 cases differ by <= 1.9e-6 (float rounding),
  with 3 and with 1 thread: Accelerate's GEMM rounding depends on the matrix width. Locally (MKL, 4
  threads) the original itself differs by 2-4e-6 just by changing the thread count or oneDNN on/off.
- **arm64 256^3 mask (slabs) vs Linux original (oneDNN): identical, 0 voxels differ.** 192^3 box input:
  arm64 slabs vs Linux original (oneDNN off, `-t 1`): 1 voxel of ~6M differs (Dice 1.000000). The arm64
  original could not be compared: it did not finish in 45 min at 192^3 (`-t 1`, 7 GB runner, swapping).

Time and memory (peak: footprint on macOS, max RSS on Linux)

| platform, case | original | slabs |
|---|---|---|
| Linux, 256^3, oneDNN (normal x86) | 25 s, 7.6 GB | same code: 25 s, 7.6 GB |
| Linux, 256^3, oneDNN off | not run (~45 GB) | 113 s, 6.6 GB |
| Linux, 192^3, oneDNN off, `-t 1` | 766 s, RSS 15.1 GB + swap | **70 s, 3.1 GB** |
| **arm64, 256^3** | **44-46 GB, killed after 16-28 min** | **436 s, footprint 6.4 GB, ok** |
| arm64, 192^3 | `-t 1`: not finished in 45 min | 130 s (3 threads) / 231 s (`-t 1`), 2.9 GB |
| Intel macOS, 256^3 (reference, oneDNN) | 59 s, 7.4 GB | unchanged |

Raw data: run-50153301281-1/slabtest-linux-x86_64, run-50153301281-3/slabtest-mac-arm64-macos-26.
