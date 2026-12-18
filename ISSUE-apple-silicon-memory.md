**Title:** Deep-learning tools use far more memory (or fail) on macOS Apple Silicon than on Linux / Intel macOS: tensorflow-metal ignores `--cpu`, and PyTorch has no oneDNN on arm64

## Summary

While running the "synth" tools on macOS arm64 I noticed that they use much more memory than on Linux or Intel macOS, and some of them never finish. I traced it to two independent causes:

1. **TensorFlow tools (`mri_synthmorph`, `mri_synthseg`, and probably others):** the official 8.1.0 `darwin_arm64` fspython ships `tensorflow-macos==2.13.0` **and `tensorflow-metal==1.0.1`**. TF therefore registers a Metal GPU. The "run on CPU" options (`--cpu`, or omitting `-g`) only set `CUDA_VISIBLE_DEVICES`, which the Metal plugin ignores, so the models still run on the GPU. Memory is about 2x higher, and the larger models fail with GPU OOM.
2. **PyTorch tools (`mri_synthstrip`, and probably others):** the PyTorch wheels for macOS arm64 are built without oneDNN (`torch.backends.mkldnn.is_available() == False`). `conv3d` on CPU then falls back to `slow_conv3d`, which allocates a full vol2col buffer of `27 * C_in * voxels * 4 B`. That is about 29 GB for a single 16-channel conv at 256^3, so `mri_synthstrip` ends up at about 44 GB and is killed.

I have a small patch for (2) in `mri_synthstrip` and a proposed approach for (1). If you agree with the direction, I'll send a PR.

## Environment and method

- FreeSurfer 8.1.0 official packages. I did **not** rebuild the Python environments. In CI I extract the fspython, weights and scripts from the official `.pkg` (macOS) / tarball (Linux).
- Input: `subjects/fsaverage/mri/T1.mgz` (256^3, 1 mm). For synthmorph the fixed image is `average/mni305.cor.mgz`.
- Runners are GitHub Actions: Linux `ubuntu-latest` (4 vCPU, 16 GB), `macos-15-intel` (4 cores, 14 GB), `macos-15` / `macos-26` arm64 (virtualized M1, 3 cores, **7 GB**).
- Memory is `peak memory footprint` from `/usr/bin/time -l` on macOS, because GPU memory under Metal does not appear in RSS. On Linux it is max RSS.
- Everything (workflow, scripts, raw data per run) is on this branch of my fork: https://github.com/mauriliogenovese/freesurfer/tree/claude/focused-mendel-kbw0mt. See `ci-results/synthmorph-mem/README.md` and `.github/synthmorph-mem/`.

## 1. TensorFlow + Metal (`mri_synthmorph`, `mri_synthseg`)

### Results

synthmorph (default threads):

| platform | rigid | affine | joint |
|---|---|---|---|
| Linux x86_64 (CPU) | 9.3 GB | 9.3 GB | 14.9 GB, ok |
| Intel macOS (CPU) | 4.5 GB | 4.5 GB | 12.3 GB, ok |
| **arm64, as installed (Metal)** | **9.1-9.5 GB** | **9.1-9.5 GB** | **>=17.3 GB, OOM on GPU** (3 runs) |
| **arm64, GPU hidden from TF** | **4.6 GB** | **4.6 GB** | **12.3 GB, ok** |

synthseg (`--threads 1`, the default):

| platform / mode | default | `--parc --robust` |
|---|---|---|
| Intel macOS (CPU) | 11.7 GB, ok | 13.8 GB, ok |
| **arm64, as installed (Metal)** | **GPU OOM** | **GPU OOM** |
| **arm64, `--cpu`** | **GPU OOM (same error)** | **GPU OOM** |
| **arm64, GPU hidden from TF** | **11.8 GB, ok** | **13.8 GB, ok** |

Typical error: `OOM when allocating tensor with shape[1,256,256,256,72] ... on device:GPU:0 by allocator Simple allocator`.

### The decisive test

On the same arm64 runner, without modifying FreeSurfer, I launched the unchanged scripts through a wrapper that only does this before running them:

```python
import sys, runpy
import tensorflow as tf
tf.config.set_visible_devices([], 'GPU')
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name='__main__')
```

Memory then becomes **the same as on Intel macOS**, and every run completes (I checked that only `CPU:0` is visible). So the difference comes from the Metal GPU being used.

### Why the existing options do not help

- `mri_synthmorph`: without `-g` it only does `os.environ['CUDA_VISIBLE_DEVICES'] = ''` (about line 391).
- `mri_synthseg --cpu`: only `os.environ['CUDA_VISIBLE_DEVICES'] = '-1'` (about line 168). I measured that it still goes to the GPU and runs out of memory.

### Proposed fix

Also hide non-CUDA devices when the user asks for CPU, for example in `synthmorph/registration.py` at the start of `register()`:

```python
if not arg.gpu:
    tf.config.set_visible_devices([], 'GPU')
```

and in `mri_synthseg`, inside `if args.cpu:`, before the model is loaded. That makes the documented behaviour true on Apple Silicon too (those who want Metal can use `-g`).

The same `CUDA_VISIBLE_DEVICES='-1'` pattern exists in other TF tools that, from reading the source, should be affected: `mri_synthsr`, `mri_synth_surf.py`, `mri_easyreg` / `mri_easyatlas` (hard-coded to CPU), `mri_segment_hypothalamic_subunits`, `mri_sclimbic_seg`, `mri_segment_thalamic_nuclei_dti_cnn`. **I have not measured these**, it is static analysis only. A shared helper (`hide_gpus()`) would cover them all. Alternatively, `tensorflow-metal` could be dropped from, or disabled in, the darwin_arm64 fspython, but that also affects tools that benefit from Metal, so I would rather leave that decision to you.

## 2. PyTorch without oneDNN (`mri_synthstrip`)

### Results

| platform | default | `--no-csf` | `-t 1` |
|---|---|---|---|
| Linux x86_64 | 7.7 GB, 27 s | 7.7 GB, 28 s | 7.7 GB, 47 s |
| Intel macOS | 7.4 GB, 59 s | 7.4 GB, 53 s | 7.4 GB, 62 s |
| **arm64 CPU** | **~44 GB, killed after ~1000 s** | **~44 GB, killed** | **~44 GB, killed** |
| arm64, MPS | `Conv3D is not supported on MPS` (torch 2.1.2) | | |

(Confirmed on macos-15 and macos-26. On macos-26 the footprint was 46.6 GB.)

### Cause

I isolated it with a probe that runs a single `Conv3d(16, 16, 3, padding=1)` on 128^3 / 160^3 inputs:

- `torch.backends.mkldnn.is_available()` is `False` on macOS arm64, both for the fspython torch 2.1.2 and for torch 2.15.0 from PyPI. It is `True` on both x86_64 builds.
- Without oneDNN the peak is input plus vol2col buffer, for example 3.9 GB at 128^3 and 7.4 GB at 160^3, versus 0.5-0.9 GB with oneDNN. The same numbers show up on Linux/Intel when oneDNN is disabled, so it is not a hardware issue.
- `channels_last_3d` does not help, and neither does upgrading torch. Torch 2.1.2 has no Conv3D on MPS. I could not test MPS with a newer torch because the runners' virtual GPU is refused.

### Patch (commit 366c84e)

On CPU **without oneDNN only**, each 3x3x3 conv in `mri_synthstrip` is computed in slabs along depth with a 1-voxel halo, capping the buffer at about 1 GiB. All other paths (CUDA, CPU with oneDNN) are unchanged. See `conv3d_slabs` in `mri_synthstrip/mri_synthstrip`.

Verification (details in the README of the branch):

- Linux, single conv layer, 75 cases: bitwise identical to the original.
- Linux, whole model at 192^3, oneDNN off, `-t 1`: SDT, mask and stripped image bitwise identical to the original.
- arm64 256^3: mask **identical** to the original on Linux (0 voxels differ). Single conv differs by at most 1.9e-6, which is Accelerate's rounding.
- Resources:

| case | original | with patch |
|---|---|---|
| arm64, 256^3 | ~44 GB, killed | **436 s, 6.4 GB** |
| Linux, 192^3, oneDNN off, `-t 1` | 766 s, >15 GB | **70 s, 3.1 GB** |

## Other tools likely to be affected by (2)

Again from reading the source, not measured. These use `Conv3d` on large volumes and only run on CPU on Mac, so they should hit the same `slow_conv3d` path: `mri_WMHsynthseg`, `recon-any` (`UNet3D`, `f_maps=64`: tens of GB per conv), `mri_super_synth`, `mris_estimate_wm` (topofit), and to a lesser extent `mri_pglands_seg`. The slab approach can be generalized to a shared wrapper around `Conv3d` / `F.conv3d` active only on CPU without oneDNN.

Because `recon-all` v8, `post-recon-all` and `recon-all-clinical` call these tools, they are all affected on Apple Silicon (for example `recon-all-clinical.sh` runs `mri_synthseg --cpu`, `mri_synthsr --cpu` and `mri_synth_surf.py --cpu`, which all end up on Metal).

## Notes and limitations

- **All arm64 numbers come from virtualized M1 runners with 7 GB of RAM.** Part of the swapping and the run times is due to that, but the footprint is the same measure used on the other platforms, and the OOMs are GPU allocator errors, not host-RAM issues. I have not been able to repeat the tests on a physical Mac M-series, and it would be great if someone with one could confirm.
- I could not test Intel-via-Rosetta: the x86_64 TF in the official fspython refuses to start without AVX, which the virtual M1 does not expose.
- I did not run the same-core-count comparison (1 thread on all platforms). It was not needed once the GPU on/off comparison isolated the cause.
- Unrelated observation: synthseg on Linux can fail with oneDNN's CPU allocator (`mklcpu`) limited to physical RAM. It is not specific to Apple Silicon.
- Minor, noticed on the way: `python/requirements-build.darwin_arm64-py39.txt` (TF 2.19, metal 1.2.0) does not match what the 8.1.0 package actually ships (py3.8, TF 2.13, metal 1.0.1), and `python/CMakeLists.txt` points `APPLE_ARM64` to `requirements-build.arm_x86_64-py39.txt`, which does not exist.

## Proposal

If you agree, I'll open a PR with:

1. The `mri_synthstrip` slab-conv patch (already done and verified).
2. Hiding all TF GPUs when CPU is requested in `mri_synthmorph` and `mri_synthseg`.
3. Optionally, a shared helper for the remaining TF tools, and a shared `conv3d` wrapper for the PyTorch ones.

Questions: do you prefer tool-by-tool changes or a shared helper? And is removing/disabling `tensorflow-metal` in the darwin_arm64 package something you would consider?
