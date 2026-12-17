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
