**Title:** Synth tools use much more memory on macOS Apple Silicon than on Linux / Intel macOS (tensorflow-metal and PyTorch without oneDNN)

## Summary

I noticed that the synth tools (`mri_synthmorph`, `mri_synthseg`, `mri_synthstrip`) use much more memory on macOS arm64 than on Linux or Intel macOS, and in some cases they run out of memory or never finish. Looking into it, I found two separate causes.

## 1. TensorFlow tools (`mri_synthmorph`, `mri_synthseg`)

The official 8.1.0 `darwin_arm64` fspython ships `tensorflow-metal`, so TensorFlow registers a Metal GPU and runs the models on it. Two consequences:

- The "CPU" options (`--cpu` in synthseg, omitting `-g` in synthmorph) only set `CUDA_VISIBLE_DEVICES`, which the Metal plugin ignores. The models still run on the GPU.
- On Metal, memory use is higher than on CPU (about 2x for synthmorph rigid/affine), and the larger models (synthmorph `joint`, synthseg) fail with a GPU out-of-memory error. Since memory is unified on Apple Silicon, this comes out of the same RAM, and I did not see any benefit from it in my tests.

If I hide the GPU from TensorFlow (`tf.config.set_visible_devices([], 'GPU')` before running the unchanged scripts), RAM use becomes aligned with Intel macOS / Linux and all runs complete.

The same `CUDA_VISIBLE_DEVICES` pattern is used in other TF tools (e.g. `mri_synthsr`, `mri_easyreg`, `mri_sclimbic_seg`), so they are probably affected too. I only checked this by reading the code.

## 2. PyTorch tools (`mri_synthstrip`)

The PyTorch wheels for macOS arm64 are built without oneDNN, so 3D convolutions on CPU fall back to a path that allocates a very large temporary buffer. `mri_synthstrip` reaches about 44 GB and gets killed, while on Linux/Intel it needs about 7.5 GB.

I have a small patch that computes these convolutions in slabs only when running on CPU without oneDNN, leaving every other path unchanged. In my tests the output is the same as the original and memory drops to a few GB. Other PyTorch tools with large 3D UNets are probably affected as well.

## Notes

- My tests ran on GitHub Actions runners (Linux, Intel macOS, and virtualized M1 with 7 GB of RAM), using the official 8.1.0 packages. I could not test on a physical Apple Silicon Mac, so confirmation from someone with one would be welcome.
- Scripts and raw results are on my fork: https://github.com/mauriliogenovese/freesurfer/tree/claude/focused-mendel-kbw0mt (see `ci-results/synthmorph-mem/README.md`).

## Proposal

If you agree, I can send a PR with:

1. The `mri_synthstrip` patch.
2. Hiding all TF GPUs when CPU is requested in `mri_synthmorph` and `mri_synthseg` (and possibly a shared helper for the other TF tools).

Would you prefer tool-by-tool changes or a shared helper? And would you consider removing or disabling `tensorflow-metal` in the darwin_arm64 package?

As things stand, the new deep-learning tools are practically unusable for Mac users: on a typical Apple Silicon laptop they either crash, get killed or swap for hours. Since a large share of the community works on Macs, fixing this would make a real difference to many people who currently cannot run these tools at all.
