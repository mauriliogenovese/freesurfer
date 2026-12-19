
FreeSurfer: freesurfer-linux-ubuntu24_x86_64-8.2.0-20260314-d932c45   x86_64, 4 cores, 15 GB RAM, 4 threads
onednn    = normal CPU run (oneDNN convolutions, fspylegacy.cpu_conv3d inactive)
no-onednn = oneDNN disabled: 3D convolutions through fspylegacy.cpu_conv3d (macOS arm64 path)

| Tool               | oneDNN time | oneDNN RAM | no-oneDNN time | no-oneDNN RAM | Comparison of outputs                                                                                                     |
|--------------------|-------------|------------|----------------|---------------|---------------------------------------------------------------------------------------------------------------------------|
| mri_synthstrip     | 13 s        | 5.6 GB     | 65 s           | 4.4 GB        | 2/2 files identical                                                                                                       |
| mri_pglands_seg    | 4 s         | 0.9 GB     | 8 s            | 3.2 GB        | 1/1 files identical                                                                                                       |
| mris_estimate_wm   | 34 s        | 5.9 GB     | 44 s           | 4.9 GB        | 0/1 files identical; sd/fsavg/surf/lh.white.topofit: max vertex distance 1.0e-03 mm                                       |
| dsurffe fit-cortex | 31 s        | 5.6 GB     | 45 s           | 5.4 GB        | 0/2 files identical; cortex-ext-lh.srf: max vertex distance 5.1e-04 mm; cortex-int-lh.srf: max vertex distance 2.5e-04 mm |

Details: /home/runner/work/_temp/tt/equiv/runs.csv, /home/runner/work/_temp/tt/equiv/compare_details.csv, logs in /home/runner/work/_temp/tt/equiv/logs/
