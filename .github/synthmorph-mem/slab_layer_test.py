"""Bitwise test of conv3d_slabs (from a mri_synthstrip script) against Conv3d.

Usage: slab_layer_test.py <mri_synthstrip script>
"""
import runpy, sys
import torch

slabs = runpy.run_path(sys.argv[1], run_name='slab_layer_test')['conv3d_slabs']
torch.manual_seed(0)
print('torch', torch.__version__, 'mkldnn available', torch.backends.mkldnn.is_available())
default_threads = torch.get_num_threads()
print('threads,cin,cout,shape,max_bytes,slab_depth,equal_nomkldnn,maxdiff_nomkldnn,equal_default,maxdiff_default')
fails = {}
for threads, cin, cout in [(t, i, o) for t in (default_threads, 1) for i, o in [(1, 16), (16, 16), (32, 16), (64, 64), (16, 1)]]:
    torch.set_num_threads(threads)
    fails.setdefault(threads, 0)
    for shape in [(37, 20, 23), (64, 64, 64), (96, 80, 72)]:
        conv = torch.nn.Conv3d(cin, cout, 3, 1, 1)
        x = torch.rand(1, cin, *shape) * 4 - 1
        col = 27 * cin * shape[1] * shape[2] * 4
        with torch.no_grad():
            torch.backends.mkldnn.enabled = True
            ref_default = conv(x)
            torch.backends.mkldnn.enabled = False
            ref = conv(x)
            for depth in [1, 2, 5, 16, shape[0] - 1]:
                y = slabs(conv, x, max_bytes=depth * col)
                eq = torch.equal(y, ref)
                fails[threads] += not eq
                print(f'{threads},{cin},{cout},{"x".join(map(str, shape))},{depth * col},{depth},{eq},'
                      f'{(y - ref).abs().max().item():.3g},{torch.equal(y, ref_default)},'
                      f'{(y - ref_default).abs().max().item():.3g}')
torch.backends.mkldnn.enabled = True
for t, n in fails.items():
    print(f'RESULT layer test, {t} threads:', 'all bitwise equal' if not n else f'{n} of 75 NOT bitwise equal')
