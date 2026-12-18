"""Check fspylegacy.cpu_conv3d against torch's own conv3d on many configurations.

Usage: fspython -I cpu_conv3d_test.py <path to cpu_conv3d.py>
Prints one CSV line per case and a final RESULT line. With oneDNN available the
reference is computed with oneDNN disabled too (same slow_conv3d kernel), so
differences only come from the slab split.
"""
import importlib.util
import sys
import time

import torch

spec = importlib.util.spec_from_file_location('cpu_conv3d', sys.argv[1])
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

torch.backends.mkldnn.enabled = False
torch.manual_seed(0)
print('torch', torch.__version__, 'mkldnn available', torch.backends.mkldnn.is_available(),
      'threads', torch.get_num_threads())

# (name, input shape, out channels, kernel, stride, padding, dilation, groups)
cases = [
    ('k3_p1', (1, 8, 37, 20, 23), 6, 3, 1, 1, 1, 1),
    ('k3_p0', (1, 8, 37, 20, 23), 6, 3, 1, 0, 1, 1),
    ('k3_s2_p1', (1, 8, 37, 20, 23), 6, 3, 2, 1, 1, 1),
    ('k5_p2', (2, 4, 29, 18, 17), 5, 5, 1, 2, 1, 1),
    ('k3_d2_p2', (1, 4, 33, 21, 19), 4, 3, 1, 2, 2, 1),
    ('k1', (1, 16, 31, 20, 20), 7, 1, 1, 0, 1, 1),
    ('aniso_k311', (1, 6, 30, 20, 20), 6, (3, 1, 1), 1, (1, 0, 0), 1, 1),
    ('aniso_k113', (1, 6, 30, 20, 20), 6, (1, 1, 3), 1, (0, 0, 1), 1, 1),
    ('groups2', (1, 8, 30, 16, 16), 8, 3, 1, 1, 1, 2),
    ('depthwise', (1, 6, 30, 16, 16), 6, 3, 1, 1, 1, 6),
    ('k3_p1_s2_odd', (1, 3, 40, 15, 15), 4, 3, 2, 1, 1, 1),
    ('pad_gt_k', (1, 3, 20, 12, 12), 2, 3, 1, 3, 1, 1),
    ('valid_str', (1, 4, 25, 12, 12), 3, 3, 1, 'valid', 1, 1),
    ('same_k3', (1, 4, 21, 13, 11), 5, 3, 1, 'same', 1, 1),
    ('same_k5_qc', (1, 9, 24, 16, 16), 8, 5, 1, 'same', 1, 1),
    ('same_k4_even', (1, 3, 19, 10, 12), 4, 4, 1, 'same', 1, 1),
    ('same_aniso_dil', (1, 4, 23, 14, 13), 3, (4, 2, 3), 1, 'same', 2, 1),
    ('same_groups', (2, 6, 18, 9, 9), 6, (2, 3, 4), 1, 'same', 1, 3),
]

fails = 0
print('case,max_abs_diff,bitwise_equal,ref_s,slab_s')
for name, shape, cout, k, s, p, dil, g in cases:
    x = torch.randn(shape)
    ks = k if isinstance(k, tuple) else (k, k, k)
    wgt = torch.randn(cout, shape[1] // g, *ks)
    b = torch.randn(cout)
    t0 = time.time()
    ref = torch.conv3d(x, wgt, b, s, p, dil, g)
    t1 = time.time()
    # tiny budget: forces one or a few output planes per slab
    out = mod.conv3d_slabs(x, wgt, b, s, p, dil, g, max_bytes=1, conv=torch.conv3d)
    t2 = time.time()
    if out.shape != ref.shape:
        print(f'{name},shape {tuple(out.shape)} != {tuple(ref.shape)},False,,')
        fails += 1
        continue
    diff = (out - ref).abs().max().item()
    eq = torch.equal(out, ref)
    print(f'{name},{diff:.3g},{eq},{t1 - t0:.3f},{t2 - t1:.3f}')
    if diff > 1e-4 * max(1.0, ref.abs().max().item()):
        fails += 1

# The installed wrapper: nn.Conv3d with autograd, and F.conv3d under no_grad.
mod.limit_cpu_conv3d_memory(max_bytes=1)
import torch.nn.functional as F
net = torch.nn.Conv3d(4, 5, 3, padding=1)
x = torch.randn(1, 4, 21, 13, 11, requires_grad=True)
y = net(x)
y.sum().backward()
g_slab = x.grad.clone()
x.grad = None
y_ref = mod._original_conv3d(x, net.weight, net.bias, 1, 1, 1, 1)
y_ref.sum().backward()
d_fwd = (y - y_ref).abs().max().item()
d_grad = (g_slab - x.grad).abs().max().item()
print(f'nn.Conv3d_autograd,{max(d_fwd, d_grad):.3g},{torch.equal(y, y_ref)},,')
if max(d_fwd, d_grad) > 1e-4:
    fails += 1
with torch.no_grad():
    y = F.conv3d(x, net.weight, net.bias, padding=1)
print(f'F.conv3d_patched,{(y - y_ref).abs().max().item():.3g},{torch.equal(y, y_ref.detach())},,')
if torch.backends.mkldnn.is_available():
    torch.backends.mkldnn.enabled = True
    calls = []
    def rec(*a):
        calls.append(tuple(a[0].shape))
        return mod._original_conv3d(*a)
    with torch.no_grad():
        mod.conv3d_slabs(x, net.weight, None, 1, 1, 1, 1, max_bytes=1, conv=rec)
    print('oneDNN enabled: original conv3d called', len(calls), 'time(s) on', calls)
    fails += len(calls) != 1
print('RESULT', 'PASS' if fails == 0 else f'FAIL ({fails} cases)')
