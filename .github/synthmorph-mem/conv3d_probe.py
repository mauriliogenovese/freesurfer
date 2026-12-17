"""Measure one 3x3x3 Conv3d forward pass (time, peak RSS).

Usage: conv3d_probe.py info
       conv3d_probe.py <device> <size> <cin> <cout> [channels_last] [nomkldnn]
"""
import resource, sys, time
import torch

if sys.argv[1] == 'info':
    print('torch', torch.__version__)
    print('mkldnn available', torch.backends.mkldnn.is_available())
    print('mps built', torch.backends.mps.is_built(), 'available', torch.backends.mps.is_available())
    print('num threads', torch.get_num_threads())
    print(torch.__config__.show())
    sys.exit(0)

dev, n, cin, cout = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
flags = sys.argv[5:]
if 'nomkldnn' in flags:
    torch.backends.mkldnn.enabled = False
conv = torch.nn.Conv3d(cin, cout, 3, padding=1)
x = torch.rand(1, cin, n, n, n)
if 'channels_last' in flags:
    conv = conv.to(memory_format=torch.channels_last_3d)
    x = x.contiguous(memory_format=torch.channels_last_3d)
conv, x = conv.to(dev), x.to(dev)
base = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
t = time.time()
try:
    with torch.no_grad():
        y = conv(x)
        if dev == 'mps':
            torch.mps.synchronize()
    status = 'ok'
except Exception as e:
    status = f'error: {type(e).__name__}: {e}'.replace(',', ';').splitlines()[0]
dt = time.time() - t
peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
unit = 1 if sys.platform == 'darwin' else 1024  # macOS: bytes, Linux: KiB
mb = lambda v: v * unit / 2**20
col_mb = 27 * cin * n**3 * 4 / 2**20
print(f'RESULT,{torch.__version__},{dev},{n},{cin},{cout},{"+".join(flags) or "-"},'
      f'{status},{dt:.2f},{mb(base):.0f},{mb(peak):.0f},{col_mb:.0f}')
