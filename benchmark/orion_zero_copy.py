"""FP16 MLP: normal persistent upload versus Vulkan-owned mapped / imported host storage."""
import argparse
import gc
import json
import statistics
import time

import torch
import torchvulkan as v

p = argparse.ArgumentParser()
p.add_argument("--mode", choices=["baseline", "mapped", "external", "all"], default="all")
p.add_argument("--layers", type=int, default=50)
p.add_argument("--hidden", type=int, default=5376)
p.add_argument("--ffn", type=int, default=16384)
p.add_argument("--tokens", type=int, default=12)
a = p.parse_args()
assert a.layers > 0
torch.manual_seed(7)
torch.set_num_threads(4)
v.set_device(0)
dev = torch.device("vulkan:0")
print("Torch", torch.__version__, "TorchVulkan", v.__version__, "GPU", v.get_device_name(), flush=True)
# Two deterministic FP16 banks to ensure the actual storage changes between layers.
shape1 = (a.ffn, a.hidden)
shape2 = (a.hidden, a.ffn)
# Scale by input width, so errors remain comparable after two matmuls.
banks = [(torch.randn(shape1, dtype=torch.float16).mul_(a.hidden ** -0.5),
          torch.randn(shape2, dtype=torch.float16).mul_(a.ffn ** -0.5)) for _ in range(2)]
x = torch.randn((a.tokens, a.hidden), dtype=torch.float16)
gx = x.to(dev)
refs = []
def mlp(x, w1, w2):
    return torch.nn.functional.linear(torch.nn.functional.silu(torch.nn.functional.linear(x, w1)), w2)
with torch.inference_mode():
    refs = [mlp(x.float(), b[0].float(), b[1].float()) for b in banks]
    def run(mode):
        print("MODE", mode, flush=True)
        if mode == "baseline":
            weights = [torch.empty(s, dtype=torch.float16, device=dev) for s in (shape1, shape2)]
        else:
            weights = [v.orion_empty(s, dtype=torch.float16, device=0, mode=mode) for s in (shape1, shape2)]
        def fill(i):
            for dst, src in zip(weights, banks[i % 2]):
                if mode == "baseline":
                    dst.copy_(src)
                else:
                    alias = v.orion_host_view(dst)
                    alias.copy_(src)  # one explicit CPU write to the final Vulkan allocation
                    del alias            # release the exclusive lease before dispatch
            v.synchronize()
        # Warm up shader pipelines and verify both weight banks, including changed weights.
        for i in range(2):
            fill(i)
            result = mlp(gx, *weights)
            v.synchronize()
            got = result.cpu().float()
            torch.testing.assert_close(got, refs[i], rtol=0.035, atol=0.006)
        v.reset_peak_memory_stats()
        loads, computes = [], []
        for i in range(a.layers):
            t = time.perf_counter()
            fill(i)
            mid = time.perf_counter()
            out = mlp(gx, *weights)
            v.synchronize()
            end = time.perf_counter()
            loads.append(mid - t)
            computes.append(end - mid)
            torch.testing.assert_close(out.cpu().float(), refs[i % 2], rtol=0.035, atol=0.006)
            print(f"{i+1:02d}/{a.layers} fill={loads[-1]:.4f}s compute={computes[-1]:.4f}s", flush=True)
        info = [v.orion_info(w) for w in weights] if mode != "baseline" else []
        if info:
            assert all(d["host_visible"] and d["host_coherent"] and d["transfer_bytes_into_storage"] == 0 for d in info), info
        print(json.dumps(dict(status="PASS", mode=mode, fill_median=statistics.median(loads), compute_median=statistics.median(computes),
                              fill_total=sum(loads), compute_total=sum(computes), peak_mib=v.max_memory_allocated()/2**20, buffers=info)), flush=True)
    for mode in (["baseline", "mapped", "external"] if a.mode == "all" else [a.mode]):
        run(mode)
        gc.collect()
        v.synchronize()
        v.empty_cache()
