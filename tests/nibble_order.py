import torch
from humming import ops
N, K = 64, 512
pk = torch.randint(0, 256, (N, K // 2), dtype=torch.uint8, device="cuda")
q_meta = torch.stack([pk & 0x0F, pk >> 4], -1).reshape(N, K)
w32 = pk.view(torch.int32)            # [N, K/8], little endian
q_hm = ops.unpack_weight(w32, 4, dtype=torch.uint8)
print("shape", tuple(q_hm.shape), "equal:", torch.equal(q_hm.to(torch.uint8), q_meta))
rp = ops.pack_weight(q_meta.to(torch.int32).contiguous(), 4)
print("pack roundtrip equal to view:", torch.equal(rp, w32))
