"""Numerical parity and prefix-cache tests for OrigoCPUQ8Runtime vs reference PrimeLM."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from primelm import PrimeLM, initialize, tiny  # noqa: E402
from primepost.cpu_q8 import HAS_NUMBA, OrigoCPUQ8Runtime  # noqa: E402

pytestmark = pytest.mark.skipif(not HAS_NUMBA, reason="numba not installed")


def _build_tiny_d0_gen7() -> PrimeLM:
    torch.manual_seed(42)
    c = tiny("d0", sliding_window=6, global_every=2, n_dense_layers=1, n_shared_experts=1)
    m = PrimeLM(c)
    initialize(m, 42)
    with torch.no_grad():
        for name, p in m.named_parameters():
            if "norm" in name:
                p.add_(0.1 * torch.randn_like(p))
        for blk in m.blocks:
            if hasattr(blk.ffn, "route_bias"):
                blk.ffn.route_bias.copy_(0.05 * torch.randn_like(blk.ffn.route_bias))
    return m.eval()


def test_q8_runtime_matches_reference_logits_and_sliding_window():
    m = _build_tiny_d0_gen7()
    c = m.config
    g = torch.Generator().manual_seed(7)
    seq = torch.randint(10, c.vocab_size, (1, 14), generator=g)
    seq[0, 0] = c.doc_start_id

    with torch.inference_mode():
        ref_logits = m(seq)["logits"][0].float().numpy()  # [14, V]

    rt = OrigoCPUQ8Runtime(m, max_seq_len=32, num_threads=2)
    q8_logits = np.stack([rt.step(int(t), compute_logits=True) for t in seq[0].tolist()], axis=0)

    # Check cosine similarity at every position (including past sliding_window=6)
    for pos in range(seq.shape[1]):
        a = ref_logits[pos]
        b = q8_logits[pos]
        cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
        assert cos > 0.999, f"pos={pos} cosine={cos}"
        assert int(np.argmax(a)) == int(np.argmax(b)), f"pos={pos} argmax mismatch"


def test_q8_runtime_prefill_and_truncate_prefix_reuse():
    m = _build_tiny_d0_gen7()
    c = m.config
    g = torch.Generator().manual_seed(9)
    seq = torch.randint(10, c.vocab_size, (1, 12), generator=g)[0].tolist()
    seq[0] = c.doc_start_id

    rt = OrigoCPUQ8Runtime(m, max_seq_len=32, num_threads=2)
    full_last = rt.prefill(seq)
    assert rt.length == len(seq)

    # Truncate to prefix length 5 and replay suffix; final logits must match bit-for-bit (or <1e-5)
    rt.truncate(5)
    replayed_last = rt.prefill(seq[5:])
    assert np.allclose(full_last, replayed_last, atol=1e-5)
