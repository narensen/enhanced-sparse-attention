# Enhanced Sparse Attention

This repository holds `main/SA.py`, a PyTorch multi-head self-attention block for `(B, C, H, W)` feature maps, and `main/train.py`, a CIFAR-10 classifier that puts one such block after two conv layers.
**The current `main/SA.py` (since `444a2fa`, 2024-11-11) cannot run:** `EnhancedSparseAttention.__init__` contains only the comment `# [Previous initialization code remains the same]`, so the projections, norms and buffers it uses in `forward` are never created. The last complete version is `Sparse-UNet/models/SA.py` at commit `5f4974a` (random-mask sparse attention, no CUDA kernel).

## What the code contains

```text
x (B, C, H, W)
  -> + learnable positional embedding            (attribute never created)
  -> 1x1 conv Q, K, V -> reshape (B, heads, L=H*W, head_dim)
  -> attention:
       try:  sparse_attention_cuda.forward(q, k, v, mask)   CUDA kernel, loaded by load_inline at import
       except: _compute_attention(q, k, v, mask, rel_pos)   PyTorch path (method missing)
  -> reshape (B, C, H, W) -> out_proj -> (residual +) LayerNorm
```

| File | What it implements |
| --- | --- |
| [`main/SA.py`](main/SA.py) | CUDA kernel source (lines 13–114), `load_inline` build at import (lines 117–123), `SparsityPattern` enum, `EnhancedSparseAttention.forward`, stats/pruning/visualisation methods, local-window mask and 2D relative-position helpers. |
| [`main/train.py`](main/train.py) | `ImageClassifier` (conv 3->64, conv 64->128, axial sparse attention, global average pool, linear 10), Adam + `ReduceLROnPlateau`, 10 epochs on CIFAR-10, saves `model.pth` and two PNG plots. |
| [`LICENSE`](LICENSE) | MIT. |

### CUDA kernel, as written

- Grid `(B, H)`, one thread per query position, `threads = L`. `L` must be at most 1,024, the CUDA limit on threads per block.
- Dynamic shared memory is `sizeof(float) * L * (D + L)`. For `L = 1024` that is over 4 MB, above the per-block shared-memory limit on current GPUs.
- Each thread loops over all `L` keys and sets masked scores to `-1e9`. Masked positions are still computed, so the kernel does dense `O(L^2)` work.
- There is no backward kernel, and relative-position bias is not passed to the kernel.
- Errors from the kernel call are caught by a bare `except:` and fall through to the PyTorch path.

## Benchmark

The previous README listed this table:

| Sparsity Pattern | Memory Usage | Forward Time | Backward Time |
| --- | --- | --- | --- |
| Dense | 1.00x | 1.00x | 1.00x |
| Random (50%) | 0.52x | 0.48x | 0.51x |
| Block | 0.31x | 0.29x | 0.33x |
| Axial | 0.25x | 0.22x | 0.24x |
| Longformer | 0.28x | 0.26x | 0.29x |

These numbers cannot be reproduced or checked from the repository: there is no benchmark script, no recorded hardware, input shape, batch size or commit, and the module does not currently instantiate. They are kept here only as a record of what was claimed.

## Running

```bash
git clone https://github.com/narensen/enhanced-sparse-attention && cd enhanced-sparse-attention
pip install torch torchvision matplotlib seaborn numpy   # no requirements.txt is committed
cd main && python train.py                              # currently fails; see below
```

Observed during this audit on a CPU-only machine (torch 2.16.0+cpu, Python 3.13): `import SA` fails at module load, because the extension is built at import time even without a GPU. Without `ninja` it raises `RuntimeError: Ninja is required to load C++ extensions`; with `ninja` installed it raises `OSError: CUDA_HOME environment variable is not set`. After the constructor is restored, `EnhancedSparseAttention(...)` would still fail on the missing attributes listed below.

## Core Guarantees & Known Limits

- **Nothing is enforced or tested.** There are no tests, no CI and no pinned dependencies.
- **Missing constructor state.** These `self` attributes are read but never assigned: `query`, `key`, `value`, `out_proj`, `norm`, `head_dim`, `learnable_pos`, `rel_pos_enc`, `attention_stats`, `attention_maps`. The methods `_compute_attention`, `_generate_sparsity_mask` and `_get_relative_positions` are called but not defined. `analyze_head_importance` annotates `Dict`, which is not imported.
- **Constructor arguments are ignored.** `skip_connection`, `use_relative_pos`, `max_relative_positions`, `use_learnable_pos`, `kernel_size`, `dropout` and `attention_ratio` are accepted but never stored.
- **Documented API does not exist.** The previous README imported `sparse_attention` and `sparse_attention.utils.visualize_attention_patterns`, and passed `use_cuda_kernel=`; none of these exist. The module is `main/SA.py`, and there is no switch to disable the CUDA attempt.
- **Tracked build artifact.** `main/__pycache__/SA.cpython-312.pyc` is committed; its bytecode shows the same empty `__init__`.

## Restoring a runnable version

The constructor body from `5f4974a` can be recovered with:

```bash
git show 5f4974a:Sparse-UNet/models/SA.py
```

It defines `query`, `key`, `value`, `out_proj`, `norm`, `dropout` and a random Bernoulli mask, but not the positional encodings, stats or the three helper methods the current `forward` calls, so those would also need to be rewritten.

## Citation

```bibtex
@misc{enhanced-sparse-attention,
  author = {Naren Sengodan},
  title = {Enhanced Sparse Attention},
  year = {2024},
  howpublished = {\url{https://github.com/narensen/enhanced-sparse-attention}}
}
```

## License

MIT, see [LICENSE](LICENSE).
