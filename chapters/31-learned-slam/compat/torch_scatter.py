"""ch31 stand-in for the two torch_scatter functions DPVO calls (scatter_sum, scatter_softmax).

torch_scatter is not installed and the owner's rule allows no installs, so this file supplies them from torch's own
index_add_ and scatter_reduce. Only the case DPVO uses is supported: a 1-D index along `dim`; anything else raises.
Checked against a Python loop in chapters/31-learned-slam/validate.py (check S1); build and use: chapters/31-learned-slam/compat/README.txt.
"""
import torch


def _check(src, index, dim):
    dim = dim % src.dim()
    if index.dim() != 1 or index.numel() != src.shape[dim]:
        raise NotImplementedError(f"ch31 torch_scatter shim: 1-D index along dim only, got {tuple(index.shape)} for {tuple(src.shape)} dim {dim}")
    return dim


def scatter_sum(src, index, dim=-1, out=None, dim_size=None):
    dim = _check(src, index, dim)
    if out is not None:
        raise NotImplementedError("ch31 torch_scatter shim: out= is not supported")
    n = int(index.max()) + 1 if dim_size is None else dim_size
    shape = list(src.shape)
    shape[dim] = n
    return torch.zeros(shape, dtype=src.dtype, device=src.device).index_add_(dim, index, src)


def scatter_softmax(src, index, dim=-1, dim_size=None):
    # same steps as torch_scatter.composite.scatter_softmax: subtract the group max, exp, divide by the group sum
    dim = _check(src, index, dim)
    n = int(index.max()) + 1 if dim_size is None else dim_size
    shape = list(src.shape)
    shape[dim] = n
    view = [1] * src.dim()
    view[dim] = -1
    idx = index.view(view).expand_as(src)
    mx = torch.full(shape, float("-inf"), dtype=src.dtype, device=src.device).scatter_reduce(dim, idx, src, "amax", include_self=True)
    e = (src - mx.gather(dim, idx)).exp()
    s = scatter_sum(e, index, dim, dim_size=n)
    return e / s.gather(dim, idx)
