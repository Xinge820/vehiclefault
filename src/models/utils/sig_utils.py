import time
import math
import numpy as np
import torch
from torch.utils.data import DataLoader
from datasets import *
import signatory

def _sig_streamed_gpu(data: torch.Tensor, depth: int) -> torch.Tensor:
    """
    Compute streamed (prefix) signatures on GPU using signatory.
    Returns a tensor of shape (B, T, D), where each time step t contains the signature
    of the prefix data[:, :t+1, :]. For t < 1 (i.e., length < 2), returns zeros.
    """
    assert data.dim() == 3, f"_sig_streamed_gpu expects (B, T, F), got {tuple(data.shape)}"
    B, T, F = data.shape
    D = signature_channels(F, depth)
    device = data.device
    dtype = data.dtype
    out_list = []
    for t in range(T):
        # signature requires at least two points along the path
        if t + 1 < 2:
            out_list.append(torch.zeros(B, D, device=device, dtype=dtype))
        else:
            out_list.append(signatory.signature(data[:, : (t + 1), :], depth))
    return torch.stack(out_list, dim=1)  # (B, T, D)

def _sig_windows_gpu(data: torch.Tensor, depth: int) -> torch.Tensor:
    """
    Compute signatures per window for non-overlapping segments on GPU.
    Input: data of shape (B, W, L, F)
    Output: signatures of shape (B, W, D)
    """
    assert data.dim() == 4, f"_sig_windows_gpu expects (B, W, L, F), got {tuple(data.shape)}"
    B, W, L, F = data.shape
    D = signature_channels(F, depth)
    flat = data.reshape(B * W, L, F)
    # Ensure minimally valid length for signature: if L < 2, pad by repeating the last point
    if L < 2:
        last = flat[:, -1:, :]
        flat = torch.cat([flat, last], dim=1)
    sig = signatory.signature(flat, depth)  # (B*W, D)
    return sig.view(B, W, D)

def _ensure_min_len(seg: torch.Tensor) -> torch.Tensor:
    # Ensure segment length >= 2 along dim=1
    if seg.size(1) >= 2:
        return seg
    # If only one step, repeat it once
    return torch.cat([seg, seg[:, -1:, :]], dim=1)

def apply_signatures(data, args, x, device):
    """Apply signature transforms based on args settings."""
    if not args.stack:
        # Single view
        if args.overlapping_sigs:
            if args.univariate:
                return Signature_overlapping_univariate(data, args.sig_level, args.sig_win_len, device)
            return (Signature_overlapping_irreg(data, args.sig_level, args.num_windows, x, device)
                    if args.irreg else Signature_overlapping(data, args.sig_level, args.sig_win_len, device))
        else:
            if args.univariate:
                return Signature_nonoverlapping_univariate(data, args.sig_level, args.sig_win_len, device)
            return (Signature_nonoverlapping_irreg(data, args.sig_level, args.num_windows, x, device)
                    if args.irreg else Signature_nonoverlapping(data, args.sig_level, args.sig_win_len, device))
    else:
        # Stacked: concatenate overlapping and non-overlapping views
        if args.univariate:
            s1 = Signature_nonoverlapping_univariate(data, args.sig_level, args.sig_win_len, device)
            s2 = Signature_overlapping_univariate(data, args.sig_level, args.sig_win_len, device)
        else:
            if args.irreg:
                s1 = Signature_nonoverlapping_irreg(data, args.sig_level, args.num_windows, x, device)
                s2 = Signature_overlapping_irreg(data, args.sig_level, args.num_windows, x, device)
            else:
                s1 = Signature_nonoverlapping(data, args.sig_level, args.sig_win_len, device)
                s2 = Signature_overlapping(data, args.sig_level, args.sig_win_len, device)
        return torch.cat((s1, s2), dim=2)

# Signature functions

def Signature_overlapping_univariate(data, depth, win_len, device):
    """GPU streamed signatures on each channel separately; pick every win_len step (offset win_len-2)."""
    # data: (B, T, F) on any device; move to desired device and dtype
    data = data.to(device)
    B, T, F = data.shape
    outs = []
    for i in range(F):
        sig_stream = _sig_streamed_gpu(data[:, :, i:i+1], depth)  # (B, T, D1)
        indices = torch.arange(max(0, win_len - 2), T, win_len, device=device)
        outs.append(sig_stream.index_select(dim=1, index=indices))  # (B, Nw, D1)
    return torch.cat(outs, dim=2).float()


def Signature_nonoverlapping_univariate(data, depth, win_len, device):
    """GPU non-overlapping signatures on each channel separately."""
    data = data.to(device)
    B, T, F = data.shape
    n_windows = T // win_len
    if n_windows == 0:
        return torch.zeros(B, 0, signature_channels(1, depth) * F, device=device)
    data_ = data[:, : n_windows * win_len, :].reshape(B, n_windows, win_len, F)
    outs = []
    for i in range(F):
        segs = data_[:, :, :, i:i+1]  # (B, W, L, 1)
        outs.append(_sig_windows_gpu(segs, depth))  # (B, W, D1)
    return torch.cat(outs, dim=2).float()


def Signature_overlapping(data, depth, win_len, device):
    """GPU streamed signatures on full multivariate path; pick every win_len step (offset win_len-2)."""
    data = data.to(device)
    B, T, F = data.shape
    sig_stream = _sig_streamed_gpu(data, depth)  # (B, T, D)
    indices = torch.arange(max(0, win_len - 2), T, win_len, device=device)
    return sig_stream.index_select(dim=1, index=indices).float()


def Signature_overlapping_irreg(data, depth, num_windows, x, device):
    """GPU streamed signatures on irregularly sampled data; pick indices by x-based steps."""
    data = data.to(device)
    B, T, F = data.shape
    sig_stream = _sig_streamed_gpu(data, depth)  # (B, T, D)
    x = torch.as_tensor(x, device=device, dtype=torch.float64)
    steps = torch.linspace(0.0, float(x.max()), steps=num_windows + 1, device=device, dtype=torch.float64)[1:]
    # for each step, find the rightmost index where x[idx] <= step
    indices = []
    for s in steps.tolist():
        idx = int(torch.searchsorted(x, torch.tensor(s, device=device, dtype=torch.float64)).item()) - 1
        idx = max(1, min(idx, T - 1))  # clamp and ensure at least length 2
        indices.append(idx)
    indices = torch.tensor(indices, device=device, dtype=torch.long)
    return sig_stream.index_select(dim=1, index=indices).float()


def Signature_nonoverlapping(data, depth, win_len, device):
    """GPU non-overlapping signatures on full multivariate path."""
    data = data.to(device)
    B, T, F = data.shape
    n_windows = T // win_len
    if n_windows == 0:
        return torch.zeros(B, 0, signature_channels(F, depth), device=device)
    reshaped = data[:, : n_windows * win_len, :].reshape(B, n_windows, win_len, F)
    return _sig_windows_gpu(reshaped, depth).float()


def Signature_nonoverlapping_irreg(data, depth, num_windows, x, device):
    """GPU non-overlapping signatures on irregularly sampled data."""
    data = data.to(device)
    B, T, F = data.shape
    D = signature_channels(F, depth)
    x = torch.as_tensor(x, device=data.device, dtype=torch.float64)
    step = float(x.max()) / float(num_windows)
    # boundaries in terms of indices
    boundaries = [0] + [int(torch.searchsorted(x, torch.tensor(step * i, device=x.device, dtype=torch.float64)).item())
                        for i in range(1, num_windows + 1)]
    seg_sigs = []
    for i in range(len(boundaries) - 1):
        b0, b1 = boundaries[i], boundaries[i + 1]
        seg = data[:, b0:b1, :]  # (B, Li, F)
        seg = _ensure_min_len(seg)
        sig_i = signatory.signature(seg, depth)  # (B, D)
        seg_sigs.append(sig_i.unsqueeze(1))  # (B, 1, D)
    return torch.cat(seg_sigs, dim=1).to(device).float()  # (B, W, D)


def signature_channels(channels: int, depth: int, scalar_term: bool = False) -> int:
    """
    Computes the number of output channels for a signature call.

    Args:
        channels (int): Number of input channels.
        depth (int): Depth of the signature computation.
        scalar_term (bool): Whether to include the constant scalar term.

    Returns:
        int: Total number of output channels.
    """
    result = sum(channels**d for d in range(1, depth + 1))
    if scalar_term:
        result += 1
    return result
