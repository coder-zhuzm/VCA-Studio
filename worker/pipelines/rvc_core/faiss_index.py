"""FAISS `.index` builder and retrieval for RVC v2 (768-dim, Red Line #5)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable

import faiss
import numpy as np

from .features import FEATURE_DIM

LogFn = Callable[[str], None]


def _limit_faiss_threads() -> None:
    try:
        faiss.omp_set_num_threads(min(4, os.cpu_count() or 4))
    except Exception:
        pass


def _vectorized_retrieve(
    index: Any,
    q: np.ndarray,
    *,
    index_rate: float,
    k: int,
) -> tuple[np.ndarray, int]:
    """Fast C++ batch search + batch reconstruct (avoids Python per-frame loops)."""
    rate = float(np.clip(index_rate, 0.0, 1.0))
    if rate <= 0.0 or index.ntotal == 0:
        return q, 0
    k_eff = max(1, min(int(k), int(index.ntotal)))
    dists, indices = index.search(q, k_eff)
    # Match official RVC v2 inverse-square distance weighting
    weights = np.square(1.0 / np.maximum(dists, 1e-6))
    weights /= np.sum(weights, axis=1, keepdims=True)

    valid_mask = indices >= 0
    safe_ids = np.where(valid_mask, indices, 0).astype(np.int64)
    try:
        flat_vecs = index.reconstruct_batch(safe_ids.ravel())
        vecs = flat_vecs.reshape(q.shape[0], k_eff, q.shape[1])
        w = np.where(valid_mask, weights, 0.0).astype(np.float32)[:, :, None]
        retrieved = np.sum(vecs * w, axis=1)
    except Exception:
        retrieved = np.zeros_like(q)
        for row_i in range(q.shape[0]):
            acc = np.zeros(q.shape[1], dtype=np.float32)
            for j in range(k_eff):
                vid = int(indices[row_i, j])
                if vid >= 0:
                    acc += float(weights[row_i, j]) * index.reconstruct(vid)
            retrieved[row_i] = acc

    blended = (rate * retrieved + (1.0 - rate) * q).astype(np.float32)
    return blended, k_eff


def build_faiss_index(
    feature_arrays: list[np.ndarray],
    output_index_path: Path | str,
    *,
    expected_dim: int = FEATURE_DIM,
) -> dict[str, Any]:
    """Train and save a real FAISS `.index` file from 768-dim training feature arrays."""
    if not feature_arrays:
        raise ValueError("无法构建 FAISS 索引：特征列表为空。")

    stacked = np.ascontiguousarray(np.concatenate(feature_arrays, axis=0), dtype=np.float32)
    if stacked.ndim != 2 or stacked.shape[1] != expected_dim:
        raise ValueError(f"FAISS 特征维度不匹配：期望 {expected_dim}，实际 {stacked.shape}")

    n_vectors, dim = stacked.shape
    out_path = Path(output_index_path).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    _limit_faiss_threads()
    if n_vectors >= 256:
        n_ivf = min(int(16 * np.sqrt(n_vectors)), max(1, n_vectors // 39))
        n_ivf = max(4, min(n_ivf, 2048))
        quantizer = faiss.IndexFlatL2(dim)
        index = faiss.IndexIVFFlat(quantizer, dim, n_ivf, faiss.METRIC_L2)
        index.train(stacked)
        index.add(stacked)
        index.make_direct_map()
        index_type = f"IVF{n_ivf},Flat"
    else:
        index = faiss.IndexFlatL2(dim)
        index.add(stacked)
        index_type = "FlatL2"

    # Use Python Unicode I/O + faiss.serialize_index to support Chinese/space paths on Windows
    data = faiss.serialize_index(index)
    out_path.write_bytes(data.tobytes())
    return {
        "index_path": str(out_path),
        "index_type": index_type,
        "num_vectors": int(n_vectors),
        "dim": int(dim),
    }


def retrieve_with_faiss_index(
    features: np.ndarray,
    index_path: Path | str,
    *,
    index_rate: float = 0.70,
    k: int = 8,
    expected_dim: int = FEATURE_DIM,
    log_fn: LogFn | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Blend query features with nearest neighbors retrieved from FAISS `.index`.

    Enforces Red Line #5: verifies feature dim == 768 and logs index path & dimension.
    """
    idx_file = Path(index_path).expanduser().resolve()
    if not idx_file.is_file():
        raise FileNotFoundError(f"FAISS 索引文件不存在: {idx_file}")

    q = np.ascontiguousarray(features, dtype=np.float32)
    if q.ndim != 2 or q.shape[1] != expected_dim:
        raise ValueError(f"推理特征维度错误：期望 {expected_dim}，实际 {q.shape}")

    _limit_faiss_threads()
    # Use Python Unicode I/O + faiss.deserialize_index to support Chinese/space paths on Windows
    raw_bytes = np.frombuffer(idx_file.read_bytes(), dtype=np.uint8)
    index = faiss.deserialize_index(raw_bytes)
    if index.d != expected_dim:
        raise ValueError(
            f"FAISS 索引维度与 RVC v2 不匹配：索引维度={index.d}，期望={expected_dim} ({idx_file})"
        )

    if hasattr(index, "nprobe"):
        index.nprobe = min(16, max(1, getattr(index, "nlist", 1)))
    if hasattr(index, "make_direct_map"):
        index.make_direct_map()

    if log_fn:
        log_fn(
            f"[FAISS] 已加载索引 {idx_file} | 维度校验通过 dim={index.d} | 向量数={index.ntotal} | index_rate={index_rate:.2f}"
        )

    rate = float(np.clip(index_rate, 0.0, 1.0))
    if rate <= 0.0 or index.ntotal == 0:
        return q, {"index_path": str(idx_file), "dim": int(index.d), "ntotal": int(index.ntotal), "applied": False}

    blended, k_eff = _vectorized_retrieve(index, q, index_rate=rate, k=k)
    return blended, {
        "index_path": str(idx_file),
        "dim": int(index.d),
        "ntotal": int(index.ntotal),
        "k": k_eff,
        "index_rate": rate,
        "applied": True,
    }


def retrieve_batch_with_faiss_index(
    feature_list: list[np.ndarray],
    index_path: Path | str,
    *,
    index_rate: float = 0.70,
    k: int = 8,
    expected_dim: int = FEATURE_DIM,
    log_fn: LogFn | None = None,
) -> tuple[list[np.ndarray], dict[str, Any]]:
    """Load FAISS `.index` ONCE and run vectorized retrieval across a batch of clips."""
    if not feature_list:
        return [], {"applied": False}
    idx_file = Path(index_path).expanduser().resolve()
    if not idx_file.is_file():
        raise FileNotFoundError(f"FAISS 索引文件不存在: {idx_file}")

    _limit_faiss_threads()
    raw_bytes = np.frombuffer(idx_file.read_bytes(), dtype=np.uint8)
    index = faiss.deserialize_index(raw_bytes)
    if index.d != expected_dim:
        raise ValueError(
            f"FAISS 索引维度与 RVC v2 不匹配：索引维度={index.d}，期望={expected_dim} ({idx_file})"
        )
    if hasattr(index, "nprobe"):
        index.nprobe = min(16, max(1, getattr(index, "nlist", 1)))
    if hasattr(index, "make_direct_map"):
        index.make_direct_map()

    if log_fn:
        log_fn(
            f"[FAISS] 批量加载索引 {idx_file} | 维度校验通过 dim={index.d} | 向量数={index.ntotal} | 片段数={len(feature_list)}"
        )

    rate = float(np.clip(index_rate, 0.0, 1.0))
    if rate <= 0.0 or index.ntotal == 0:
        return feature_list, {"index_path": str(idx_file), "dim": int(index.d), "ntotal": int(index.ntotal), "applied": False}

    out_list: list[np.ndarray] = []
    k_eff = 0
    for feat in feature_list:
        q = np.ascontiguousarray(feat, dtype=np.float32)
        blended, k_eff = _vectorized_retrieve(index, q, index_rate=rate, k=k)
        out_list.append(blended)
    return out_list, {
        "index_path": str(idx_file),
        "dim": int(index.d),
        "ntotal": int(index.ntotal),
        "k": k_eff,
        "index_rate": rate,
        "applied": True,
    }
