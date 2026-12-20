"""紧凑向量缓存（npz/float32）：让常驻服务启动只读一次小文件，而不是 100MB JSON。

【为什么存在】原来 `load_store()` 每次启动都解析 `data/.embed_cache_api_1024.json`（103MB 文本），
  单用户 CLI 还能忍受；改成常驻服务/多用户后，每个进程解析大 JSON 既慢又占内存。
  实际 4543×1024 个 float32 只需要约 19MB。这里把它转成 npz：
    keys:    shape=(n,) 文本 MD5（与 Pipeline 检索用的 key 一致）
    vectors: shape=(n, dim) float32
【功能】
  - text_key(): 文本 → MD5（与向量缓存键一致）
  - save_vectors() / load_vectors(): npz 读写
  - validate_vectors(): 校验 index.jsonl 中每个 chunk 是否都有向量、维度一致
  - matrix_for_index(): 按 index.jsonl 行顺序返回 float32 矩阵，服务启动直接用
  - from-cache 命令行：把旧 JSON embedding 缓存 + index.jsonl 转成 vectors.npz
【使用方法】
  python -m rag_agent.vectors from-cache --index data/index.jsonl \
      --cache data/.embed_cache_api_1024.json --out data/vectors.npz
  python -m rag_agent.vectors validate --index data/index.jsonl --vectors data/vectors.npz
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def text_key(text: str) -> str:
    """【功能】文本 MD5 键；与旧 embedding 缓存和 Pipeline 的 cache key 口径一致"""
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def save_vectors(path: str | Path, keys: list[str], matrix: np.ndarray) -> None:
    """【功能】原子写入 npz（先写临时文件再 replace，避免读到半截文件）"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(matrix, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] != len(keys):
        raise ValueError(f"keys({len(keys)}) 与向量矩阵形状 {arr.shape} 不匹配")
    tmp = p.with_name(p.name + ".tmp")
    with tmp.open("wb") as fh:
        # 传文件句柄给 np.savez，避免 NumPy 自动追加 .npz 后缀写到别处
        np.savez(fh, keys=np.asarray(keys, dtype="U"), vectors=arr)
    tmp.replace(p)


def load_vectors(path: str | Path) -> dict[str, np.ndarray]:
    """【功能】读取 npz 为 {md5: float32 向量}；文件缺失/损坏直接抛错，不静默降级"""
    with np.load(Path(path), allow_pickle=False) as data:
        if "keys" not in data or "vectors" not in data:
            raise ValueError("vectors.npz 缺少 keys/vectors 字段")
        keys = [str(k) for k in data["keys"]]
        vecs = data["vectors"]
        if vecs.ndim != 2 or len(keys) != vecs.shape[0]:
            raise ValueError("vectors.npz 的 keys 与 vectors 数量/形状不一致")
        return {k: vecs[i] for i, k in enumerate(keys)}


def read_index_rows(index_path: str | Path) -> list[dict]:
    """【功能】读取 index.jsonl；空行忽略，坏行报出行号方便定位"""
    rows: list[dict] = []
    with Path(index_path).open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"index.jsonl 第 {lineno} 行不是合法 JSON") from exc
    return rows


def validate_vectors(index_path: str | Path, vectors_path: str | Path) -> dict:
    """
    【功能】校验索引与向量文件是否一一对应
    【返回】{chunks, unique_chunks, vectors, missing, dims, ok}
    【为什么这样写】服务只在 reload 时校验一次；缺向量必须拒绝加载，
      绝不能在用户请求里临时批量调 embedding API（会直接拖垮服务）
    """
    rows = read_index_rows(index_path)
    keys = [text_key(str(r.get("text") or "")) for r in rows]
    unique = list(dict.fromkeys(keys))
    vec_map = load_vectors(vectors_path)
    missing = [k for k in unique if k not in vec_map]
    dims = sorted({int(v.shape[0]) for v in vec_map.values()})
    return {
        "chunks": len(rows),
        "unique_chunks": len(unique),
        "vectors": len(vec_map),
        "missing": missing,
        "dims": dims,
        "ok": not missing,
    }


def matrix_for_index(index_path: str | Path, vectors_path: str | Path) -> tuple[np.ndarray, list[dict], int]:
    """
    【功能】按 index.jsonl 行顺序返回 (矩阵, 行数据, 维度)，供常驻服务直接加载
    【为什么这样写】一次性建矩阵，运行期不再逐条查找 dict；
      同时校验缺失向量与维度一致性，避免半残索引上线
    """
    rows = read_index_rows(index_path)
    key_index: dict[str, int] = {}
    vec_map = load_vectors(vectors_path)
    missing: list[str] = []
    order: list[int] = []
    for r in rows:
        k = text_key(str(r.get("text") or ""))
        if k in key_index:
            order.append(key_index[k])
            continue
        if k not in vec_map:
            missing.append(k)
            continue
        key_index[k] = len(key_index)
        order.append(key_index[k])
    if missing:
        raise ValueError(f"vectors.npz 缺少 {len(missing)} 个 chunk 向量，请先重新预热 embedding")
    dims = {int(vec_map[k].shape[0]) for k in key_index}
    if len(dims) != 1:
        raise ValueError(f"vectors.npz 中存在多个向量维度：{sorted(dims)}")
    dim = next(iter(dims)) if dims else 0
    # 读取 npz 后按首次出现顺序取矩阵行（用 np.stack 复制，随后可释放 vec_map）
    unique_keys = list(key_index.keys())
    matrix = np.stack([np.asarray(vec_map[k], dtype=np.float32) for k in unique_keys], axis=0) if unique_keys else np.zeros((0, dim), dtype=np.float32)
    row_index = np.asarray(order, dtype=np.int64)
    return matrix[row_index], rows, dim


def build_from_cache(cache_path: str | Path, index_path: str | Path, out_path: str | Path) -> dict:
    """
    【功能】把旧 JSON embedding 缓存转成与 index.jsonl 对齐的 vectors.npz
    【为什么这样写】一次性迁移脚本；转换前校验缺失/维度，失败不覆盖旧产物
    """
    cache = json.loads(Path(cache_path).read_text(encoding="utf-8"))
    rows = read_index_rows(index_path)
    keys = list(dict.fromkeys(text_key(str(r.get("text") or "")) for r in rows))
    missing = [k for k in keys if k not in cache]
    if missing:
        raise ValueError(f"缓存缺少 {len(missing)} 个 chunk 向量，无法生成 vectors.npz")
    dims = {len(cache[k]) for k in keys}
    if len(dims) > 1:
        raise ValueError(f"缓存中向量维度不一致：{sorted(dims)}")
    matrix = np.asarray([cache[k] for k in keys], dtype=np.float32)
    save_vectors(out_path, keys, matrix)
    return {
        "index": str(index_path),
        "cache": str(cache_path),
        "out": str(out_path),
        "chunks": len(rows),
        "unique_chunks": len(keys),
        "dim": matrix.shape[1] if matrix.size else 0,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="rag-agent 紧凑向量缓存工具")
    sub = ap.add_subparsers(dest="cmd", required=True)
    fc = sub.add_parser("from-cache", help="JSON embedding 缓存 + index.jsonl → vectors.npz")
    fc.add_argument("--cache", required=True)
    fc.add_argument("--index", required=True)
    fc.add_argument("--out", required=True)
    vd = sub.add_parser("validate", help="校验 index 与 vectors 是否齐备")
    vd.add_argument("--index", required=True)
    vd.add_argument("--vectors", required=True)
    args = ap.parse_args(argv)
    if args.cmd == "from-cache":
        info = build_from_cache(args.cache, args.index, args.out)
        print(json.dumps(info, ensure_ascii=False))
        return 0
    info = validate_vectors(args.index, args.vectors)
    info["missing"] = len(info["missing"])
    print(json.dumps(info, ensure_ascii=False))
    return 0 if info["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
