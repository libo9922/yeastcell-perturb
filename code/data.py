# -*- coding: utf-8 -*-
"""数据加载、预处理与特征工程。"""
import os

import numpy as np
import pandas as pd

from config import (
    CHEM_COL, CONTROL_CHEMS, CTX_COLS, OBS_COLS, STRAIN_COL, hash_features,
)


def load_data(data_dir):
    """读取 4 张官方 CSV（metadata / proteome × train_val / test）。"""
    meta = pd.read_csv(os.path.join(data_dir, "WAYB_WAYC_metadata_train_val(1).csv"))
    pro = pd.read_csv(os.path.join(data_dir, "WAYB_WAYC_proteome_raw_train_val.csv"))
    meta_test = pd.read_csv(os.path.join(data_dir, "WAYB_WAYC_metadata_test(1).csv"))
    pro_test = pd.read_csv(os.path.join(data_dir, "WAYB_WAYC_proteome_raw_test.csv"))
    return meta, pro, meta_test, pro_test


def preprocess(meta, pro, meta_test, pro_test):
    """对齐、过滤、log2、z-score。返回 numpy 数组与必要元信息。"""
    # sample_ID 对齐（不依赖行顺序）
    meta = meta.set_index("sample_ID")
    pro = pro.set_index("sample_ID")
    meta_test = meta_test.set_index("sample_ID")
    pro_test = pro_test.set_index("sample_ID")

    # 对齐行顺序，以 metadata 的 sample_ID 顺序为准
    pro = pro.reindex(meta.index)
    pro_test = pro_test.reindex(meta_test.index)
    assert pro.index.equals(meta.index)
    assert pro_test.index.equals(meta_test.index)

    train_mask = (meta["split_final"] == "train").values
    protein_cols = list(pro.columns)

    # 蛋白过滤：仅用 train 行计算缺失率，删除 >=80% 缺失的蛋白
    missing_rate = pro.iloc[train_mask, :].isna().mean(axis=0)
    keep_cols = [c for c in protein_cols if missing_rate[c] < 0.80]
    print(f"[preprocess] proteins: {len(protein_cols)} -> {len(keep_cols)} "
          f"(drop {len(protein_cols) - len(keep_cols)})")

    pro = pro[keep_cols]
    pro_test = pro_test[keep_cols]

    # log2（非缺失处；0 视为未检出，置 NaN 避免 -inf）
    raw_trainval = pro.values.astype(np.float64)
    raw_test = pro_test.values.astype(np.float64)
    y_trainval = np.where(raw_trainval > 0, np.log2(raw_trainval), np.nan)
    y_test = np.where(raw_test > 0, np.log2(raw_test), np.nan)

    # 内部标准化统计量只从 train 估计
    train_y = y_trainval[train_mask]
    pmean = np.nanmean(train_y, axis=0)
    pstd = np.nanstd(train_y, axis=0)
    pstd = np.where((~np.isnan(pstd)) & (pstd > 1e-6), pstd, 1.0)
    pmean = np.where(np.isnan(pmean), 0.0, pmean)

    y_trainval_z = ((y_trainval - pmean) / pstd).astype(np.float32)
    y_test_z = ((y_test - pmean) / pstd).astype(np.float32)

    mask_trainval = ~np.isnan(y_trainval)
    mask_test = ~np.isnan(y_test)

    meta = meta.reset_index()
    meta_test = meta_test.reset_index()

    return {
        "meta": meta, "meta_test": meta_test,
        "protein_cols": keep_cols,
        "y_trainval": y_trainval, "y_test": y_test,
        "y_trainval_z": y_trainval_z, "y_test_z": y_test_z,
        "mask_trainval": mask_trainval, "mask_test": mask_test,
        "pmean": pmean, "pstd": pstd,
        "train_mask": train_mask,
    }


def build_vocab(meta):
    """仅用 train 行构建类别词表，每个类别列附 <UNK>。"""
    cat_cols = [STRAIN_COL, CHEM_COL, "Medium", "Temperature",
                "pert_time", "data_source", "instrument", "Yeast_cell_plate"]
    vocab = {}
    for c in cat_cols:
        uniq = sorted(set(str(v) for v in meta.loc[meta["split_final"] == "train", c].values))
        d = {v: i for i, v in enumerate(uniq)}
        d["<UNK>"] = len(d)
        vocab[c] = d
    return vocab


def build_features(meta, vocab, hash_dims=(16, 16)):
    """端到端 MLP 输入：类别索引矩阵 + 连续特征（时间 + 实体 hash）。"""
    n = len(meta)
    cat_cols = [STRAIN_COL, CHEM_COL, "Medium", "Temperature",
                "pert_time", "data_source", "instrument", "Yeast_cell_plate"]
    x_cat = np.zeros((n, len(cat_cols)), dtype=np.int64)
    for j, c in enumerate(cat_cols):
        for i, v in enumerate(meta[c].values):
            x_cat[i, j] = vocab[c].get(str(v), vocab[c]["<UNK>"])

    t = meta["pert_time"].astype(np.float64).values
    t = np.log2(t) / np.log2(240.0)  # 15->~0.65, 240->1.0
    hd_strain, hd_chem = hash_dims
    x_hash = np.zeros((n, hd_strain + hd_chem + 1), dtype=np.float32)
    x_hash[:, 0] = t
    for i, (s, c) in enumerate(zip(meta[STRAIN_COL].values,
                                   meta[CHEM_COL].values)):
        x_hash[i, 1:1 + hd_strain] = hash_features(str(s), hd_strain)
        x_hash[i, 1 + hd_strain:] = hash_features(str(c), hd_chem)
    return x_cat, x_hash


def build_residual_inputs(meta, vocab, hash_dim=16):
    """残差模型结构化输入。菌株/化合物连续特征用确定性 hash（无外部数据依赖）。"""
    n = len(meta)

    def idx_of(col, val):
        return vocab[col].get(str(val), vocab[col]["<UNK>"])

    strain_idx = np.array([idx_of(STRAIN_COL, v) for v in meta[STRAIN_COL].values],
                          dtype=np.int64)
    chem_idx = np.array([idx_of(CHEM_COL, v) for v in meta[CHEM_COL].values],
                        dtype=np.int64)

    ctx_cat = np.zeros((n, len(CTX_COLS)), dtype=np.int64)
    for j, c in enumerate(CTX_COLS):
        ctx_cat[:, j] = [idx_of(c, v) for v in meta[c].values]

    obs_cat = np.zeros((n, len(OBS_COLS)), dtype=np.int64)
    for j, c in enumerate(OBS_COLS):
        obs_cat[:, j] = [idx_of(c, v) for v in meta[c].values]

    t = meta["pert_time"].astype(np.float64).values
    time = (np.log2(t) / np.log2(240.0)).astype(np.float32)

    strain_cont = np.zeros((n, hash_dim), dtype=np.float32)
    for i, s in enumerate(meta[STRAIN_COL].values):
        strain_cont[i] = hash_features(str(s), hash_dim)

    chem_cont = np.zeros((n, hash_dim), dtype=np.float32)
    for i, c in enumerate(meta[CHEM_COL].values):
        chem_cont[i] = hash_features(str(c), hash_dim)

    # 对照化合物（DMSO/Water）标记：用于把对照样本的 chem_res/inter 归零
    is_control = np.array([c in CONTROL_CHEMS for c in meta[CHEM_COL].values],
                          dtype=np.float32)

    return {
        "strain_idx": strain_idx, "chem_idx": chem_idx,
        "ctx_cat": ctx_cat, "obs_cat": obs_cat,
        "strain_cont": strain_cont, "chem_cont": chem_cont,
        "time": time, "is_control": is_control,
    }
