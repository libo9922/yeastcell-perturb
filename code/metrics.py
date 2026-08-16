# -*- coding: utf-8 -*-
"""mask-aware 评估指标。"""
from collections import defaultdict

import numpy as np

from config import CONTROL_CHEMS, MATCH_KEYS, CHEM_COL


def pcc(a, b):
    m = ~(np.isnan(a) | np.isnan(b))
    if m.sum() < 2:
        return np.nan
    a, b = a[m], b[m]
    if np.std(a) == 0 or np.std(b) == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def r2(a, b):
    m = ~(np.isnan(a) | np.isnan(b))
    a, b = a[m], b[m]
    if len(a) < 2 or np.std(a) == 0:
        return np.nan
    ss_res = np.sum((a - b) ** 2)
    ss_tot = np.sum((a - np.mean(a)) ** 2)
    return float(1 - ss_res / ss_tot)


def evaluate(y_true, y_pred):
    """y_true/y_pred: (n, p)，log2 尺度。mask-aware。"""
    n, p = y_true.shape
    m = ~(np.isnan(y_true) | np.isnan(y_pred))
    err = (y_pred[m] - y_true[m])
    rmse = float(np.sqrt(np.mean(err ** 2)))
    gmean = np.mean(y_true[m])
    ss_res = np.sum(err ** 2)
    ss_tot = np.sum((y_true[m] - gmean) ** 2)
    global_r2 = float(1 - ss_res / ss_tot)

    per_sample_pcc = [pcc(y_true[i], y_pred[i]) for i in range(n)]
    per_sample_r2 = [r2(y_true[i], y_pred[i]) for i in range(n)]
    per_protein_pcc = [pcc(y_true[:, j], y_pred[:, j]) for j in range(p)]
    per_protein_r2 = [r2(y_true[:, j], y_pred[:, j]) for j in range(p)]

    return {
        "log2_rmse": rmse,
        "global_r2": global_r2,
        "per_sample_pcc_mean": float(np.nanmean(per_sample_pcc)),
        "per_sample_pcc_median": float(np.nanmedian(per_sample_pcc)),
        "per_sample_r2_median": float(np.nanmedian(per_sample_r2)),
        "per_protein_pcc_median": float(np.nanmedian(per_protein_pcc)),
        "per_protein_r2_median": float(np.nanmedian(per_protein_r2)),
    }


def matched_control(meta, y):
    """返回每个样本 matched control 的 log2 均值 (n,p) 及是否匹配成功。"""
    n = len(meta)
    groups = defaultdict(list)
    for i, row in meta.iterrows():
        if row[CHEM_COL] in CONTROL_CHEMS:
            key = tuple(row[k] for k in MATCH_KEYS)
            groups[key].append(i)
    y_ctrl = np.full((n, y.shape[1]), np.nan)
    has_ctrl = np.zeros(n, dtype=bool)
    for i, row in meta.iterrows():
        if row[CHEM_COL] in CONTROL_CHEMS:
            continue
        key = tuple(row[k] for k in MATCH_KEYS)
        if key in groups:
            y_ctrl[i] = np.nanmean(y[groups[key]], axis=0)
            has_ctrl[i] = True
    return y_ctrl, has_ctrl


def fc_pcc(y_true, y_pred, y_ctrl, has_ctrl):
    """matched control Delta PCC（逐样本，再做汇总）。"""
    vals = []
    for i in range(len(has_ctrl)):
        if not has_ctrl[i]:
            continue
        d_true = y_true[i] - y_ctrl[i]
        d_pred = y_pred[i] - y_ctrl[i]
        v = pcc(d_true, d_pred)
        if not np.isnan(v):
            vals.append(v)
    return {
        "fc_pcc_mean": float(np.nanmean(vals)) if vals else np.nan,
        "fc_pcc_median": float(np.nanmedian(vals)) if vals else np.nan,
        "fc_n": len(vals),
    }
