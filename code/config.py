# -*- coding: utf-8 -*-
"""常量与通用工具。"""
import hashlib
import random

import numpy as np
import torch


def set_seed(seed):
    """固定随机种子（numpy/torch/python），用于可复现与多 seed 集成。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


CONTROL_CHEMS = {"DMSO", "Water"}
MATCH_KEYS = ["data_source", "Strains", "Medium", "Temperature",
              "pert_time", "instrument", "Yeast_cell_plate"]

# 残差分解模型的列分组
STRAIN_COL = "Strains"
CHEM_COL = "perturbation_no_concentration"
CTX_COLS = ["Medium", "Temperature", "pert_time"]              # 生物上下文
OBS_COLS = ["data_source", "instrument", "Yeast_cell_plate"]   # 观测/批次


def hash_features(name, dim=16):
    """实体名 -> 固定维度、确定性的 hashed 特征（bipolar，给未见实体非零且可区分的表示）。"""
    v = np.zeros(dim, dtype=np.float32)
    for salt in range(4):
        h = hashlib.md5(f"{salt}:{name}".encode("utf-8")).hexdigest()
        idx = int(h, 16) % dim
        v[idx] += 1.0 if (int(h[8], 16) % 2 == 0) else -1.0
    return v
