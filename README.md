# YeastCell-Perturb

基于「残差分解 + FiLM 菌株条件调制 + 高效应蛋白加权 + 多种子集成」的酿酒酵母扰动蛋白质组条件响应预测。

GOAI · AI for Research · 算法赛 · 赛道三（虚拟细胞方向）：给定「菌株 + 化合物 + 实验条件」，预测高维蛋白质组 log2 响应，核心检验跨新菌株、新化合物及二者同时未知（OOD 零样本）条件下的泛化能力。

## 目录结构

```
code/
├── config.py    # 常量（列名/对照化合物/字段分组）+ 随机种子 + hash 特征
├── data.py      # 数据加载 / 预处理 / 特征工程
├── model.py     # ConditionMLP（端到端）/ ResidualDecompositionMLP（残差分解 + FiLM / hyper）
├── metrics.py   # mask-aware 评估 + matched-control Δ PCC
└── train.py     # 训练循环 + 主流程（入口）
```

## 环境依赖

- Python 3.13
- PyTorch ≥ 2.0（CUDA）
- numpy / pandas / scipy / scikit-learn

```bash
pip install torch numpy pandas scipy scikit-learn
```

## 数据

官方 4 张 CSV 放在 `input/` 下：

- `WAYB_WAYC_metadata_train_val(1).csv` / `WAYB_WAYC_metadata_test(1).csv`
- `WAYB_WAYC_proteome_raw_train_val.csv` / `WAYB_WAYC_proteome_raw_test.csv`

## 运行

完整训练（最终最优配置）：

```bash
python code/train.py --epochs 40 --model residual --ensemble 20 --select_top_k 8 \
  --dropout 0.15 --weight_decay 1e-3 --seed 0 --interaction film --protein_weight 1.0
```

产物：`output/prediction.csv`（提交）、`output/metrics.json`、`output/kept_proteins.txt`。

## 核心结果

最优配置验证集 matched-control Δ PCC（dPCC_mean）：

| 场景 | dPCC_mean |
| --- | --- |
| val_chem_only | 0.3875 |
| val_strain_only | 0.3595 |
| val_both | 0.2700 |
| val_time | 0.5364 |

## 说明

- 实体特征采用确定性 hash（16 维），不依赖外部数据或 RDKit。
