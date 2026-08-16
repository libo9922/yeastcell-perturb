# 虚拟细胞 · 条件响应预测（执行代码）

GOAI · AI for Research · 赛道三「虚拟细胞」算法赛：基于酵母扰动蛋白质组数据的条件响应预测。

## 目录结构

```
code/
├── config.py      # 常量（列名/对照化合物/字段分组）+ 随机种子 + hash 特征
├── data.py        # 数据加载 / 预处理 / 特征工程
├── model.py       # 模型：ConditionMLP（端到端）/ ResidualDecompositionMLP（残差分解）
├── metrics.py     # mask-aware 评估指标 + matched-control Δ PCC
└── train.py       # 训练循环 + 主流程（入口）
```

## 环境依赖

- Python 3.13
- PyTorch ≥ 2.0（CUDA 版）
- numpy / pandas / scipy / scikit-learn

```
pip install torch numpy pandas scipy scikit-learn
```

## 数据

官方 4 张 CSV 放在 `input/` 下（与代码同级的项目根 `input/`）：

- `WAYB_WAYC_metadata_train_val(1).csv` / `WAYB_WAYC_metadata_test(1).csv`
- `WAYB_WAYC_proteome_raw_train_val.csv` / `WAYB_WAYC_proteome_raw_test.csv`

## 运行

完整训练（最终最优配置）：

```bash
python code/train.py --epochs 40 --model residual --ensemble 20 --select_top_k 8 \
  --dropout 0.15 --weight_decay 1e-3 --seed 0 --interaction film --protein_weight 1.0
```

关键参数：

| 参数 | 值 | 说明 |
| --- | --- | --- |
| `--model` | `residual` | 残差分解架构（默认）；可选 `mlp` |
| `--epochs` | 40 | |
| `--batch_size` | 256 | |
| `--lr` | 1e-3 | |
| `--dropout` | 0.15 | residual encoder dropout |
| `--weight_decay` | 1e-3 | |
| `--ensemble` | 20 | 不同 seed 集成数量 |
| `--select_top_k` | 8 | 按 val 菌株侧 fc_pcc 选 top-8 集成 |
| `--seed` | 0 | ensemble 起点，逐 seed 递增 |
| `--interaction` | `film` | 菌株条件调制（默认 `cat`；`film`=FiLM；`hyper`/`film_hyper`=菌株超网络，已证无净提升） |
| `--protein_weight` | 1.0 | 高效应蛋白加权强度（0=关闭） |

本地快速自测：

```bash
python code/train.py --max_samples 6000 --epochs 1 --model residual --seed 0
```

## 方法说明

- **残差分解**：把蛋白质组预测显式分解为「共享应激响应 + 化合物残差 + 菌株残差 + 菌株×化合物交互 + 观测校准」五个加法组件，直接对齐评测中权重约 65% 的 Δ（处理−对照）指标。
- **FiLM 菌株条件调制**：以菌株背景生成 scale/shift 调制化合物表征，显式建模遗传背景对化学扰动的调制，改善菌株侧 OOD 泛化。
- **高效应蛋白加权**：按 train 上 matched-control Δ 方差逐蛋白加权损失，聚焦评测 65% 权重的 Δ 维度。
- **实体 hash 特征**：菌株/化合物连续特征用确定性 hash（不依赖外部数据）。
- **mask-aware 训练与评估**：缺失位置不贡献梯度，逐样本/逐蛋白 PCC、R²、RMSE、matched-control Δ PCC。
- **多 seed 集成**：20 seed 训练，按验证集菌株侧 fc_pcc 选 top-8 集成。

> 说明：早期版本曾引入外部表征（菌株基因组 k-mer、化合物 SMILES/Morgan 指纹），但训练集菌株仅 5 株、化合物仅 46 个，样本过少，对照实验无增益，故本执行代码已移除外部数据依赖。
