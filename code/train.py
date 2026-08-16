# -*- coding: utf-8 -*-
"""
GOAI 赛道三 · 虚拟细胞（条件响应预测）训练入口。

任务：给定 菌株 + 化合物 + 实验条件，预测对应样本的完整蛋白质组 log2 intensity。
数据：input/WAYB_WAYC_metadata_*.csv + input/WAYB_WAYC_proteome_raw_*.csv

模块划分：
  - config.py   常量 + 随机种子 + hash 特征
  - data.py     数据加载 / 预处理 / 特征工程
  - model.py    模型（端到端 MLP / 残差分解）
  - metrics.py  评估指标（mask-aware、matched-control Δ PCC）

运行（完整训练需 GPU 环境）：
  python train.py --data_dir input --out_dir output --epochs 40 --model residual
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from config import set_seed, STRAIN_COL, CHEM_COL, CTX_COLS, OBS_COLS
from data import load_data, preprocess, build_vocab, build_features, build_residual_inputs
from metrics import evaluate, matched_control, fc_pcc
from model import ConditionMLP, ResidualDecompositionMLP


# --------------------------------------------------------------------------- #
# 训练（端到端 MLP）
# --------------------------------------------------------------------------- #
def train_model(x_cat, x_cont, y_z, mask, model, epochs, batch_size, lr, device):
    ds = TensorDataset(torch.from_numpy(x_cat), torch.from_numpy(x_cont),
                       torch.from_numpy(y_z), torch.from_numpy(mask))
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.MSELoss(reduction="none")
    model.train()
    for ep in range(epochs):
        tot, cnt = 0.0, 0
        t0 = time.time()
        for xc, xf, yy, mm in dl:
            xc, xf, yy, mm = xc.to(device), xf.to(device), yy.to(device), mm.to(device)
            xf = xf.float()
            yy = yy.float()
            mm = mm.float()
            yy = torch.nan_to_num(yy, nan=0.0)
            pred = model(xc, xf)
            loss = loss_fn(pred, yy)
            loss = (loss * mm).sum() / mm.sum().clamp(min=1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(xc)
            cnt += len(xc)
        print(f"  epoch {ep + 1}/{epochs}  loss={tot / max(cnt, 1):.6f}  "
              f"({time.time() - t0:.1f}s)")
    return model


@torch.no_grad()
def predict(model, x_cat, x_cont, batch_size, device):
    model.eval()
    outs = []
    for i in range(0, len(x_cat), batch_size):
        xc = torch.from_numpy(x_cat[i:i + batch_size]).to(device)
        xf = torch.from_numpy(x_cont[i:i + batch_size]).to(device)
        outs.append(model(xc, xf).cpu().numpy())
    return np.concatenate(outs, axis=0)


# --------------------------------------------------------------------------- #
# 训练（残差分解）
# --------------------------------------------------------------------------- #
def _res_inputs_to_device(inp, device):
    return {
        "strain_idx": inp["strain_idx"].to(device),
        "chem_idx": inp["chem_idx"].to(device),
        "ctx_cat": inp["ctx_cat"].to(device),
        "obs_cat": inp["obs_cat"].to(device),
        "strain_cont": inp["strain_cont"].float().to(device),
        "chem_cont": inp["chem_cont"].float().to(device),
        "time": inp["time"].float().to(device),
        "is_control": inp["is_control"].float().to(device),
    }


def train_residual_model(inputs, y_z, mask, model, epochs, batch_size, lr, weight_decay, device,
                         y_ctrl_z=None, has_ctrl=None, delta_lambda=0.0, protein_weight=None):
    """mask-aware MSE 训练；可选 Δ 辅助损失、高效应蛋白加权。"""
    n = len(y_z)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.MSELoss(reduction="none")
    use_delta = delta_lambda > 0 and y_ctrl_z is not None and has_ctrl is not None
    pw = torch.from_numpy(protein_weight).float().to(device) if protein_weight is not None else None
    model.train()
    for ep in range(epochs):
        perm = torch.randperm(n)
        tot, cnt = 0.0, 0
        t0 = time.time()
        for b in range(0, n, batch_size):
            bidx = perm[b:b + batch_size].numpy()
            inp = {k: torch.from_numpy(v[bidx]) for k, v in inputs.items()}
            inp = _res_inputs_to_device(inp, device)
            yy = torch.from_numpy(y_z[bidx]).float().to(device)
            mm = torch.from_numpy(mask[bidx]).float().to(device)
            yy = torch.nan_to_num(yy, nan=0.0)
            comp = model.forward_components(inp)
            pred = comp[0] + comp[1] + comp[2] + comp[3] + comp[4]
            loss = loss_fn(pred, yy)
            if pw is not None:
                loss = loss * pw[None, :]
            loss = (loss * mm).sum() / mm.sum().clamp(min=1)

            if use_delta:
                delta_pred = comp[1] + comp[3]  # chem_res + inter ≈ Δ
                ctrl = torch.from_numpy(y_ctrl_z[bidx]).float().to(device)
                ctrl = torch.nan_to_num(ctrl, nan=0.0)
                hc = torch.from_numpy(has_ctrl[bidx].astype(np.float32)).float().to(device)
                delta_true = yy - ctrl
                delta_mask = mm * hc[:, None]
                loss_delta = loss_fn(delta_pred, delta_true)
                loss_delta = (loss_delta * delta_mask).sum() / delta_mask.sum().clamp(min=1)
                loss = loss + delta_lambda * loss_delta

            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(bidx)
            cnt += len(bidx)
        print(f"  epoch {ep + 1}/{epochs}  loss={tot / max(cnt, 1):.6f}  "
              f"({time.time() - t0:.1f}s)")
    return model


@torch.no_grad()
def predict_residual(model, inputs, batch_size, device):
    model.eval()
    n = len(inputs["time"])
    outs = []
    for b in range(0, n, batch_size):
        inp = {k: torch.from_numpy(v[b:b + batch_size]) for k, v in inputs.items()}
        inp = _res_inputs_to_device(inp, device)
        outs.append(model(inp).cpu().numpy())
    return np.concatenate(outs, axis=0)


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="input")
    ap.add_argument("--out_dir", default="output")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0, help="随机种子（ensemble 时以此为起点递增）")
    ap.add_argument("--ensemble", type=int, default=1, help="不同 seed 集成平均的模型数量")
    ap.add_argument("--select_top_k", type=int, default=0, help="按 val 菌株侧 fc_pcc 选 top-K 个 seed（0=平均所有）")
    ap.add_argument("--dropout", type=float, default=0.1, help="residual encoder dropout")
    ap.add_argument("--weight_decay", type=float, default=1e-3)
    ap.add_argument("--delta_lambda", type=float, default=0.0, help="Δ 辅助损失权重（默认关闭）")
    ap.add_argument("--device", default=None)
    ap.add_argument("--max_samples", type=int, default=None, help="本地快速自测用")
    ap.add_argument("--model", choices=["mlp", "residual"], default="residual",
                    help="mlp=基线端到端MLP；residual=残差分解架构（默认）")
    ap.add_argument("--interaction",
                    choices=["cat", "film", "hyper", "film_hyper"], default="cat",
                    help="交互/条件化方式：cat=拼接（默认）；film=FiLM 调制化合物表征；"
                         "hyper=菌株超网络逐蛋白 gate+shift；film_hyper=FiLM+hyper")
    ap.add_argument("--zero_control", action="store_true",
                    help="对照样本 chem_res/inter 归零，使 Δ 损失精确")
    ap.add_argument("--protein_weight", type=float, default=0.0,
                    help="高效应蛋白加权强度（0=关闭；>0 按 train 响应方差加权）")
    ap.add_argument("--no_predict", action="store_true",
                    help="不写 prediction.csv / kept_proteins.txt（消融实验仅需 metrics.json）")
    args = ap.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}")
    os.makedirs(args.out_dir, exist_ok=True)

    meta, pro, meta_test, pro_test = load_data(args.data_dir)
    if args.max_samples:
        meta = meta.head(args.max_samples)
        meta_test = meta_test.head(args.max_samples)

    D = preprocess(meta, pro, meta_test, pro_test)
    meta, meta_test = D["meta"], D["meta_test"]
    protein_cols = D["protein_cols"]
    y_trainval, y_test = D["y_trainval"], D["y_test"]
    y_trainval_z, y_test_z = D["y_trainval_z"], D["y_test_z"]
    mask_trainval, mask_test = D["mask_trainval"], D["mask_test"]
    pmean, pstd = D["pmean"], D["pstd"]
    train_mask = D["train_mask"]

    vocab = build_vocab(meta)
    x_cat_all, x_cont_all = build_features(meta, vocab)
    x_cat_test, x_cont_test = build_features(meta_test, vocab)

    # 基线1：蛋白均值
    protein_mean = np.nanmean(y_trainval[train_mask], axis=0)
    pred_mean_trainval = np.tile(protein_mean, (len(meta), 1))
    pred_mean_test = np.tile(protein_mean, (len(meta_test), 1))

    # 基线2：Matched Control
    y_ctrl_trainval, has_ctrl_trainval = matched_control(meta, y_trainval)
    pred_ctrl_trainval = np.where(has_ctrl_trainval[:, None],
                                  y_ctrl_trainval, protein_mean[None, :])

    # Δ 优化用的 matched control（z-score 空间）
    y_ctrl_z, has_ctrl_z = matched_control(meta, y_trainval_z)

    if args.model == "residual":
        inp_all = build_residual_inputs(meta, vocab)
        inp_test = build_residual_inputs(meta_test, vocab)
        inp_train = {k: v[train_mask] for k, v in inp_all.items()}
        y_train_z = y_trainval_z[train_mask]
        mask_train = mask_trainval[train_mask]
        print(f"train samples={train_mask.sum()}, n_out={len(protein_cols)}, "
              f"d_strain={inp_all['strain_cont'].shape[1]}, "
              f"d_chem={inp_all['chem_cont'].shape[1]}, "
              f"ensemble={args.ensemble}, dropout={args.dropout}, wd={args.weight_decay}")

        # 高效应蛋白加权：按 matched-control Δ 的方差（评测 65% 在 Δ 上）
        protein_weight = None
        if args.protein_weight > 0:
            delta = y_trainval - y_ctrl_trainval  # (n, p) log2 空间，无 control 处为 nan
            delta_var = np.nanvar(delta[has_ctrl_trainval], axis=0)
            delta_var = np.where(np.isfinite(delta_var), delta_var, 0.0)
            pw = delta_var / (np.mean(delta_var) + 1e-8)
            pw = np.clip(pw, 0.1, 10.0)
            protein_weight = (1.0 + args.protein_weight * (pw - 1.0)).astype(np.float32)

        n_seeds = max(1, args.ensemble)
        preds_trainval, preds_test = [], []
        for k in range(n_seeds):
            seed = args.seed + k
            set_seed(seed)
            model = ResidualDecompositionMLP(
                strain_vocab=len(vocab[STRAIN_COL]),
                chem_vocab=len(vocab[CHEM_COL]),
                ctx_vocab_sizes=[len(vocab[c]) for c in CTX_COLS],
                obs_vocab_sizes=[len(vocab[c]) for c in OBS_COLS],
                n_out=len(protein_cols),
                d_strain=inp_all["strain_cont"].shape[1],
                d_chem=inp_all["chem_cont"].shape[1],
                dropout=args.dropout,
                interaction=args.interaction,
                zero_control=args.zero_control,
            ).to(device)
            train_residual_model(inp_train, y_train_z, mask_train, model,
                                 args.epochs, args.batch_size, args.lr,
                                 args.weight_decay, device,
                                 y_ctrl_z=y_ctrl_z[train_mask],
                                 has_ctrl=has_ctrl_z[train_mask],
                                 delta_lambda=args.delta_lambda,
                                 protein_weight=protein_weight)
            preds_trainval.append(predict_residual(model, inp_all, args.batch_size, device))
            preds_test.append(predict_residual(model, inp_test, args.batch_size, device))
            print(f"[ensemble] seed={seed} 训练完成")

        if 0 < args.select_top_k < n_seeds:
            sel_splits = ["val_strain_only", "val_both"]
            scores = []
            for pred_z_tv in preds_trainval:
                pred_log2 = pred_z_tv * pstd + pmean
                s = []
                for split in sel_splits:
                    idx = (meta["split_final"] == split).values
                    if idx.sum() == 0:
                        continue
                    met = fc_pcc(y_trainval[idx], pred_log2[idx],
                                 y_ctrl_trainval[idx], has_ctrl_trainval[idx])
                    s.append(met["fc_pcc_mean"])
                scores.append(float(np.nanmean(s)) if s else -np.inf)
            top_idx = np.argsort(scores)[-args.select_top_k:]
            print(f"[ensemble] seed 选择得分={[round(float(x), 4) for x in scores]}")
            print(f"[ensemble] 选中的 seed 索引={sorted(int(i) for i in top_idx)}")
            preds_trainval = [preds_trainval[i] for i in top_idx]
            preds_test = [preds_test[i] for i in top_idx]

        pred_z_trainval = np.mean(preds_trainval, axis=0)
        pred_z_test = np.mean(preds_test, axis=0)
        model_label = "residual"
    else:
        n_cat = x_cat_all.shape[1]
        vocab_sizes = [len(vocab[c]) for c in
                       [STRAIN_COL, CHEM_COL, "Medium", "Temperature",
                        "pert_time", "data_source", "instrument", "Yeast_cell_plate"]]
        model = ConditionMLP(vocab_sizes, n_cat, x_cont_all.shape[1],
                             n_out=len(protein_cols)).to(device)
        x_train_cat = x_cat_all[train_mask]
        x_train_cont = x_cont_all[train_mask]
        y_train_z = y_trainval_z[train_mask]
        mask_train = mask_trainval[train_mask]
        print(f"train samples={train_mask.sum()}, n_out={len(protein_cols)}")
        train_model(x_train_cat, x_train_cont, y_train_z, mask_train,
                    model, args.epochs, args.batch_size, args.lr, device)
        pred_z_trainval = predict(model, x_cat_all, x_cont_all, args.batch_size, device)
        pred_z_test = predict(model, x_cat_test, x_cont_test, args.batch_size, device)
        model_label = "mlp"

    # 还原 log2
    pred_trainval = pred_z_trainval * pstd + pmean
    pred_test = pred_z_test * pstd + pmean

    def report(name, m, y_true, preds):
        print(f"\n=== {name} ===")
        out = {}
        for split in ["train", "val_chem_only", "val_strain_only", "val_both", "val_time"]:
            idx = (m["split_final"] == split).values
            if idx.sum() == 0:
                continue
            met = evaluate(y_true[idx], preds[idx])
            out[split] = met
            print(f"  {split:16s} n={idx.sum():5d}  rmse={met['log2_rmse']:.4f}  "
                  f"globR2={met['global_r2']:.4f}  "
                  f"sPCC={met['per_sample_pcc_median']:.4f}  "
                  f"pR2med={met['per_protein_r2_median']:.4f}")
        return out

    def report_fc(name, m, y_true, preds, y_ctrl, has_ctrl):
        print(f"\n=== {name} (matched-control Delta PCC) ===")
        out = {}
        for split in ["train", "val_chem_only", "val_strain_only", "val_both", "val_time"]:
            idx = (m["split_final"] == split).values
            if idx.sum() == 0:
                continue
            met = fc_pcc(y_true[idx], preds[idx], y_ctrl[idx], has_ctrl[idx])
            out[split] = met
            print(f"  {split:16s} fc_n={met['fc_n']:5d}  "
                  f"dPCC_mean={met['fc_pcc_mean']:.4f}  "
                  f"dPCC_median={met['fc_pcc_median']:.4f}")
        return out

    results = {}
    results["protein_mean"] = report("protein_mean baseline", meta, y_trainval, pred_mean_trainval)
    results["matched_control"] = report("matched_control baseline", meta, y_trainval, pred_ctrl_trainval)
    results[model_label] = report(f"{model_label} model", meta, y_trainval, pred_trainval)

    results["fc_protein_mean"] = report_fc("protein_mean", meta, y_trainval, pred_mean_trainval, y_ctrl_trainval, has_ctrl_trainval)
    results["fc_matched_control"] = report_fc("matched_control", meta, y_trainval, pred_ctrl_trainval, y_ctrl_trainval, has_ctrl_trainval)
    results[f"fc_{model_label}"] = report_fc(model_label, meta, y_trainval, pred_trainval, y_ctrl_trainval, has_ctrl_trainval)

    print(f"\n=== test self-eval ({model_label}) ===")
    test_met = {}
    for split in ["test_chem_only", "test_strain_only", "test_both", "test_time"]:
        idx = (meta_test["split_final"] == split).values
        if idx.sum() == 0:
            continue
        test_met[split] = evaluate(y_test[idx], pred_test[idx])
        print(f"  {split:18s} n={idx.sum():5d}  rmse={test_met[split]['log2_rmse']:.4f}  "
              f"globR2={test_met[split]['global_r2']:.4f}  "
              f"pR2med={test_met[split]['per_protein_r2_median']:.4f}")
    results[f"test_self_eval_{model_label}"] = test_met

    metrics_path = os.path.join(args.out_dir, "metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2, allow_nan=True)

    print(f"\n[DONE] metrics -> {metrics_path}")

    if not args.no_predict:
        pred_out = pd.DataFrame(pred_test, columns=protein_cols)
        pred_out.insert(0, "sample_ID", meta_test["sample_ID"].values)
        pred_out = pred_out.replace([np.inf, -np.inf], np.nan).fillna(0.0)
        pred_path = os.path.join(args.out_dir, "prediction.csv")
        pred_out.to_csv(pred_path, index=False)

        pd.Series(protein_cols).to_csv(os.path.join(args.out_dir, "kept_proteins.txt"),
                                       index=False, header=False)

        print(f"[DONE] prediction -> {pred_path}  ({pred_out.shape[0]} x {pred_out.shape[1] - 1})")


if __name__ == "__main__":
    main()
