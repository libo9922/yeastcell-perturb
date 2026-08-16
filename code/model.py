# -*- coding: utf-8 -*-
"""模型定义：端到端 MLP 与残差分解模型。"""
import torch
import torch.nn as nn


class ConditionMLP(nn.Module):
    """端到端条件编码 MLP（基线）。"""

    def __init__(self, vocab_sizes, n_cat, n_cont, n_out, emb_dim=32, hidden=512):
        super().__init__()
        self.embeddings = nn.ModuleList(
            [nn.Embedding(s, emb_dim) for s in vocab_sizes]
        )
        in_dim = n_cat * emb_dim + n_cont
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.SiLU(), nn.Dropout(0.05),
            nn.Linear(hidden, hidden), nn.SiLU(), nn.Dropout(0.05),
            nn.Linear(hidden, n_out),
        )

    def forward(self, x_cat, x_cont):
        embs = [emb(x_cat[:, j]) for j, emb in enumerate(self.embeddings)]
        z = torch.cat(embs + [x_cont], dim=1)
        return self.net(z)


class ResidualDecompositionMLP(nn.Module):
    """残差分解：把蛋白质组预测显式分解为可解释的加法组件。

        ŷ = 共享应激响应(上下文)
          + 化合物特异残差(chemical embedding)
          + 菌株调制残差(strain embedding)
          + 菌株×化合物交互项
          + 观测/批次校准偏移(仪器/板/来源)
    """

    def __init__(self, strain_vocab, chem_vocab, ctx_vocab_sizes, obs_vocab_sizes,
                 n_out, d_strain=16, d_chem=16, emb_dim=32, hidden=256, dropout=0.1,
                 interaction="cat", zero_control=False):
        super().__init__()
        self.interaction = interaction
        self.zero_control = zero_control
        self.strain_emb = nn.Embedding(strain_vocab, emb_dim)
        self.chem_emb = nn.Embedding(chem_vocab, emb_dim)
        self.ctx_embs = nn.ModuleList([nn.Embedding(s, emb_dim) for s in ctx_vocab_sizes])
        self.obs_embs = nn.ModuleList([nn.Embedding(s, emb_dim) for s in obs_vocab_sizes])

        self.strain_enc = self._mlp(emb_dim + d_strain, hidden, hidden, dropout)
        self.chem_enc = self._mlp(emb_dim + d_chem, hidden, hidden, dropout)
        # +1 为归一化时间
        self.ctx_enc = self._mlp(emb_dim * len(ctx_vocab_sizes) + 1, hidden, hidden, dropout)
        self.obs_enc = self._mlp(emb_dim * len(obs_vocab_sizes), hidden, hidden, dropout)

        # 五个加法输出头，全部输出 n_out 维蛋白组
        self.shared_head = nn.Linear(hidden, n_out)      # 共享应激响应（上下文）
        self.chem_res_head = nn.Linear(hidden, n_out)    # 化合物特异残差
        self.strain_res_head = nn.Linear(hidden, n_out)  # 菌株调制残差
        self.inter_head = nn.Linear(2 * hidden, n_out)   # 菌株×化合物交互
        self.obs_calib_head = nn.Linear(hidden, n_out)   # 观测校准偏移

        # FiLM：菌株背景调制化合物表征（scale + shift），建模 epistasis
        if "film" in interaction:
            self.film_gamma = nn.Linear(hidden, hidden)
            self.film_beta = nn.Linear(hidden, hidden)

        # 条件参数化（hypernetwork / 元学习）：菌株 latent 通过低秩瓶颈
        # 生成「逐蛋白 gate + shift」，调制化学扰动在每蛋白上的响应幅度，
        # 即遗传背景 re-scale 细胞响应（对齐「药物均值残差(菌株调制)」20% 指标）。
        if "hyper" in interaction:
            self.hyper_rank = 8
            self.strain_gate = nn.Sequential(
                nn.Linear(hidden, self.hyper_rank), nn.Tanh(),
                nn.Linear(self.hyper_rank, n_out))
            self.strain_shift = nn.Sequential(
                nn.Linear(hidden, self.hyper_rank), nn.Tanh(),
                nn.Linear(self.hyper_rank, n_out))

    @staticmethod
    def _mlp(in_dim, hidden, out_dim, dropout=0.1):
        return nn.Sequential(
            nn.Linear(in_dim, hidden), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden, out_dim), nn.SiLU(), nn.Dropout(dropout),
        )

    def forward_components(self, inp):
        z_strain = self.strain_enc(
            torch.cat([self.strain_emb(inp["strain_idx"]), inp["strain_cont"]], dim=-1))
        z_chem = self.chem_enc(
            torch.cat([self.chem_emb(inp["chem_idx"]), inp["chem_cont"]], dim=-1))
        ctx_cat = torch.cat(
            [emb(inp["ctx_cat"][:, j]) for j, emb in enumerate(self.ctx_embs)], dim=-1)
        z_ctx = self.ctx_enc(torch.cat([ctx_cat, inp["time"][:, None]], dim=-1))
        obs_cat = torch.cat(
            [emb(inp["obs_cat"][:, j]) for j, emb in enumerate(self.obs_embs)], dim=-1)
        z_obs = self.obs_enc(obs_cat)

        if "film" in self.interaction:
            # FiLM：菌株背景调制化合物表征（scale + shift），建模 epistasis
            gamma = self.film_gamma(z_strain)
            beta = self.film_beta(z_strain)
            z_chem = gamma * z_chem + beta

        shared = self.shared_head(z_ctx)
        chem_res = self.chem_res_head(z_chem)
        strain_res = self.strain_res_head(z_strain)
        inter = self.inter_head(torch.cat([z_strain, z_chem], dim=-1))
        obs_offset = self.obs_calib_head(z_obs)

        if "hyper" in self.interaction:
            # 条件参数化：菌株生成逐蛋白 gate + shift，调制化学扰动响应幅度
            gate = self.strain_gate(z_strain)
            shift = self.strain_shift(z_strain)
            chem_res = chem_res * (1.0 + gate) + shift
            inter = inter * (1.0 + gate) + shift

        if self.zero_control:
            # 对照样本（DMSO/Water）的化合物扰动归零，使 chem_res+inter 精确等于 Δ
            ctrl_mask = (1.0 - inp["is_control"][:, None])
            chem_res = chem_res * ctrl_mask
            inter = inter * ctrl_mask

        return shared, chem_res, strain_res, inter, obs_offset

    def forward(self, inp):
        shared, chem_res, strain_res, inter, obs_offset = self.forward_components(inp)
        return shared + chem_res + strain_res + inter + obs_offset
