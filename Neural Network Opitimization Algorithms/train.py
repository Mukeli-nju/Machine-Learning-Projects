# -*- coding: utf-8 -*-
"""用 fvecs 数据训练神经网络（自编码器），并对比八种从零实现的优化算法。

数据：cifar60k_base.fvecs (60000 x 512) 训练用（随机抽样一部分）
      cifar60k_query.fvecs (1000  x 512) 作为独立验证集（全程未参与训练）

运行环境：含 PyTorch 的 Python 解释器
    c:\\Users\\admin\\envs\\pytorch\\Scripts\\python.exe train.py
"""

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn

from optimizers import REGISTRY


# --------------------------------------------------------------------------
# 数据读取
# --------------------------------------------------------------------------
def load_fvecs(path):
    """读取 fvecs 文件：每条记录为 [int32 维度][float32 * 维度]。

    由于 int32 与 float32 都是 4 字节，这里整体按 float32 读入后
    按 (dim+1) 列 reshape，再丢掉第 0 列即可。
    """
    with open(path, "rb") as f:
        dim = np.fromfile(f, dtype=np.int32, count=1)[0]
        f.seek(0)
        raw = np.fromfile(f, dtype=np.float32)
    data = raw.reshape(-1, dim + 1)[:, 1:]
    return data.copy()


# --------------------------------------------------------------------------
# 模型：全连接自编码器
# --------------------------------------------------------------------------
class AutoEncoder(nn.Module):
    def __init__(self, d_in=512, hidden=(256, 128)):
        super(AutoEncoder, self).__init__()
        dims = [d_in] + list(hidden)
        enc = []
        for i in range(len(dims) - 1):
            enc += [nn.Linear(dims[i], dims[i + 1]), nn.ReLU(inplace=True)]
        dec_dims = list(hidden[::-1]) + [d_in]
        dec = []
        for i in range(len(dec_dims) - 1):
            dec.append(nn.Linear(dec_dims[i], dec_dims[i + 1]))
            if i < len(dec_dims) - 2:
                dec.append(nn.ReLU(inplace=True))
        self.encoder = nn.Sequential(*enc)
        self.decoder = nn.Sequential(*dec)

    def forward(self, x):
        return self.decoder(self.encoder(x))


def build_model(seed, d_in, hidden):
    """用固定随机种子初始化模型，保证各优化算法起点完全一致。"""
    torch.manual_seed(seed)
    model = AutoEncoder(d_in, hidden)
    # 使用 He 初始化（ReLU 网络的标准初始化）
    for m in model.modules():
        if isinstance(m, nn.Linear):
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            nn.init.zeros_(m.bias)
    return model


# --------------------------------------------------------------------------
# 单个优化器的一次完整训练
# --------------------------------------------------------------------------
@torch.no_grad()
def evaluate(model, x, batch=1024):
    """返回按样本、按维度平均的均方误差（与训练目标一致）。"""
    total = 0.0
    n = 0
    for i in range(0, x.shape[0], batch):
        xb = x[i:i + batch]
        total += nn.functional.mse_loss(model(xb), xb, reduction="sum").item()
        n += xb.numel()
    return total / n


def train_one(name, lr, batch_size, x_train, x_val, seed, epochs, d_in, hidden,
              log_every=1):
    model = build_model(seed, d_in, hidden)
    cls = REGISTRY[name][0]
    opt = cls(model.parameters(), lr=lr)

    n = x_train.shape[0]
    gen = torch.Generator().manual_seed(seed + 12345)
    mse = nn.functional.mse_loss

    train_hist, val_hist, grad_hist, time_hist = [], [], [], []
    updates = 0
    t0 = time.time()

    for epoch in range(epochs):
        perm = torch.randperm(n, generator=gen)
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            xb = x_train[idx]
            opt.pre_gradient()
            loss = mse(model(xb), xb)
            opt.zero_grad()
            loss.backward()
            opt.post_gradient()
            opt.step()
            updates += 1

        if (epoch + 1) % log_every == 0:
            tr = evaluate(model, x_train)
            va = evaluate(model, x_val)
            gnorm = float(np.sqrt(sum(float((p.grad ** 2).sum()) for p in model.parameters()
                                      if p.grad is not None)))
            train_hist.append(tr)
            val_hist.append(va)
            grad_hist.append(gnorm)
            time_hist.append(time.time() - t0)

    return {
        "optimizer": name,
        "seed": seed,
        "lr": lr,
        "batch_size": batch_size,
        "updates": updates,
        "train_loss": train_hist,
        "val_loss": val_hist,
        "grad_norm": grad_hist,
        "time": time_hist,
        "total_time": time.time() - t0,
        "n_params": sum(p.numel() for p in model.parameters()),
    }


# --------------------------------------------------------------------------
# 主流程
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--n-train", type=int, default=4000)
    ap.add_argument("--hidden", type=str, default="256,128")
    ap.add_argument("--pilot", action="store_true", help="只跑少量轮次用于挑选学习率")
    ap.add_argument("--tune", action="store_true", help="对每种优化算法搜索学习率")
    ap.add_argument("--out", type=str, default="results/results.json")
    args = ap.parse_args()

    hidden = tuple(int(v) for v in args.hidden.split(","))
    here = os.path.dirname(os.path.abspath(__file__))
    rng = np.random.RandomState(2026)

    print("读取数据 ...")
    base = load_fvecs(os.path.join(here, "cifar60k_base.fvecs"))
    query = load_fvecs(os.path.join(here, "cifar60k_query.fvecs"))
    print("  base:", base.shape, " query:", query.shape)

    idx = rng.choice(base.shape[0], size=args.n_train, replace=False)
    train_np = base[idx]
    mu, sd = train_np.mean(0, keepdims=True), train_np.std(0, keepdims=True) + 1e-8
    x_train = torch.tensor((train_np - mu) / sd, dtype=torch.float32)
    x_val = torch.tensor((query - mu) / sd, dtype=torch.float32)
    print("  训练集:", tuple(x_train.shape), " 验证集:", tuple(x_val.shape))

    # 每个优化算法的学习率与批大小
    # GD 用全批量；SGD 每次一个样本；其余统一小批量 64，保证比较公平
    n = x_train.shape[0]
    config = {
        "GD":          dict(lr=2.0,   batch=n),
        "SGD":         dict(lr=0.1,   batch=1),
        "MiniBatchGD": dict(lr=0.4,   batch=64),
        "Momentum":    dict(lr=0.1,   batch=64),
        "NAG":         dict(lr=0.1,   batch=64),
        "Adagrad":     dict(lr=0.01,  batch=64),
        "RMSProp":     dict(lr=1e-3,  batch=64),
        "Adam":        dict(lr=2e-3,  batch=64),
    }

    epochs = 3 if args.pilot else args.epochs
    n_seeds = 1 if args.pilot else args.seeds

    if args.tune:
        grid = {
            "GD":          [2.0, 3.0, 5.0, 8.0],
            "SGD":         [0.03, 0.06, 0.1],
            "MiniBatchGD": [0.2, 0.4, 0.8],
            "Momentum":    [0.2, 0.3, 0.5],
            "NAG":         [0.05, 0.1, 0.2],
            "Adagrad":     [0.003, 0.005, 0.01],
            "RMSProp":     [5e-4, 1e-3, 2e-3],
            "Adam":        [5e-4, 1e-3, 2e-3],
        }
        print("学习率搜索（%d 轮，n_train=%d）" % (epochs, x_train.shape[0]))
        for name in REGISTRY:
            for lr in grid[name]:
                r = train_one(name, lr, config[name]["batch"], x_train, x_val, 0,
                              epochs, x_train.shape[1], hidden)
                print("  %-12s lr=%-8.5g train=%.4f -> %.4f  val=%.4f"
                      % (name, lr, r["train_loss"][0], r["train_loss"][-1],
                         r["val_loss"][-1]))
        return

    runs = []
    for name in REGISTRY:
        for s in range(n_seeds):
            cfg = config[name]
            r = train_one(name, cfg["lr"], cfg["batch"], x_train, x_val, s,
                          epochs, x_train.shape[1], hidden)
            runs.append(r)
            print("  %-12s seed=%d lr=%.4g bs=%-5d 更新次数=%-6d "
                  "val=%.6f  用时=%.1fs"
                  % (name, s, cfg["lr"], cfg["batch"], r["updates"],
                     r["val_loss"][-1], r["total_time"]))

    if args.pilot:
        return

    os.makedirs(os.path.join(here, os.path.dirname(args.out)), exist_ok=True)
    meta = {
        "epochs": epochs,
        "seeds": n_seeds,
        "n_train": int(x_train.shape[0]),
        "n_val": int(x_val.shape[0]),
        "d_in": int(x_train.shape[1]),
        "hidden": list(hidden),
        "n_params": runs[0]["n_params"],
        "config": {k: {"lr": v["lr"], "batch": int(v["batch"])}
                   for k, v in config.items()},
        "normalize": "z-score（均值方差取自训练子集，验证集复用同一统计量）",
    }
    with open(os.path.join(here, args.out), "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "runs": runs}, f, ensure_ascii=False, indent=1)
    print("结果已保存到", args.out)


if __name__ == "__main__":
    main()
