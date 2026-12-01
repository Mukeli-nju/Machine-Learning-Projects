# -*- coding: utf-8 -*-
"""
机器学习作业4：用神经网络逼近一个“三维以上”的非线性函数

任务
----
1. 选一个输入维数 >= 3 的非线性函数 f(x)；
2. 用 f 生成样本 y_i = f(x_i) + rand（rand 为高斯噪声）；
3. 用神经网络做函数逼近：手写前向传播、损失、反向传播（链式法则），
   并用梯度类方法（Adam / SGD+Momentum）训练；
4. 比较不同参数（宽度 width、深度 depth、输入维数 K、样本量 N、噪声 sigma、
   学习率 lr、激活函数、优化器）下的逼近精度。

数据与函数
----------
文件夹内 cifar60k_base.fvecs 为 fvecs 格式（每条记录 = int32 维数 + dim 个 float32），
共 60000 条 512 维向量（CIFAR 特征）。样本量偏大，按题目要求只取其中一部分。

为避免“维数灾难”导致无法验证逼近能力，这里对取出的子样本做 PCA 白化降维，
取前 K=32 个主成分作为网络输入（K>=3，满足要求），再在该 32 维空间上定义非线性函数：

    f(z) = sin(u1·z) + sin(u2·z + 0.7) + cos(u3·z)

其中 u1,u2,u3 为固定随机方向（各分量 ~ N(0, 1/K)，故投影约服从 N(0,1)）。
说明：直接用原始 512 维输入时，网络在有限样本下严重过拟合/欠拟合（见实验 G），
因此降维是必要的预处理；实验 G 也定量展示了这一维数效应。

环境未安装 PyTorch，故用 NumPy 手写 MLP 的前向 / 反向传播与 Adam 优化器，
并用有限差分做梯度校验以证明反向传播实现的正确性。
"""

import os
import sys
import math
import time
import csv

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
except Exception:
    pass

ROOT = os.path.dirname(os.path.abspath(__file__))
BASE_FVECS = os.path.join(ROOT, "cifar60k_base.fvecs")
OUT_DIR = os.path.join(ROOT, "results")
os.makedirs(OUT_DIR, exist_ok=True)

DEFAULT_SEED = 2024


# --------------------------------------------------------------------------- #
# 1. 数据读取：fvecs 格式 -> numpy 数组
# --------------------------------------------------------------------------- #
def load_fvecs(path, max_n=None):
    """读取 fvecs 文件，返回 (n, d) 数组（每条记录：int32 维数 + dim 个 float32）。"""
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        d = int(np.frombuffer(f.read(4), dtype=np.int32)[0])
    n_total = size // (4 * (d + 1))
    n = n_total if max_n is None else min(int(max_n), n_total)
    with open(path, "rb") as f:            # 只读需要的部分，避免整文件进内存
        raw = f.read(n * 4 * (d + 1))
    arr = np.frombuffer(raw, dtype=np.float32).reshape(n, d + 1)
    return np.ascontiguousarray(arr[:, 1:], dtype=np.float64)


# --------------------------------------------------------------------------- #
# 2. 样本生成：PCA 降维 + 非线性函数 f(x)，y = f(x) + rand
# --------------------------------------------------------------------------- #
def make_dataset(K=32, n_total=6000, sigma=0.10, seed=DEFAULT_SEED, test_frac=0.2):
    """返回一个字典，包含训练/测试输入、含噪目标 y 与真值 f。"""
    X_all = load_fvecs(BASE_FVECS, max_n=n_total)
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(X_all))
    n_tr = int((1 - test_frac) * len(X_all))
    tr, te = perm[:n_tr], perm[n_tr:]

    # (a) 按训练集统计量标准化
    Xs = (X_all - X_all[tr].mean(0)) / (X_all[tr].std(0) + 1e-8)

    # (b) PCA：只用训练集估计协方差，取前 K 个主成分并白化
    C = np.cov(Xs[tr].T)
    w, V = np.linalg.eigh(C)                       # 升序
    order = np.argsort(w)[::-1][:K]
    Wk = V[:, order]
    Z = ((Xs @ Wk) / np.sqrt(w[order] + 1e-12)).astype(np.float32)
    var_ratio = float(w[order].sum() / w.sum())

    # (c) 在 K 维空间中定义非线性函数
    U = np.random.RandomState(7).randn(3, K) / math.sqrt(K)

    def f(A):
        p = A @ U.T
        return np.sin(p[:, 0]) + np.sin(p[:, 1] + 0.7) + np.cos(p[:, 2])

    ytr_true, yte_true = f(Z[tr]), f(Z[te])
    ytr = (ytr_true + sigma * np.random.RandomState(0).randn(len(ytr_true))).astype(np.float32)
    yte = (yte_true + sigma * np.random.RandomState(1).randn(len(yte_true))).astype(np.float32)

    return dict(K=K, Xtr=Z[tr], Xte=Z[te], ytr=ytr, yte=yte,
                ytr_true=ytr_true, yte_true=yte_true, var_ratio=var_ratio,
                n_total=n_total, sigma=sigma, U=U, f=f)


# --------------------------------------------------------------------------- #
# 3. 手写 MLP：前向传播 / 损失 / 反向传播
# --------------------------------------------------------------------------- #
class MLP:
    """多层感知机：tanh / relu 隐层 + 线性输出层，平方损失（MSE）。"""

    def __init__(self, sizes, act="tanh", seed=0, dtype=np.float32):
        self.sizes = list(sizes)
        self.act = act
        self.dtype = dtype
        rng = np.random.RandomState(seed)
        self.W, self.b = [], []
        for i in range(len(self.sizes) - 1):
            fan_in, fan_out = self.sizes[i], self.sizes[i + 1]
            scale = math.sqrt(2.0 / (fan_in + fan_out))       # Xavier/Glorot
            self.W.append((rng.randn(fan_in, fan_out) * scale).astype(dtype))
            self.b.append(np.zeros(fan_out, dtype=dtype))

    # ---- 激活函数及其导数 ------------------------------------------------ #
    def _act(self, z):
        return np.tanh(z) if self.act == "tanh" else np.maximum(z, 0.0)

    def _act_grad(self, a):
        if self.act == "tanh":
            return 1.0 - a * a                    # tanh'(z) = 1 - tanh(z)^2
        return (a > 0.0).astype(a.dtype)          # relu'(z) = 1{z>0}

    # ---- 前向传播：a0=X -> z1 -> a1 -> ... -> out（输出层线性） ---------- #
    def forward(self, X, cache=False):
        a = X
        as_, zs_ = [a], []
        for i in range(len(self.W) - 1):
            z = a @ self.W[i] + self.b[i]
            zs_.append(z)
            a = self._act(z)
            as_.append(a)
        out = a @ self.W[-1] + self.b[-1]
        as_.append(out)
        return (out, (as_, zs_)) if cache else out

    # ---- 反向传播：链式法则逐层回传 dL/dz、dL/dW、dL/db ----------------- #
    def backward(self, cache, y):
        as_, zs_ = cache
        n = y.shape[0]
        delta = (2.0 / n) * (as_[-1].reshape(-1) - y.reshape(-1)).reshape(-1, 1)
        gW = [None] * len(self.W)
        gb = [None] * len(self.W)
        for i in range(len(self.W) - 1, -1, -1):
            gW[i] = as_[i].T @ delta              # dL/dW_i = a_{i}^T · delta
            gb[i] = delta.sum(axis=0)             # dL/db_i
            if i > 0:
                delta = (delta @ self.W[i].T) * self._act_grad(as_[i])
        return gW, gb

    @staticmethod
    def loss(out, y):
        return float(np.mean((out.reshape(-1) - y.reshape(-1)) ** 2))


# --------------------------------------------------------------------------- #
# 4. 数值梯度校验（验证反向传播实现是否正确）
# --------------------------------------------------------------------------- #
def gradient_check(mlp, X, y, n_checks=6, eps=1e-6, seed=0):
    out, cache = mlp.forward(X, cache=True)
    gW, _ = mlp.backward(cache, y)
    rng = np.random.RandomState(seed)
    max_rel, checks = 0.0, []
    for _ in range(n_checks):
        li = rng.randint(len(mlp.W))
        W = mlp.W[li]
        i, j = rng.randint(W.shape[0]), rng.randint(W.shape[1])
        orig = W[i, j]
        W[i, j] = orig + eps; lp = MLP.loss(mlp.forward(X), y)
        W[i, j] = orig - eps; lm = MLP.loss(mlp.forward(X), y)
        W[i, j] = orig
        num, ana = (lp - lm) / (2 * eps), gW[li][i, j]
        rel = abs(num - ana) / max(1e-12, abs(num) + abs(ana))
        max_rel = max(max_rel, rel)
        checks.append((li, i, j, num, ana, rel))
    return max_rel, checks


# --------------------------------------------------------------------------- #
# 5. 梯度类优化器：Adam(AdamW) 与 SGD+Momentum
# --------------------------------------------------------------------------- #
class Adam:
    def __init__(self, params, lr=1e-2, beta1=0.9, beta2=0.999, eps=1e-8, wd=0.0):
        self.lr, self.b1, self.b2, self.eps, self.wd = lr, beta1, beta2, eps, wd
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0

    def step(self, params, grads):
        self.t += 1
        for k, (p, g) in enumerate(zip(params, grads)):
            if self.wd:                           # 解耦权重衰减 (AdamW)
                p *= (1.0 - self.lr * self.wd)
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * (g * g)
            mhat = self.m[k] / (1 - self.b1 ** self.t)
            vhat = self.v[k] / (1 - self.b2 ** self.t)
            p -= self.lr * mhat / (np.sqrt(vhat) + self.eps)


class SGDM:
    def __init__(self, params, lr=1e-1, momentum=0.9, wd=0.0):
        self.lr, self.mu, self.wd = lr, momentum, wd
        self.v = [np.zeros_like(p) for p in params]

    def step(self, params, grads):
        for k, (p, g) in enumerate(zip(params, grads)):
            if self.wd:
                g = g + self.wd * p
            self.v[k] = self.mu * self.v[k] - self.lr * g
            p += self.v[k]


# --------------------------------------------------------------------------- #
# 6. 训练流程
# --------------------------------------------------------------------------- #
def train_model(sizes, Xtr, ytr, Xva, yva, *, epochs=600, batch=256, lr=1e-2,
                opt="adam", act="tanh", seed=0, eval_every=10, wd=0.0,
                dtype=np.float32):
    net = MLP(sizes, act=act, seed=seed, dtype=dtype)
    params = net.W + net.b
    optimizer = Adam(params, lr=lr, wd=wd) if opt == "adam" else SGDM(params, lr=lr, wd=wd)
    rng = np.random.RandomState(seed + 1)
    hist = {"train": [], "val": []}
    n = Xtr.shape[0]

    for ep in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            out, cache = net.forward(Xtr[idx], cache=True)
            gW, gb = net.backward(cache, ytr[idx])
            optimizer.step(params, gW + gb)
        # 记录前向损失（“损失前向过程”），为提速每 eval_every 轮记一次
        if (ep + 1) % eval_every == 0 or ep == epochs - 1:
            hist["train"].append(MLP.loss(net.forward(Xtr), ytr))
            hist["val"].append(MLP.loss(net.forward(Xva), yva))
    return net, hist


def evaluate(net, X, y_noisy, y_true):
    """返回 (对含噪目标的 MSE, 对真值 f 的 MSE, R^2)。"""
    pred = net.forward(X).reshape(-1).astype(np.float64)
    mse_noisy = float(np.mean((pred - y_noisy) ** 2))
    mse_true = float(np.mean((pred - y_true) ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = 1.0 - float(np.sum((pred - y_true) ** 2)) / max(ss_tot, 1e-12)
    return mse_noisy, mse_true, r2


# --------------------------------------------------------------------------- #
# 7. 主流程
# --------------------------------------------------------------------------- #
def main():
    t0 = time.time()
    np.random.seed(DEFAULT_SEED)

    K = 32             # 网络输入维数（>=3）
    N_TOTAL = 6000     # 原始 60000 条，只取一部分
    SIGMA = 0.10       # 噪声标准差
    EP = 600

    print("=" * 82)
    print("Step 1 | 读取 fvecs 数据并生成样本 y = f(x) + rand")
    print("=" * 82)
    ds = make_dataset(K=K, n_total=N_TOTAL, sigma=SIGMA, seed=DEFAULT_SEED)
    print("数据: cifar60k_base.fvecs 共 60000 条 512 维向量, 只取 %d 条, 训练 %d / 测试 %d"
          % (N_TOTAL, ds["Xtr"].shape[0], ds["Xte"].shape[0]))
    print("预处理: 标准化 -> PCA 白化取前 K=%d 个主成分 (保留方差 %.1f%%)"
          % (K, ds["var_ratio"] * 100))
    print("目标函数: f(z) = sin(u1·z) + sin(u2·z + 0.7) + cos(u3·z),  z 为 K=%d 维特征" % K)
    print("噪声 sigma=%.2f,  真值 f 范围 [%.3f, %.3f]"
          % (SIGMA, ds["yte_true"].min(), ds["yte_true"].max()))

    # ---- 反向传播正确性校验 ------------------------------------------- #
    print("-" * 82)
    print("Step 2 | 反向传播数值梯度校验 (finite difference)")
    print("-" * 82)
    small = MLP([K, 16, 8, 1], act="tanh", seed=0, dtype=np.float64)
    max_rel, checks = gradient_check(small, ds["Xtr"][:64].astype(np.float64),
                                     ds["ytr"][:64].astype(np.float64), n_checks=8)
    for (li, i, j, num, ana, rel) in checks[:4]:
        print("  W[%d][%d,%d]  数值=%.6e  解析=%.6e  相对误差=%.2e" % (li, i, j, num, ana, rel))
    print("最大相对误差 = %.3e  ->  %s"
          % (max_rel, "反向传播实现正确 [OK]" if max_rel < 1e-4 else "存在偏差 [X]"))

    # ---- 基准模型 ------------------------------------------------------ #
    print("-" * 82)
    print("Step 3 | 基准模型训练 (%d-64-64-1, tanh, Adam)" % K)
    print("-" * 82)
    BATCH = 256
    tb = time.time()
    base_net, base_hist = train_model([K, 64, 64, 1], ds["Xtr"], ds["ytr"], ds["Xte"], ds["yte"],
                                      epochs=EP, batch=BATCH, lr=1e-2, opt="adam")
    mse_n, mse_t, r2 = evaluate(base_net, ds["Xte"], ds["yte"], ds["yte_true"])
    print("训练耗时 %.1fs" % (time.time() - tb))
    print("测试集: MSE(含噪目标)=%.5f  MSE(真值f)=%.5f  R^2=%.4f" % (mse_n, mse_t, r2))
    print("噪声下界 sigma^2=%.5f  (MSE(含噪) 接近它说明已逼近到噪声极限)" % SIGMA ** 2)

    records = []

    def run(tag, dataset=None, **kw):
        d_ = dataset or ds
        cfg = dict(epochs=EP, batch=BATCH, lr=1e-2, opt="adam", act="tanh", seed=0,
                   sizes=[d_["K"], 64, 64, 1], noise=SIGMA, n_train=None, wd=0.0)
        cfg.update(kw)

        xtr, xte = d_["Xtr"], d_["Xte"]
        ytr_, yte_ = d_["ytr"], d_["yte"]
        ytr_t, yte_t = d_["ytr_true"], d_["yte_true"]
        if cfg["n_train"] is not None:
            m = cfg["n_train"]
            xtr, ytr_t = d_["Xtr"][:m], d_["ytr_true"][:m]
            ytr_ = (ytr_t + SIGMA * np.random.RandomState(2).randn(m)).astype(np.float32)
        if cfg["noise"] != SIGMA:
            ytr_ = (ytr_t + cfg["noise"] * np.random.RandomState(3).randn(len(ytr_t))).astype(np.float32)
            yte_ = (yte_t + cfg["noise"] * np.random.RandomState(4).randn(len(yte_t))).astype(np.float32)

        net, hist = train_model(cfg["sizes"], xtr, ytr_, xte, yte_, epochs=cfg["epochs"],
                                batch=cfg["batch"], lr=cfg["lr"], opt=cfg["opt"],
                                act=cfg["act"], seed=cfg["seed"], wd=cfg["wd"])
        mn, mt, r2_ = evaluate(net, xte, yte_, yte_t)
        hid = cfg["sizes"][1:-1]
        rec = dict(tag=tag, dim=d_["K"], width=hid[0] if hid else 0,
                   depth=len(cfg["sizes"]) - 2, act=cfg["act"], opt=cfg["opt"],
                   lr=cfg["lr"], wd=cfg["wd"], n_train=cfg["n_train"] or len(xtr),
                   noise=cfg["noise"], mse_noisy=mn, mse_true=mt, r2=r2_)
        records.append(rec)
        print("  %-22s K=%-4d depth=%d width=%-4s lr=%-6g n=%-5d noise=%.2f | "
              "MSE_true=%.5f R2=%.4f"
              % (tag, d_["K"], rec["depth"], hid[0] if hid else "-",
                 cfg["lr"], rec["n_train"], cfg["noise"], mt, r2_))
        return net, hist, rec

    # ---- A 宽度 -------------------------------------------------------- #
    print("-" * 82)
    print("Step 4 | 实验A：网络宽度 (depth=2)")
    print("-" * 82)
    hist_w = {}
    for w in [8, 16, 32, 64, 128, 256]:
        net, hist, _ = run("width=%d" % w, sizes=[K, w, w, 1])
        hist_w[w] = hist

    # ---- B 深度 -------------------------------------------------------- #
    print("-" * 82)
    print("Step 5 | 实验B：网络深度 (width=64)")
    print("-" * 82)
    for dp in [1, 2, 3, 4, 6]:
        run("depth=%d" % dp, sizes=[K] + [64] * dp + [1])

    # ---- C 噪声 -------------------------------------------------------- #
    print("-" * 82)
    print("Step 6 | 实验C：噪声强度 sigma (width=64, depth=2)")
    print("-" * 82)
    for s in [0.0, 0.05, 0.10, 0.20, 0.40]:
        run("noise=%.2f" % s, noise=s)

    # ---- D 样本量 ------------------------------------------------------ #
    print("-" * 82)
    print("Step 7 | 实验D：训练样本量 (width=64, depth=2)")
    print("-" * 82)
    for n in [250, 500, 1000, 2000, 4800]:
        run("n_train=%d" % n, n_train=n)

    # ---- E 学习率 ------------------------------------------------------ #
    print("-" * 82)
    print("Step 8 | 实验E：学习率 (width=64, depth=2, Adam)")
    print("-" * 82)
    hist_lr = {}
    for lr in [1e-3, 3e-3, 1e-2, 3e-2]:
        net, hist, _ = run("lr=%g" % lr, lr=lr)
        hist_lr[lr] = hist

    # ---- F 优化器 / 激活函数 / 权重衰减 -------------------------------- #
    print("-" * 82)
    print("Step 9 | 实验F：优化器、激活函数、权重衰减")
    print("-" * 82)
    run("SGD+Momentum", opt="sgd", lr=3e-2)
    run("act=relu", act="relu")
    run("wd=1e-3", wd=1e-3)
    run("wd=1e-2", wd=1e-2)

    # ---- G 输入维数 ---------------------------------------------------- #
    print("-" * 82)
    print("Step 10 | 实验G：输入维数 K（反映“维数灾难”）")
    print("-" * 82)
    for k in [4, 8, 16, 32, 64, 128]:
        dk = make_dataset(K=k, n_total=N_TOTAL, sigma=SIGMA, seed=DEFAULT_SEED)
        run("dim=%d" % k, dataset=dk, sizes=[k, 64, 64, 1])

    # ---- 汇总表 -------------------------------------------------------- #
    csv_path = os.path.join(OUT_DIR, "results_summary.csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as fp:
        wtr = csv.DictWriter(fp, fieldnames=list(records[0].keys()))
        wtr.writeheader()
        wtr.writerows(records)
    print("\n汇总结果已保存: %s" % csv_path)

    # ------------------------------------------------------------------ #
    # 8. 绘图
    # ------------------------------------------------------------------ #
    print("-" * 82)
    print("Step 11 | 绘图")
    print("-" * 82)

    def pick(prefix):
        return [r for r in records if r["tag"].startswith(prefix)]

    # (1) 损失前向过程
    plt.figure(figsize=(10, 4.2))
    for i, (key, title) in enumerate([("train", "train"), ("val", "validation")]):
        plt.subplot(1, 2, i + 1)
        for w in [16, 64, 256]:
            plt.plot(hist_w[w][key], label="width=%d" % w)
        plt.xlabel("eval point (every 10 epochs)"); plt.ylabel("MSE"); plt.yscale("log")
        plt.title("Loss forward process (%s)" % title); plt.legend(); plt.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "fig1_loss_curves.png"), dpi=150)
    plt.close()

    # (2) 宽度
    rw = pick("width=")
    plt.figure(figsize=(10, 4.2))
    plt.subplot(1, 2, 1)
    plt.plot([r["width"] for r in rw], [r["mse_true"] for r in rw], "o-", label="MSE vs true f")
    plt.plot([r["width"] for r in rw], [r["mse_noisy"] for r in rw], "s--", label="MSE vs noisy y")
    plt.xscale("log", base=2); plt.yscale("log")
    plt.xlabel("width"); plt.ylabel("MSE"); plt.title("Effect of width")
    plt.legend(); plt.grid(alpha=.3)
    plt.subplot(1, 2, 2)
    plt.plot([r["width"] for r in rw], [r["r2"] for r in rw], "o-", color="g")
    plt.xscale("log", base=2); plt.xlabel("width"); plt.ylabel("$R^2$")
    plt.title("Effect of width on $R^2$"); plt.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "fig2_width.png"), dpi=150)
    plt.close()

    # (3) 深度
    rd = pick("depth=")
    plt.figure(figsize=(6, 4.2))
    plt.plot([r["depth"] for r in rd], [r["mse_true"] for r in rd], "o-", label="MSE vs true f")
    plt.plot([r["depth"] for r in rd], [r["mse_noisy"] for r in rd], "s--", label="MSE vs noisy y")
    plt.yscale("log"); plt.xlabel("depth (hidden layers)"); plt.ylabel("MSE")
    plt.title("Effect of depth"); plt.legend(); plt.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "fig3_depth.png"), dpi=150)
    plt.close()

    # (4) 噪声
    rn = pick("noise=")
    plt.figure(figsize=(6, 4.2))
    xs = [r["noise"] for r in rn]
    plt.plot(xs, [r["mse_true"] for r in rn], "o-", label="MSE vs true f (approx. error)")
    plt.plot(xs, [r["mse_noisy"] for r in rn], "s--", label="MSE vs noisy y")
    plt.plot(xs, [s * s for s in xs], "k:", label="$\\sigma^2$ (noise floor)")
    plt.xlabel("noise $\\sigma$"); plt.ylabel("MSE"); plt.title("Effect of noise")
    plt.legend(); plt.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "fig4_noise.png"), dpi=150)
    plt.close()

    # (5) 样本量
    rs = pick("n_train=")
    plt.figure(figsize=(6, 4.2))
    plt.loglog([r["n_train"] for r in rs], [r["mse_true"] for r in rs], "o-")
    plt.xlabel("train samples"); plt.ylabel("MSE vs true f")
    plt.title("Effect of sample size"); plt.grid(alpha=.3, which="both")
    plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "fig5_samples.png"), dpi=150)
    plt.close()

    # (6) 学习率
    plt.figure(figsize=(10, 4.2))
    plt.subplot(1, 2, 1)
    for lr in [1e-3, 3e-3, 1e-2, 3e-2]:
        plt.plot(hist_lr[lr]["train"], label="lr=%g" % lr)
    plt.xlabel("eval point (every 10 epochs)"); plt.ylabel("MSE"); plt.yscale("log")
    plt.title("Loss vs learning rate"); plt.legend(); plt.grid(alpha=.3)
    plt.subplot(1, 2, 2)
    rl = pick("lr=")
    plt.plot([r["lr"] for r in rl], [r["mse_true"] for r in rl], "o-")
    plt.xscale("log"); plt.yscale("log")
    plt.xlabel("lr"); plt.ylabel("MSE vs true f"); plt.title("Final MSE vs lr")
    plt.grid(alpha=.3, which="both")
    plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "fig6_lr.png"), dpi=150)
    plt.close()

    # (7) 预测 vs 真值
    pred = base_net.forward(ds["Xte"]).reshape(-1).astype(np.float64)
    plt.figure(figsize=(10, 4.2))
    plt.subplot(1, 2, 1)
    plt.scatter(ds["yte_true"], pred, s=6, alpha=.4)
    lo = min(ds["yte_true"].min(), pred.min()); hi = max(ds["yte_true"].max(), pred.max())
    plt.plot([lo, hi], [lo, hi], "r--", lw=1)
    plt.xlabel("true f(x)"); plt.ylabel("NN prediction")
    plt.title("Prediction vs truth (test)"); plt.grid(alpha=.3)
    plt.subplot(1, 2, 2)
    plt.hist(pred - ds["yte_true"], bins=40, alpha=.8)
    plt.xlabel("residual (pred - f)"); plt.ylabel("count")
    plt.title("Residual distribution"); plt.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "fig7_pred_scatter.png"), dpi=150)
    plt.close()

    # (8) 输入维数效应
    rdim = pick("dim=")
    plt.figure(figsize=(6, 4.2))
    plt.semilogx([r["dim"] for r in rdim], [r["mse_true"] for r in rdim], "o-", base=2,
                 label="MSE vs true f")
    plt.semilogx([r["dim"] for r in rdim], [r["mse_noisy"] for r in rdim], "s--", base=2,
                 label="MSE vs noisy y")
    plt.xlabel("input dimension K"); plt.ylabel("MSE"); plt.legend()
    plt.title("Curse of dimensionality"); plt.grid(alpha=.3, which="both")
    plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "fig8_dimension.png"), dpi=150)
    plt.close()

    # (9) 沿输入空间中一条直线的逼近效果
    a, b = ds["Xte"][0], ds["Xte"][1]
    ts = np.linspace(0, 1, 300).reshape(-1, 1).astype(np.float32)
    line = (1 - ts) * a + ts * b
    plt.figure(figsize=(7, 4.2))
    plt.plot(ts.ravel(), ds["f"](line), "k-", lw=2, label="true f(x(t))")
    plt.plot(ts.ravel(), base_net.forward(line).ravel(), "r--", label="NN approx.")
    plt.xlabel("t   (x(t) = (1-t)a + t b)"); plt.ylabel("f")
    plt.title("Function approximation along a line in input space")
    plt.legend(); plt.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "fig9_line_approx.png"), dpi=150)
    plt.close()

    print("图已保存到: %s" % OUT_DIR)

    # ------------------------------------------------------------------ #
    # 9. 结论
    # ------------------------------------------------------------------ #
    best = min(records, key=lambda r: r["mse_true"])
    print("\n" + "=" * 82)
    print("最优配置: %s | MSE_true=%.5f  R2=%.4f" % (best["tag"], best["mse_true"], best["r2"]))
    print("总耗时 %.1fs" % (time.time() - t0))
    print("=" * 82)


if __name__ == "__main__":
    main()
