# -*- coding: utf-8 -*-
"""
基于 IVF-PQ 的 K 近邻查询实验
数据: cifar60k_base.fvecs (60000 x 512) / cifar60k_query.fvecs (1000 x 512)

实验内容:
  1) 随机选取待查样本, 并把它们从底库(训练集)中剔除, 避免"精度恒为 100%"的假象
  2) 用 IVF-PQ 做 K 近邻查询, 考察三组参数的影响:
       - nprobe         : 检索时探测的倒排单元(簇)个数
       - dsub (= d/M)   : PQ 子空间维数, 等价于改变子量化器个数 M
       - S  (= 2^nbits) : 每个子码本(码字)大小
  3) 指标: Recall@10 / Recall@1 与平均单次查询耗时, 并以暴力精确检索作为 Ground Truth
"""
import os
import json
import time
import numpy as np
import faiss
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(DATA_DIR, "results")
os.makedirs(OUT_DIR, exist_ok=True)

# ---------------- 全局实验设置 ----------------
SEED = 2026
K = 10            # K 近邻
N_DB = 30000      # 从 6 万底库中随机抽取的规模(作业允许只取一部分)
N_QUERY = 200     # 随机选取的待查样本数
NLIST = 128       # IVF 倒排单元(簇)个数, 经验取 ~sqrt(N_DB)
REPEATS = 3       # 计时重复次数, 取中位数

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


# ---------------- 工具函数 ----------------
def read_fvecs(path):
    """读取 .fvecs 文件(每行: int32 维度 + dim 个 float32), 返回 float32 二维数组"""
    a = np.fromfile(path, dtype=np.int32)
    dim = int(a[0])
    a = a.reshape(-1, dim + 1)
    return a[:, 1:].view(np.float32).copy()


def row_view(x):
    """把每一行看成一个字节块, 便于做精确匹配(去重)"""
    x = np.ascontiguousarray(x)
    return x.view(np.dtype((np.void, x.dtype.itemsize * x.shape[1]))).ravel()


def recall_at(results, gt, k):
    """平均 Recall@k: 返回结果的前 k 个与前 k 个真值的交集比例"""
    n = gt.shape[0]
    hit = 0
    for i in range(n):
        r = results[i, :k]
        r = r[r >= 0]
        hit += len(set(r.tolist()) & set(gt[i, :k].tolist()))
    return hit / (n * k)


def timed_search(index, queries, nprobe=None, repeats=REPEATS):
    """执行检索并返回 (中位耗时秒, 每条查询平均毫秒, 结果索引)"""
    if nprobe is not None:
        index.nprobe = nprobe
    index.search(queries[: min(5, len(queries))], K)  # 预热
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        _, I = index.search(queries, K)
        ts.append(time.perf_counter() - t0)
    t = float(np.median(ts))
    return t, t / len(queries) * 1000.0, I


def make_ivfpq(db, nlist, M, nbits):
    d = db.shape[1]
    quantizer = faiss.IndexFlatL2(d)
    index = faiss.IndexIVFPQ(quantizer, d, nlist, M, nbits, faiss.METRIC_L2)
    index.train(db)
    index.add(db)
    return index


def make_ivfflat(db, nlist):
    d = db.shape[1]
    index = faiss.IndexIVFFlat(faiss.IndexFlatL2(d), d, nlist, faiss.METRIC_L2)
    index.train(db)
    index.add(db)
    return index


def curve(index, queries, gt, nprobes):
    """在一组 nprobe 上评估, 返回记录列表"""
    rows = []
    for np_ in nprobes:
        t, tq, I = timed_search(index, queries, nprobe=np_)
        rows.append(
            dict(
                nprobe=int(np_),
                recall10=recall_at(I, gt, 10),
                recall1=recall_at(I, gt, 1),
                total_ms=t * 1000.0,
                per_query_ms=tq,
            )
        )
    return rows


def save_csv(rows, path, header):
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(header) + "\n")
        for r in rows:
            f.write(",".join(str(r[h]) for h in header) + "\n")


# ---------------- 主流程 ----------------
def main():
    rng = np.random.default_rng(SEED)

    print("[1] 读取数据 ...")
    xb = read_fvecs(os.path.join(DATA_DIR, "cifar60k_base.fvecs"))
    xq = read_fvecs(os.path.join(DATA_DIR, "cifar60k_query.fvecs"))
    d = xb.shape[1]
    print(f"    base={xb.shape}, query={xq.shape}, dim={d}")

    # --- 随机选取待查样本 ---
    q_sel = np.sort(rng.choice(xq.shape[0], N_QUERY, replace=False))
    queries = np.ascontiguousarray(xq[q_sel])

    # --- 关键: 把待查样本从底库中剔除 ---
    hit = np.isin(row_view(xb), row_view(queries))
    print(f"[2] 待查样本命中底库的条数(被剔除): {int(hit.sum())}")
    db_pool = xb[~hit]

    # --- 随机抽取一部分作为底库 ---
    n_db = min(N_DB, db_pool.shape[0])
    sel = rng.choice(db_pool.shape[0], n_db, replace=False)
    db = np.ascontiguousarray(db_pool[sel])
    print(f"    底库规模 N_DB={n_db}")

    # --- 精确 Ground Truth ---
    print("[3] 计算精确 KNN 作为 Ground Truth ...")
    flat = faiss.IndexFlatL2(d)
    flat.add(db)
    t0 = time.perf_counter()
    _, gt = flat.search(queries, K)
    t_flat = time.perf_counter() - t0
    t_flat_per_q = t_flat / len(queries) * 1000.0
    print(f"    暴力检索单条耗时 ~= {t_flat_per_q:.3f} ms")

    summary = dict(
        dim=int(d),
        base_total=int(xb.shape[0]),
        query_total=int(xq.shape[0]),
        n_db=int(n_db),
        n_query=int(len(queries)),
        K=int(K),
        nlist=int(NLIST),
        removed_from_db=int(hit.sum()),
        brute_force_per_query_ms=float(t_flat_per_q),
    )

    # --- 待查样本是否本就藏在底库中(统计整个 query 集合) ---
    q_in_base = int(np.isin(row_view(xq), row_view(xb)).sum())
    print(f"    query 全集中本就出现在 base 中的条数: {q_in_base}/{xq.shape[0]}")
    summary_extra = dict(query_in_base=q_in_base)

    # ---------------- 实验 0: 是否剔除待查样本的对照 ----------------
    print("[4] 实验0: 待查样本未剔除 vs 已剔除 ...")
    # 未剔除: 把与待查样本重复的底库行一并放进索引; 真值也在"混入后"的底库上重算
    db_with_q = np.ascontiguousarray(np.vstack([db, xb[hit]])) if hit.sum() > 0 else db
    gt_q = faiss.IndexFlatL2(d)
    gt_q.add(db_with_q)
    _, gt_bad_I = gt_q.search(queries, K)
    idx_bad = make_ivfpq(db_with_q, NLIST, 16, 8)
    _, _, I_bad = timed_search(idx_bad, queries, nprobe=8)
    idx_ok = make_ivfpq(db, NLIST, 16, 8)
    _, _, I_ok = timed_search(idx_ok, queries, nprobe=8)
    ablation = [
        dict(setting="待查样本混入底库", recall1=recall_at(I_bad, gt_bad_I, 1), recall10=recall_at(I_bad, gt_bad_I, 10)),
        dict(setting="待查样本已剔除", recall1=recall_at(I_ok, gt, 1), recall10=recall_at(I_ok, gt, 10)),
    ]
    save_csv(ablation, os.path.join(OUT_DIR, "exp0_ablation.csv"), ["setting", "recall1", "recall10"])
    for r in ablation:
        print(f"    {r['setting']}: R@1={r['recall1']:.4f}, R@10={r['recall10']:.4f}")

    # ---------------- 实验 1: nprobe 的影响 ----------------
    print("[5] 实验1: nprobe 的影响 (M=16, S=256) ...")
    nprobes = [1, 2, 4, 8, 16, 32, 64, 128]
    idx_pq = make_ivfpq(db, NLIST, M=16, nbits=8)
    exp1 = curve(idx_pq, queries, gt, nprobes)
    for r in exp1:
        print(f"    nprobe={r['nprobe']:>3}: R@10={r['recall10']:.4f}, {r['per_query_ms']:.3f} ms/query")
    save_csv(exp1, os.path.join(OUT_DIR, "exp1_nprobe.csv"),
             ["nprobe", "recall1", "recall10", "total_ms", "per_query_ms"])

    # IVF-Flat 参考(不做 PQ 量化)
    idx_flat = make_ivfflat(db, NLIST)
    ref_flat = curve(idx_flat, queries, gt, nprobes)
    save_csv(ref_flat, os.path.join(OUT_DIR, "exp1b_ivfflat.csv"),
             ["nprobe", "recall1", "recall10", "total_ms", "per_query_ms"])

    # ---------------- 实验 2: dsub (=d/M) 的影响 ----------------
    print("[6] 实验2: 子空间维数 dsub 的影响 (S=256, nprobe=16) ...")
    exp2 = []
    for M in [4, 8, 16, 32, 64, 128]:
        if d % M != 0:
            continue
        dsub = d // M
        idx = make_ivfpq(db, NLIST, M=M, nbits=8)
        t, tq, I = timed_search(idx, queries, nprobe=16)
        bits = M * 8
        exp2.append(dict(
            M=M, dsub=dsub, S=256,
            recall1=recall_at(I, gt, 1), recall10=recall_at(I, gt, 10),
            per_query_ms=tq,
            bits_per_vec=bits,
            compression=d * 32 / bits,
            index_mb=n_db * (bits / 8 + 8) / 1024 / 1024,
        ))
        print(f"    M={M:>3} dsub={dsub:>3}: R@10={exp2[-1]['recall10']:.4f}, "
              f"{tq:.3f} ms/query, 压缩比={exp2[-1]['compression']:.0f}x")
        del idx
    save_csv(exp2, os.path.join(OUT_DIR, "exp2_dsub.csv"),
             ["M", "dsub", "S", "recall1", "recall10", "per_query_ms",
              "bits_per_vec", "compression", "index_mb"])

    # ---------------- 实验 3: 码本大小 S 的影响 ----------------
    print("[7] 实验3: 码本大小 S 的影响 (M=16, nprobe=16) ...")
    exp3 = []
    for nbits in [2, 3, 4, 6, 8]:
        S = 2 ** nbits
        idx = make_ivfpq(db, NLIST, M=16, nbits=nbits)
        t, tq, I = timed_search(idx, queries, nprobe=16)
        bits = 16 * nbits
        exp3.append(dict(
            nbits=nbits, S=S, M=16,
            recall1=recall_at(I, gt, 1), recall10=recall_at(I, gt, 10),
            per_query_ms=tq,
            bits_per_vec=bits,
            compression=d * 32 / bits,
            index_mb=n_db * (bits / 8 + 8) / 1024 / 1024,
        ))
        print(f"    S={S:>3} (nbits={nbits}): R@10={exp3[-1]['recall10']:.4f}, "
              f"{tq:.3f} ms/query, 压缩比={exp3[-1]['compression']:.0f}x")
        del idx
    save_csv(exp3, os.path.join(OUT_DIR, "exp3_codesize.csv"),
             ["nbits", "S", "M", "recall1", "recall10", "per_query_ms",
              "bits_per_vec", "compression", "index_mb"])

    # ---------------- 绘图 ----------------
    print("[8] 绘图 ...")
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    x = [r["nprobe"] for r in exp1]
    ax[0].plot(x, [r["recall10"] for r in exp1], "o-", label="IVF-PQ (M=16,S=256)")
    ax[0].plot(x, [r["recall10"] for r in ref_flat], "s--", label="IVF-Flat (参考)")
    ax[0].set_xscale("log", base=2)
    ax[0].set_xlabel("nprobe"); ax[0].set_ylabel("Recall@10")
    ax[0].set_title("nprobe 对精度的影响"); ax[0].grid(alpha=.3); ax[0].legend()
    ax[1].plot(x, [r["per_query_ms"] for r in exp1], "o-", label="IVF-PQ")
    ax[1].plot(x, [r["per_query_ms"] for r in ref_flat], "s--", label="IVF-Flat")
    ax[1].set_xscale("log", base=2); ax[1].set_yscale("log")
    ax[1].set_xlabel("nprobe"); ax[1].set_ylabel("单条查询耗时 (ms)")
    ax[1].set_title("nprobe 对耗时的影响"); ax[1].grid(alpha=.3); ax[1].legend()
    fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR, "fig1_nprobe.png"), dpi=150); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    xs = [r["dsub"] for r in exp2]
    ax[0].plot(xs, [r["recall10"] for r in exp2], "o-", color="tab:green")
    for r in exp2:
        ax[0].annotate(f"M={r['M']}", (r["dsub"], r["recall10"]),
                       textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9)
    ax[0].set_xscale("log", base=2)
    ax[0].set_xlabel("子空间维数 dsub = d/M"); ax[0].set_ylabel("Recall@10")
    ax[0].set_title("dsub 对精度的影响 (S=256, nprobe=16)"); ax[0].grid(alpha=.3)
    ax[1].plot(xs, [r["per_query_ms"] for r in exp2], "o-", color="tab:orange")
    ax[1].set_xscale("log", base=2)
    ax[1].set_xlabel("子空间维数 dsub = d/M"); ax[1].set_ylabel("单条查询耗时 (ms)")
    ax[1].set_title("dsub 对耗时的影响"); ax[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR, "fig2_dsub.png"), dpi=150); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    xs = [r["S"] for r in exp3]
    ax[0].plot(xs, [r["recall10"] for r in exp3], "o-", color="tab:red")
    ax[0].set_xscale("log", base=2)
    ax[0].set_xlabel("码本大小 S"); ax[0].set_ylabel("Recall@10")
    ax[0].set_title("码本大小 S 对精度的影响 (M=16, nprobe=16)"); ax[0].grid(alpha=.3)
    ax[1].plot(xs, [r["compression"] for r in exp3], "o-", color="tab:purple")
    ax[1].set_xscale("log", base=2); ax[1].set_yscale("log", base=2)
    ax[1].set_xlabel("码本大小 S"); ax[1].set_ylabel("压缩比 (原始/PQ编码)")
    ax[1].set_title("码本大小 S 与压缩比"); ax[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR, "fig3_codesize.png"), dpi=150); plt.close(fig)

    # 精度-耗时 trade-off
    fig, ax = plt.subplots(figsize=(6.4, 5))
    ax.plot([r["per_query_ms"] for r in exp1], [r["recall10"] for r in exp1], "o-", label="nprobe↑")
    ax.plot([r["per_query_ms"] for r in ref_flat], [r["recall10"] for r in ref_flat], "s--", label="IVF-Flat")
    ax.axhline(1.0, color="gray", ls=":", label="精确检索上限")
    ax.set_xscale("log")
    ax.set_xlabel("单条查询耗时 (ms)"); ax.set_ylabel("Recall@10")
    ax.set_title("精度-耗时权衡"); ax.grid(alpha=.3); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR, "fig4_tradeoff.png"), dpi=150); plt.close(fig)

    summary["exp1"] = exp1
    summary["exp2"] = exp2
    summary["exp3"] = exp3
    summary["exp0"] = ablation
    summary["ivf_flat_ref"] = ref_flat
    summary["query_in_base"] = q_in_base
    with open(os.path.join(OUT_DIR, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("[done] 结果已保存到", OUT_DIR)


if __name__ == "__main__":
    main()
