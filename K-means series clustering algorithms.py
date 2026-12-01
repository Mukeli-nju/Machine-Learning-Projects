import os
import sys
import time
import json
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "libs"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.metrics import silhouette_score, calinski_harabasz_score
import faiss

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "cifar60k_base.fvecs")
OUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)


def read_fvecs(path):
    with open(path, "rb") as f:
        d = np.fromfile(f, dtype=np.int32, count=1)[0]
    fsize = os.path.getsize(path)
    n = fsize // (4 + d * 4)
    data = np.fromfile(path, dtype=np.float32)
    data = data.reshape(n, d + 1)
    return data[:, 1:].astype(np.float32)


def compute_inertia(X, labels, centroids):
    inertia = 0.0
    for c in range(centroids.shape[0]):
        mask = labels == c
        if np.any(mask):
            diff = X[mask] - centroids[c]
            inertia += np.sum(diff * diff)
    return float(inertia)


def bisecting_kmeans(X, k, random_state=RANDOM_STATE):
    n = X.shape[0]
    clusters = [np.arange(n)]
    while len(clusters) < k:
        sses = []
        for c in clusters:
            cx = X[c]
            mu = cx.mean(axis=0)
            sses.append(np.sum((cx - mu) ** 2))
        idx = int(np.argmax(sses))
        cx = X[clusters[idx]]
        km = KMeans(n_clusters=2, n_init=1, random_state=random_state)
        sub = km.fit_predict(cx)
        c0 = clusters[idx][sub == 0]
        c1 = clusters[idx][sub == 1]
        clusters.pop(idx)
        clusters.append(c0)
        clusters.append(c1)
    labels = np.zeros(n, dtype=np.int32)
    centroids = np.zeros((k, X.shape[1]), dtype=np.float64)
    for i, c in enumerate(clusters):
        labels[c] = i
        centroids[i] = X[c].mean(axis=0)
    return labels, centroids


def safe_silhouette(X, labels, sample_size=5000):
    n_clusters = len(set(labels))
    if n_clusters < 2 or n_clusters >= len(labels):
        return float("nan")
    try:
        return float(silhouette_score(X, labels, sample_size=min(sample_size, len(labels)),
                                      random_state=RANDOM_STATE))
    except Exception:
        return float("nan")


def safe_ch(X, labels):
    n_clusters = len(set(labels))
    if n_clusters < 2 or n_clusters >= len(labels):
        return float("nan")
    try:
        return float(calinski_harabasz_score(X, labels))
    except Exception:
        return float("nan")


def run_classic_kmeans(X, k):
    t0 = time.perf_counter()
    km = KMeans(n_clusters=k, n_init=1, random_state=RANDOM_STATE, max_iter=300)
    labels = km.fit_predict(X)
    t = time.perf_counter() - t0
    return {
        "name": "Classic KMeans",
        "time": t,
        "inertia": float(km.inertia_),
        "n_iter": int(km.n_iter_),
        "silhouette": safe_silhouette(X, labels),
        "calinski_harabasz": safe_ch(X, labels),
        "labels": labels,
        "centroids": km.cluster_centers_,
    }


def run_minibatch_kmeans(X, k, batch_size):
    t0 = time.perf_counter()
    km = MiniBatchKMeans(n_clusters=k, batch_size=batch_size, n_init=1,
                         random_state=RANDOM_STATE, max_iter=300,
                         reassignment_ratio=0.01)
    labels = km.fit_predict(X)
    t = time.perf_counter() - t0
    return {
        "name": f"MiniBatch b={batch_size}",
        "time": t,
        "inertia": float(km.inertia_),
        "n_iter": int(km.n_iter_),
        "silhouette": safe_silhouette(X, labels),
        "calinski_harabasz": safe_ch(X, labels),
        "batch_size": batch_size,
        "labels": labels,
        "centroids": km.cluster_centers_,
    }


def run_bisecting_kmeans(X, k):
    t0 = time.perf_counter()
    labels, centroids = bisecting_kmeans(X, k)
    t = time.perf_counter() - t0
    inertia = compute_inertia(X, labels, centroids)
    return {
        "name": "Bisecting KMeans",
        "time": t,
        "inertia": inertia,
        "n_iter": None,
        "silhouette": safe_silhouette(X, labels),
        "calinski_harabasz": safe_ch(X, labels),
        "labels": labels,
        "centroids": centroids,
    }


def run_faiss_kmeans(X, k):
    X64 = np.ascontiguousarray(X.astype(np.float32))
    n, d = X64.shape
    t0 = time.perf_counter()
    kmeans = faiss.Kmeans(d, k, niter=300, nredo=1, seed=RANDOM_STATE, verbose=False)
    kmeans.train(X64)
    _, labels = kmeans.index.search(X64, 1)
    labels = labels.ravel()
    t = time.perf_counter() - t0
    centroids = kmeans.centroids
    inertia = compute_inertia(X64, labels, centroids)
    return {
        "name": "FAISS KMeans",
        "time": t,
        "inertia": inertia,
        "n_iter": None,
        "silhouette": safe_silhouette(X, labels),
        "calinski_harabasz": safe_ch(X, labels),
        "labels": labels,
        "centroids": centroids,
    }


def fmt(v, prec=4):
    if v is None:
        return "-"
    if isinstance(v, float) and (np.isnan(v)):
        return "NaN"
    if isinstance(v, float):
        return f"{v:.{prec}f}"
    return str(v)


MAX_SAMPLES = 10000


def main():
    print("Loading fvecs data ...")
    X_full = read_fvecs(DATA_PATH)
    print(f"Full data shape: {X_full.shape}, dtype={X_full.dtype}")
    n_full, d = X_full.shape

    if n_full > MAX_SAMPLES:
        rng = np.random.RandomState(RANDOM_STATE)
        idx = rng.choice(n_full, MAX_SAMPLES, replace=False)
        X = X_full[idx]
        print(f"Sampled {MAX_SAMPLES} vectors from {n_full} for faster experiments")
    else:
        X = X_full
    n, d = X.shape
    print(f"Using data shape: {X.shape}")

    k_values = [10, 50]
    batch_sizes = [128, 256, 512, 1024, 2048, 4096]

    all_results = {}
    for k in k_values:
        print(f"\n========== k = {k} ==========")
        res = []
        print("Running Classic KMeans ...")
        res.append(run_classic_kmeans(X, k))
        print(f"  time={res[-1]['time']:.3f}s, inertia={res[-1]['inertia']:.2f}")

        print("Running Bisecting KMeans ...")
        res.append(run_bisecting_kmeans(X, k))
        print(f"  time={res[-1]['time']:.3f}s, inertia={res[-1]['inertia']:.2f}")

        for b in batch_sizes:
            print(f"Running MiniBatch KMeans b={b} ...")
            r = run_minibatch_kmeans(X, k, b)
            res.append(r)
            print(f"  time={r['time']:.3f}s, inertia={r['inertia']:.2f}")

        print("Running FAISS KMeans ...")
        res.append(run_faiss_kmeans(X, k))
        print(f"  time={res[-1]['time']:.3f}s, inertia={res[-1]['inertia']:.2f}")

        all_results[k] = res

    summary = {"meta": {"n_full": n_full, "n_used": n, "dim": d, "max_samples": MAX_SAMPLES}}
    for k, res in all_results.items():
        classic_inertia = next(r["inertia"] for r in res if r["name"] == "Classic KMeans")
        rows = []
        for r in res:
            rows.append({
                "name": r["name"],
                "time_s": round(r["time"], 4),
                "inertia": round(r["inertia"], 2),
                "inertia_ratio_vs_classic": round(r["inertia"] / classic_inertia, 4) if classic_inertia > 0 else None,
                "silhouette": round(r["silhouette"], 4) if not np.isnan(r["silhouette"]) else None,
                "calinski_harabasz": round(r["calinski_harabasz"], 2) if not np.isnan(r["calinski_harabasz"]) else None,
                "n_iter": r["n_iter"],
                "batch_size": r.get("batch_size"),
            })
        summary[k] = rows

    with open(os.path.join(OUT_DIR, "results.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("\nSaved results.json")

    plot_results(all_results, summary)
    print("Saved plots.")
    return all_results, summary


def plot_results(all_results, summary):
    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False

    for k in all_results:
        res = all_results[k]
        classic = next(r for r in res if r["name"] == "Classic KMeans")

        names = [r["name"] for r in res]
        times = [r["time"] for r in res]
        inertias = [r["inertia"] for r in res]

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        axes[0].barh(names, times, color="steelblue")
        axes[0].set_xlabel("时间 (秒)")
        axes[0].set_title(f"运行时间对比 (k={k})")
        for i, v in enumerate(times):
            axes[0].text(v, i, f" {v:.3f}s", va="center", fontsize=8)

        axes[1].barh(names, inertias, color="coral")
        axes[1].set_xlabel("Inertia (SSE)")
        axes[1].set_title(f"聚类精度 Inertia 对比 (k={k})")
        for i, v in enumerate(inertias):
            axes[1].text(v, i, f" {v:.0f}", va="center", fontsize=8)
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, f"comparison_k{k}.png"), dpi=120)
        plt.close()

    for k in all_results:
        res = all_results[k]
        mb = [r for r in res if r["name"].startswith("MiniBatch")]
        mb.sort(key=lambda r: r["batch_size"])
        bs = [r["batch_size"] for r in mb]
        times = [r["time"] for r in mb]
        inertias = [r["inertia"] for r in mb]
        classic = next(r for r in res if r["name"] == "Classic KMeans")

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        axes[0].plot(bs, times, "o-", color="steelblue", label="MiniBatch")
        axes[0].axhline(classic["time"], color="red", linestyle="--", label="Classic KMeans")
        axes[0].set_xlabel("子样本量 b")
        axes[0].set_ylabel("时间 (秒)")
        axes[0].set_title(f"子样本量 b 对运行时间的影响 (k={k})")
        axes[0].set_xscale("log", base=2)
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        axes[1].plot(bs, inertias, "o-", color="coral", label="MiniBatch")
        axes[1].axhline(classic["inertia"], color="red", linestyle="--", label="Classic KMeans")
        axes[1].set_xlabel("子样本量 b")
        axes[1].set_ylabel("Inertia (SSE)")
        axes[1].set_title(f"子样本量 b 对 Inertia 的影响 (k={k})")
        axes[1].set_xscale("log", base=2)
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, f"minibatch_effect_k{k}.png"), dpi=120)
        plt.close()

    fig, ax = plt.subplots(figsize=(8, 5))
    klist = sorted(all_results.keys())
    cls_times = [next(r["time"] for r in all_results[k] if r["name"] == "Classic KMeans") for k in klist]
    faiss_times = [next(r["time"] for r in all_results[k] if r["name"] == "FAISS KMeans") for k in klist]
    bis_times = [next(r["time"] for r in all_results[k] if r["name"] == "Bisecting KMeans") for k in klist]
    mb_times = [min(r["time"] for r in all_results[k] if r["name"].startswith("MiniBatch")) for k in klist]
    x = np.arange(len(klist))
    w = 0.2
    ax.bar(x - 1.5 * w, cls_times, w, label="Classic KMeans")
    ax.bar(x - 0.5 * w, mb_times, w, label="MiniBatch (最快b)")
    ax.bar(x + 0.5 * w, bis_times, w, label="Bisecting KMeans")
    ax.bar(x + 1.5 * w, faiss_times, w, label="FAISS KMeans")
    ax.set_xticks(x)
    ax.set_xticklabels([f"k={k}" for k in klist])
    ax.set_ylabel("时间 (秒)")
    ax.set_title("各算法运行时间对比 (含 FAISS)")
    ax.legend()
    for i in range(len(klist)):
        for j, v in enumerate([cls_times[i], mb_times[i], bis_times[i], faiss_times[i]]):
            ax.text(x[i] + (j - 1.5) * w, v, f"{v:.2f}", ha="center", va="bottom", fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "efficiency_comparison.png"), dpi=120)
    plt.close()


if __name__ == "__main__":
    main()
