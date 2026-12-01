# -*- coding: utf-8 -*-
"""
多臂老虎机实验：ε-贪心 vs UCB1 的效率对比

实验环境（经典 10 臂高斯测试台，Sutton & Barto 第 2 章）：
    - K = 10 个臂，每个臂的真实期望收益 q*(a) ~ N(0, 1)
    - 拉动臂 a 得到奖励 r = q*(a) + N(0, 1)
    - q*(a) 在每个 episode 中重新采样，平均 2000 次独立重复实验

对比算法：
    - ε-贪心 (ε = 0.1)：以 0.1 的概率随机探索，否则选择当前估值最高的臂
    - UCB1 (c = 2)：按 Q(a) + c*sqrt(ln t / N(a)) 选择，未探索的臂优先

评价指标（"效率"的三个不同侧面）：
    1. 每步平均奖励      —— 学习过程中实际收益的高低
    2. 最优臂选择率(%)   —— 决策正确率的收敛速度
    3. 累积遗憾          —— 与始终选择最优臂相比少拿的收益总量，越小越高效
"""

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# ---------------------------- 实验参数 ----------------------------
K = 10            # 臂的数量
STEPS = 1000      # 每个 episode 的步数
RUNS = 2000       # 独立重复实验次数
EPS = 0.1         # ε-贪心的探索率
C = 2.0           # UCB1 的探索系数
SEED = 42


# ---------------------------- 策略定义 ----------------------------
def epsilon_greedy(eps):
    """ε-贪心：以 eps 概率随机探索，以 1-eps 概率选当前估值最高的臂。"""

    def select(Q, N, t, rng):
        runs = Q.shape[0]
        explore = rng.random(runs) < eps
        random_arm = rng.integers(0, K, size=runs)
        greedy_arm = Q.argmax(axis=1)
        return np.where(explore, random_arm, greedy_arm)

    return select


def ucb1(c):
    """UCB1：选择 Q(a) + c*sqrt(ln t / N(a)) 最大的臂，未探索的臂优先。"""

    def select(Q, N, t, rng):
        bonus = c * np.sqrt(np.log(t) / np.maximum(N, 1))
        score = Q + bonus
        score[N == 0] = np.inf          # 未拉过的臂赋予无穷大置信上界
        return score.argmax(axis=1)

    return select


# ---------------------------- 模拟主循环 ----------------------------
def simulate(selector, rng):
    """返回逐 run 的奖励、最优臂指示、瞬时遗憾，形状均为 (RUNS, STEPS)。"""
    q_star = rng.normal(0.0, 1.0, size=(RUNS, K))   # 每个 episode 重新采样真实价值
    best_value = q_star.max(axis=1)                 # 该 episode 的最优臂价值
    best_arm = q_star.argmax(axis=1)

    Q = np.zeros((RUNS, K))    # 各臂的样本均值估计
    N = np.zeros((RUNS, K))    # 各臂的拉动次数
    rows = np.arange(RUNS)

    rewards = np.zeros((RUNS, STEPS))
    is_optimal = np.zeros((RUNS, STEPS), dtype=bool)
    regret = np.zeros((RUNS, STEPS))

    for t in range(STEPS):
        if t == 0:
            # 第一步双方都是无信息的，统一随机选臂，保证比较公平
            arm = rng.integers(0, K, size=RUNS)
        else:
            arm = selector(Q, N, t, rng)

        value = q_star[rows, arm]
        r = value + rng.normal(0.0, 1.0, size=RUNS)

        N[rows, arm] += 1
        Q[rows, arm] += (r - Q[rows, arm]) / N[rows, arm]   # 增量式均值更新

        rewards[:, t] = r
        is_optimal[:, t] = (arm == best_arm)
        regret[:, t] = best_value - value

    return rewards, is_optimal, regret


# ---------------------------- 运行实验 ----------------------------
def main():
    rng = np.random.default_rng(SEED)
    algorithms = {
        "ε-贪心 (ε=0.1)": epsilon_greedy(EPS),
        "UCB1 (c=2)": ucb1(C),
    }

    results = {}
    for name, selector in algorithms.items():
        rewards, is_optimal, regret = simulate(selector, rng)
        results[name] = {
            "avg_reward": rewards.mean(axis=0),                  # (STEPS,)
            "optimal_rate": is_optimal.mean(axis=0) * 100.0,     # 百分比
            "cum_regret": regret.cumsum(axis=1).mean(axis=0),    # 平均累积遗憾
        }

    # ------------------------- 数值汇总 -------------------------
    print(f"{'算法':<18}{'最终平均奖励':>14}{'后100步最优率':>16}{'累积遗憾(T=1000)':>20}")
    print("-" * 70)
    for name, res in results.items():
        print(
            f"{name:<18}"
            f"{res['avg_reward'][-100:].mean():>14.3f}"
            f"{res['optimal_rate'][-100:].mean():>15.1f}%"
            f"{res['cum_regret'][-1]:>20.1f}"
        )

    # ------------------------- 绘图 -------------------------
    x = np.arange(1, STEPS + 1)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    panels = [
        ("avg_reward", "平均奖励", "每步平均奖励"),
        ("optimal_rate", "最优臂选择率", "最优臂选择率 (%)"),
        ("cum_regret", "累积遗憾", "平均累积遗憾"),
    ]
    for ax, (key, title, ylabel) in zip(axes, panels):
        for name, res in results.items():
            ax.plot(x, res[key], linewidth=1.6, label=name)
        ax.set_title(title, fontsize=12)
        ax.set_xlabel("步数 t")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=9)

    fig.suptitle("多臂老虎机实验：ε-贪心 vs UCB1（10 臂，2000 次独立重复，均值曲线）", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig("bandit_comparison.png", dpi=150)
    print("\n图像已保存：bandit_comparison.png")

    # ------------------------- 导出原始曲线 -------------------------
    header = "step," + ",".join(
        f"{name}_{k}" for name in results for k in ("avg_reward", "optimal_rate", "cum_regret")
    )
    columns = [x]
    for name in results:
        columns += [
            results[name]["avg_reward"],
            results[name]["optimal_rate"],
            results[name]["cum_regret"],
        ]
    np.savetxt(
        "bandit_results.csv",
        np.column_stack(columns),
        delimiter=",",
        header=header,
        comments="",
        fmt="%.6f",
    )
    print("曲线数据已保存：bandit_results.csv")


if __name__ == "__main__":
    main()
