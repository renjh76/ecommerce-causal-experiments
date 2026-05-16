"""A/B 测试事后分析工具集.

本模块聚焦实验上线 / 结束后的统计推断,涵盖业界先进技术:

- 自动假设检验调度(t / Mann-Whitney / χ²,按指标类型与正态性自适应)
- CUPED 方差缩减:利用事前协变量(pre-experiment covariate)显著降低方差
  来源:Deng, Xu, Kohavi, Walker (2013), "Improving the Sensitivity of Online
  Controlled Experiments by Utilizing Pre-Experiment Data"
- 贝叶斯 A/B(基于自助法 / 后验采样),输出 P(B > A) 与可信区间
- 序贯检验(Sequential Testing):在多次中途窥视下控制累积 α
  (Pocock 1977 / O'Brien-Fleming 1979 边界)
- 异质性效应分析(Heterogeneous Treatment Effect, HTE):按客户分群拆解 ATE

设计哲学:
    所有统计函数为纯函数,易于单测与组合。main() 串联完整管线并
    产出可分享的 JSON 结果与图表。

Examples:
    >>> from src.utils import load_parquet
    >>> from src.config import PATHS
    >>> df = load_parquet(PATHS.processed_dir / "experiment_data.parquet")
    >>> _, metrics = cuped_adjust(df, "post_gmv", "pre_gmv", "treatment")
    >>> print(metrics["variance_reduction"])  # 期望 0.3 ~ 0.7
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from src.config import AB_CONFIG, PATHS
from src.utils import (
    ANTHROPIC_COLORS,
    apply_plot_style,
    load_parquet,
    logger,
    timer,
)


# ---------------------------------------------------------------------------
# 1) 自动假设检验调度
# ---------------------------------------------------------------------------
def auto_hypothesis_test(
    treatment: pd.Series,
    control: pd.Series,
    metric_type: str = "continuous",
) -> dict:
    """根据指标类型与正态性自动选择最合适的双样本检验.

    决策树:
        1. metric_type == "binary"  → 二维列联表 χ² 检验
        2. metric_type == "continuous":
           - 小样本(min(n) < 30)且 Shapiro-Wilk 不通过 → Mann-Whitney U
           - 否则 → Welch's t 检验(默认不假设等方差)
        3. metric_type == "count"   → 近似为连续,走 Welch t(亦可改用泊松回归)

    返回字段统一,便于上层统一展示。Effect size 含义:
        - t / Mann-Whitney: Cohen's d(标准化均值差)
        - χ²:               φ 系数(2x2 等价于 Cramér's V)

    Args:
        treatment: 实验组观测值.
        control: 对照组观测值.
        metric_type: "continuous" | "binary" | "count".

    Returns:
        包含 test_name / statistic / p_value / ci_low / ci_high / effect_size.
    """
    t_arr = np.asarray(treatment.dropna())
    c_arr = np.asarray(control.dropna())
    n_t, n_c = len(t_arr), len(c_arr)
    if n_t < 2 or n_c < 2:
        raise ValueError("treatment / control 至少各需 2 个样本")

    # ---- 路径 1:二元指标(转化率)----
    if metric_type == "binary":
        # 构造 2x2 列联表:[[ctrl_neg, ctrl_pos], [treat_neg, treat_pos]]
        ctrl_pos = int(c_arr.sum())
        treat_pos = int(t_arr.sum())
        table = np.array([[n_c - ctrl_pos, ctrl_pos], [n_t - treat_pos, treat_pos]])
        chi2, p_value, _, _ = stats.chi2_contingency(table, correction=False)
        # 比例差及其 Wald 95% CI
        p1 = ctrl_pos / n_c
        p2 = treat_pos / n_t
        diff = p2 - p1
        se = np.sqrt(p1 * (1 - p1) / n_c + p2 * (1 - p2) / n_t)
        z = stats.norm.ppf(0.975)
        # φ 系数:sqrt(χ²/N),衡量列联表关联强度
        phi = float(np.sqrt(chi2 / (n_t + n_c)))
        return {
            "test_name": "chi2_contingency",
            "statistic": float(chi2),
            "p_value": float(p_value),
            "ci_low": float(diff - z * se),
            "ci_high": float(diff + z * se),
            "effect_size": phi,
            "mean_diff": float(diff),
        }

    # ---- 路径 2:连续 / 计数 —— 正态性判断 ----
    use_nonparam = False
    if metric_type == "continuous" and min(n_t, n_c) < 30:
        # Shapiro-Wilk 仅在 n ≤ 5000 时有效,且小样本时最合适
        try:
            _, p_t = stats.shapiro(t_arr) if n_t <= 5000 else (None, 1.0)
            _, p_c = stats.shapiro(c_arr) if n_c <= 5000 else (None, 1.0)
            # 任一组显著非正态则切换非参检验
            if p_t < 0.05 or p_c < 0.05:
                use_nonparam = True
        except Exception as exc:  # 极端边界情况(常量序列等)
            logger.debug(f"Shapiro 检验异常,默认走参数检验:{exc}")

    if use_nonparam:
        u_stat, p_value = stats.mannwhitneyu(t_arr, c_arr, alternative="two-sided")
        # 用 rank-biserial 相关作为效应量
        effect = 1 - (2 * u_stat) / (n_t * n_c)
        # 自助法 95% CI(中位数差)
        ci_low, ci_high = _bootstrap_diff_ci(t_arr, c_arr, stat_func=np.median)
        return {
            "test_name": "mannwhitney_u",
            "statistic": float(u_stat),
            "p_value": float(p_value),
            "ci_low": float(ci_low),
            "ci_high": float(ci_high),
            "effect_size": float(effect),
            "mean_diff": float(np.median(t_arr) - np.median(c_arr)),
        }

    # 默认 Welch t 检验(不要求等方差)
    t_stat, p_value = stats.ttest_ind(t_arr, c_arr, equal_var=False)
    mean_diff = float(np.mean(t_arr) - np.mean(c_arr))
    # Welch 自由度近似 + t 分布 CI
    var_t, var_c = np.var(t_arr, ddof=1), np.var(c_arr, ddof=1)
    se = np.sqrt(var_t / n_t + var_c / n_c)
    dof = (var_t / n_t + var_c / n_c) ** 2 / (
        (var_t / n_t) ** 2 / (n_t - 1) + (var_c / n_c) ** 2 / (n_c - 1)
    )
    t_crit = stats.t.ppf(0.975, dof)
    # 合并标准差作为 Cohen's d 分母
    pooled_sd = np.sqrt((var_t + var_c) / 2)
    cohens_d = mean_diff / pooled_sd if pooled_sd > 0 else 0.0
    return {
        "test_name": "welch_t_test",
        "statistic": float(t_stat),
        "p_value": float(p_value),
        "ci_low": float(mean_diff - t_crit * se),
        "ci_high": float(mean_diff + t_crit * se),
        "effect_size": float(cohens_d),
        "mean_diff": mean_diff,
        "dof": float(dof),
    }


def _bootstrap_diff_ci(
    a: np.ndarray,
    b: np.ndarray,
    stat_func=np.mean,
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[float, float]:
    """自助法:返回 stat_func(a) - stat_func(b) 的 95% 百分位 CI."""
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        sa = rng.choice(a, size=len(a), replace=True)
        sb = rng.choice(b, size=len(b), replace=True)
        diffs[i] = stat_func(sa) - stat_func(sb)
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


# ---------------------------------------------------------------------------
# 2) CUPED 方差缩减
# ---------------------------------------------------------------------------
def cuped_adjust(
    df: pd.DataFrame,
    outcome_col: str,
    covariate_col: str,
    treatment_col: str,
) -> tuple[pd.DataFrame, dict]:
    """利用事前协变量 X 做 CUPED 调整,显著降低 Y 的方差.

    核心思想(Deng et al. 2013):
        Y_adj = Y - θ(X - E[X]),其中 θ = Cov(Y, X) / Var(X)
        在 X 与 treatment 独立的前提下,Y_adj 的期望等于 Y,
        但方差 Var(Y_adj) = Var(Y)(1 - ρ²),ρ 为 Y 与 X 的相关系数。
        ρ² 即方差缩减率 —— 典型工业场景可达 30~60%。

    Args:
        df: 实验数据,需同时含 outcome / covariate / treatment 三列.
        outcome_col: 结局变量名(连续).
        covariate_col: 事前协变量名(必须与 treatment 独立).
        treatment_col: treatment 列名(0/1).

    Returns:
        (df_out, metrics_dict)
        df_out 新增列 'outcome_cuped';metrics 含 theta / variance_reduction /
        raw_t_stat / raw_p_value / cuped_t_stat / cuped_p_value /
        raw_mean_diff / cuped_mean_diff.
    """
    for col in (outcome_col, covariate_col, treatment_col):
        if col not in df.columns:
            raise KeyError(f"列 '{col}' 不存在")

    df_out = df.copy()
    y = df_out[outcome_col].to_numpy(dtype=float)
    x = df_out[covariate_col].to_numpy(dtype=float)

    # θ = Cov(Y, X) / Var(X) —— 闭式解,等价于回归 Y ~ X 的斜率
    var_x = np.var(x, ddof=1)
    if var_x <= 0:
        raise ValueError(f"协变量 {covariate_col} 方差为 0,无法做 CUPED")
    theta = float(np.cov(y, x, ddof=1)[0, 1] / var_x)

    y_cuped = y - theta * (x - x.mean())
    df_out["outcome_cuped"] = y_cuped

    # 方差缩减率
    var_y = np.var(y, ddof=1)
    var_y_cuped = np.var(y_cuped, ddof=1)
    variance_reduction = float(1 - var_y_cuped / var_y) if var_y > 0 else 0.0

    # 在原始与调整后指标上分别做 Welch t 检验,对比统计功效
    treat_mask = df_out[treatment_col] == 1
    raw_t, raw_p = stats.ttest_ind(y[treat_mask], y[~treat_mask], equal_var=False)
    cup_t, cup_p = stats.ttest_ind(y_cuped[treat_mask], y_cuped[~treat_mask], equal_var=False)

    metrics = {
        "theta": theta,
        "rho_squared": float(np.corrcoef(y, x)[0, 1] ** 2),
        "variance_raw": float(var_y),
        "variance_cuped": float(var_y_cuped),
        "variance_reduction": variance_reduction,
        "raw_mean_diff": float(y[treat_mask].mean() - y[~treat_mask].mean()),
        "cuped_mean_diff": float(y_cuped[treat_mask].mean() - y_cuped[~treat_mask].mean()),
        "raw_t_stat": float(raw_t),
        "raw_p_value": float(raw_p),
        "cuped_t_stat": float(cup_t),
        "cuped_p_value": float(cup_p),
        "n_treatment": int(treat_mask.sum()),
        "n_control": int((~treat_mask).sum()),
    }
    logger.info(
        f"CUPED:θ={theta:.4f}, 方差缩减={variance_reduction:.2%}, " f"p:{raw_p:.4f} → {cup_p:.4f}"
    )
    return df_out, metrics


# ---------------------------------------------------------------------------
# 3) 贝叶斯 A/B
# ---------------------------------------------------------------------------
def bayesian_ab_continuous(
    treatment: np.ndarray,
    control: np.ndarray,
    n_samples: int = 20_000,
    seed: int = 42,
) -> dict:
    """连续指标的贝叶斯 A/B —— 基于自助法近似后验.

    实现细节:
        - 假设无信息先验(Jeffrey's 类),后验近似 = 自助法采样均值
        - 对 treatment / control 各做 n_samples 次自助平均
        - 差值分布即为 ATE 的近似后验
        - P(B > A) 直接从分布右尾积分,等价于"决策概率"

    相对传统 p 值的优势:
        1. 输出更直观(经理一眼看懂"实验组更好的概率 = 96%")
        2. 自然支持提前停止(不需序贯校正)
        3. 与决策理论直接对接(损失函数 / 期望收益)

    Args:
        treatment: 实验组样本 array.
        control: 对照组样本 array.
        n_samples: 后验采样次数,默认 20000.
        seed: 随机种子.

    Returns:
        dict: prob_treatment_better, posterior_mean_diff, credible_interval_95.
    """
    rng = np.random.default_rng(seed)
    t = np.asarray(treatment)
    c = np.asarray(control)
    n_t, n_c = len(t), len(c)
    if n_t < 2 or n_c < 2:
        raise ValueError("两组样本数均需 ≥ 2")

    # 高效自助法:一次性生成全部索引矩阵
    idx_t = rng.integers(0, n_t, size=(n_samples, n_t))
    idx_c = rng.integers(0, n_c, size=(n_samples, n_c))
    boot_t = t[idx_t].mean(axis=1)
    boot_c = c[idx_c].mean(axis=1)
    diffs = boot_t - boot_c

    prob_better = float(np.mean(diffs > 0))
    ci = np.percentile(diffs, [2.5, 97.5])
    expected_loss_if_choose_treatment = float(np.mean(np.maximum(-diffs, 0)))
    expected_loss_if_choose_control = float(np.mean(np.maximum(diffs, 0)))

    result = {
        "prob_treatment_better": prob_better,
        "posterior_mean_diff": float(diffs.mean()),
        "posterior_std_diff": float(diffs.std(ddof=1)),
        "credible_interval_95": [float(ci[0]), float(ci[1])],
        "expected_loss_treatment": expected_loss_if_choose_treatment,
        "expected_loss_control": expected_loss_if_choose_control,
        "n_posterior_samples": int(n_samples),
    }
    logger.info(
        f"贝叶斯 A/B:P(T>C)={prob_better:.4f}, "
        f"ATE 后验均值={diffs.mean():.4f}, "
        f"95% CI=[{ci[0]:.4f}, {ci[1]:.4f}]"
    )
    return result


# ---------------------------------------------------------------------------
# 4) 序贯检验
# ---------------------------------------------------------------------------
def sequential_test(
    df: pd.DataFrame,
    outcome_col: str,
    treatment_col: str,
    n_looks: int = 5,
    alpha: float = 0.05,
    boundary: str = "obrien_fleming",
) -> pd.DataFrame:
    """累计数据下的序贯检验,控制族错误率 (FWER ≤ α).

    将数据按时间顺序(或 index 顺序)切成 n_looks 个累计快照,
    每个快照跑 Welch t 检验,并与校正后的边界 α 比较:

    - Pocock(1977):每次窥视使用相同 α' = α / n_looks(简单 Bonferroni)
    - O'Brien-Fleming(1979):早期更保守、末期接近 α
      近似边界:α_k = 2 - 2·Φ(z_{α/2} · √(K/k))
      实现上等价于 z_threshold_k = z_{α/2} · √(K/k)

    Args:
        df: 实验数据(无显式时间列时按当前行序作为时间).
        outcome_col: 结局变量.
        treatment_col: treatment 列(0/1).
        n_looks: 中途窥视次数.
        alpha: 名义显著性水平.
        boundary: "pocock" 或 "obrien_fleming".

    Returns:
        DataFrame:look_number / n_so_far / t_stat / p_value / alpha_adjusted /
                  z_threshold / reject.
    """
    if n_looks <= 0:
        raise ValueError("n_looks 必须为正整数")

    # 按现有行顺序模拟数据按时间到达;实际生产中应按 timestamp 排序
    n_total = len(df)
    chunk_sizes = np.linspace(n_total // n_looks, n_total, n_looks).astype(int)

    rows = []
    for k, n_so_far in enumerate(chunk_sizes, start=1):
        sub = df.iloc[:n_so_far]
        treat = sub.loc[sub[treatment_col] == 1, outcome_col].to_numpy()
        ctrl = sub.loc[sub[treatment_col] == 0, outcome_col].to_numpy()
        if len(treat) < 2 or len(ctrl) < 2:
            t_stat, p_value = np.nan, 1.0
        else:
            t_stat, p_value = stats.ttest_ind(treat, ctrl, equal_var=False)

        # 计算每个 look 的校正阈值
        if boundary == "pocock":
            alpha_k = alpha / n_looks  # Bonferroni 风格
            z_thresh = stats.norm.ppf(1 - alpha_k / 2)
        else:  # obrien_fleming
            # OBF 边界:z_k = z_{α/2} · √(K/k);早期严苛,末期宽松
            z_alpha = stats.norm.ppf(1 - alpha / 2)
            z_thresh = z_alpha * np.sqrt(n_looks / k)
            alpha_k = 2 * (1 - stats.norm.cdf(z_thresh))  # 等价名义 α

        reject = bool(abs(t_stat) > z_thresh) if not np.isnan(t_stat) else False

        rows.append(
            {
                "look_number": k,
                "n_so_far": int(n_so_far),
                "t_stat": float(t_stat) if not np.isnan(t_stat) else np.nan,
                "p_value": float(p_value),
                "alpha_adjusted": float(alpha_k),
                "z_threshold": float(z_thresh),
                "reject": reject,
                "boundary": boundary,
            }
        )

    result = pd.DataFrame(rows)
    n_reject = int(result["reject"].sum())
    logger.info(f"序贯检验({boundary}):{n_reject}/{n_looks} 个窥视点拒绝零假设")
    return result


# ---------------------------------------------------------------------------
# 5) 异质性效应分析(HTE)
# ---------------------------------------------------------------------------
def heterogeneous_effect_analysis(
    df: pd.DataFrame,
    outcome_col: str,
    treatment_col: str,
    segment_col: str,
) -> pd.DataFrame:
    """按 segment 拆解 ATE,识别效应异质性.

    对每个分群独立计算:
        mean_diff = E[Y | T=1, S=s] - E[Y | T=0, S=s]
        及 Welch t 检验 95% CI(基于 t 分布近似).

    业务意义:整体 ATE 可能掩盖正负相互抵消的 segment 效应,
        HTE 是个性化营销 / Uplift 的统计基础。

    Args:
        df: 实验数据.
        outcome_col: 结局变量.
        treatment_col: treatment 列(0/1).
        segment_col: 分群列(类别 / 分桶后的连续值).

    Returns:
        长表 DataFrame:segment / n_treatment / n_control /
        mean_treatment / mean_control / mean_diff / ci_low / ci_high / p_value.
    """
    for col in (outcome_col, treatment_col, segment_col):
        if col not in df.columns:
            raise KeyError(f"列 '{col}' 不存在")

    rows = []
    for seg_value, sub in df.groupby(segment_col):
        treat = sub.loc[sub[treatment_col] == 1, outcome_col].to_numpy()
        ctrl = sub.loc[sub[treatment_col] == 0, outcome_col].to_numpy()
        n_t, n_c = len(treat), len(ctrl)
        if n_t < 2 or n_c < 2:
            rows.append(
                {
                    "segment": seg_value,
                    "n_treatment": n_t,
                    "n_control": n_c,
                    "mean_treatment": float(np.mean(treat)) if n_t else np.nan,
                    "mean_control": float(np.mean(ctrl)) if n_c else np.nan,
                    "mean_diff": np.nan,
                    "ci_low": np.nan,
                    "ci_high": np.nan,
                    "p_value": np.nan,
                }
            )
            continue

        mean_t, mean_c = float(np.mean(treat)), float(np.mean(ctrl))
        mean_diff = mean_t - mean_c
        var_t, var_c = np.var(treat, ddof=1), np.var(ctrl, ddof=1)
        se = np.sqrt(var_t / n_t + var_c / n_c)
        dof = (var_t / n_t + var_c / n_c) ** 2 / (
            (var_t / n_t) ** 2 / (n_t - 1) + (var_c / n_c) ** 2 / (n_c - 1)
        )
        t_crit = stats.t.ppf(0.975, dof)
        t_stat, p_value = stats.ttest_ind(treat, ctrl, equal_var=False)
        rows.append(
            {
                "segment": seg_value,
                "n_treatment": n_t,
                "n_control": n_c,
                "mean_treatment": mean_t,
                "mean_control": mean_c,
                "mean_diff": mean_diff,
                "ci_low": float(mean_diff - t_crit * se),
                "ci_high": float(mean_diff + t_crit * se),
                "p_value": float(p_value),
            }
        )

    result = pd.DataFrame(rows).sort_values("segment").reset_index(drop=True)
    logger.info(
        f"HTE:共 {len(result)} 个 segment,效应范围 "
        f"[{result['mean_diff'].min():.4f}, {result['mean_diff'].max():.4f}]"
    )
    return result


# ---------------------------------------------------------------------------
# 6) 绘图辅助
# ---------------------------------------------------------------------------
def _plot_cuped_variance(
    cuped_metrics: dict,
    out_path: Path,
) -> None:
    """CUPED 方差缩减条形图(原始 vs 调整后)."""
    apply_plot_style()
    fig, ax = plt.subplots(figsize=(8, 5))
    labels = ["原始 Y", "CUPED 调整后"]
    values = [cuped_metrics["variance_raw"], cuped_metrics["variance_cuped"]]
    colors = [ANTHROPIC_COLORS["muted"], ANTHROPIC_COLORS["primary"]]
    bars = ax.bar(labels, values, color=colors, edgecolor=ANTHROPIC_COLORS["secondary"])
    for bar, v in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2, v, f"{v:,.1f}", ha="center", va="bottom", fontsize=10
        )
    reduction = cuped_metrics["variance_reduction"]
    ax.set_title(
        f"CUPED 方差缩减:{reduction:.1%}  "
        f"(θ={cuped_metrics['theta']:.3f}, ρ²={cuped_metrics['rho_squared']:.3f})"
    )
    ax.set_ylabel("方差")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    logger.info(f"📊 CUPED 方差图 → {out_path}")


def _plot_sequential_trajectory(
    seq_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """序贯检验轨迹:p 值 / α 边界 / 拒绝点."""
    apply_plot_style()
    fig, ax = plt.subplots(figsize=(10, 5))
    primary = ANTHROPIC_COLORS["primary"]
    accent = ANTHROPIC_COLORS["accent"]

    ax.plot(
        seq_df["look_number"],
        seq_df["p_value"],
        marker="o",
        color=primary,
        linewidth=2,
        label="p 值",
    )
    ax.plot(
        seq_df["look_number"],
        seq_df["alpha_adjusted"],
        marker="s",
        color=accent,
        linewidth=2,
        linestyle="--",
        label="校正后 α(边界)",
    )
    # 高亮拒绝点
    rej = seq_df[seq_df["reject"]]
    if len(rej):
        ax.scatter(
            rej["look_number"],
            rej["p_value"],
            s=200,
            facecolors="none",
            edgecolors="red",
            linewidths=2,
            label="拒绝 H₀",
            zorder=5,
        )

    ax.set_xlabel("窥视次数 (look number)")
    ax.set_ylabel("p 值 / α 阈值")
    boundary = seq_df["boundary"].iloc[0] if len(seq_df) else ""
    ax.set_title(f"序贯检验轨迹({boundary})")
    ax.set_yscale("log")
    ax.legend()
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    logger.info(f"📊 序贯轨迹图 → {out_path}")


# ---------------------------------------------------------------------------
# 7) 工具:让 JSON 可序列化 numpy 类型
# ---------------------------------------------------------------------------
def _to_jsonable(obj: Any) -> Any:
    """递归地把 numpy / pandas 标量转换为 Python 原生类型,供 json.dump 使用."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.ndarray,)):
        return obj.tolist()
    if isinstance(obj, pd.DataFrame):
        return obj.to_dict(orient="records")
    if isinstance(obj, pd.Series):
        return obj.to_dict()
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    return obj


# ---------------------------------------------------------------------------
# 8) 主入口
# ---------------------------------------------------------------------------
@timer
def main() -> None:
    """串联五大分析技术,输出综合结果与图表."""
    PATHS.ensure_all()
    data_path = PATHS.processed_dir / "experiment_data.parquet"

    if not data_path.exists():
        logger.error(
            f"实验数据缺失:{data_path}。"
            "请先运行 src/01_data_pipeline.py 生成 experiment_data.parquet"
        )
        sys.exit(1)

    df = load_parquet(data_path)
    outcome_col = "post_gmv"
    treatment_col = "treatment"
    covariate_col = AB_CONFIG.cuped_covariate  # 默认 "pre_gmv"

    # 容错:必要列检查
    for col in (outcome_col, treatment_col, covariate_col):
        if col not in df.columns:
            logger.error(f"experiment_data 缺失必要列:'{col}'")
            sys.exit(1)

    results: dict[str, Any] = {}

    # ---- 8.1 自动假设检验 ----
    treat_y = df.loc[df[treatment_col] == 1, outcome_col]
    ctrl_y = df.loc[df[treatment_col] == 0, outcome_col]
    auto_result = auto_hypothesis_test(treat_y, ctrl_y, metric_type="continuous")
    results["auto_hypothesis_test"] = auto_result
    logger.info(
        f"[自动检验] 选用 {auto_result['test_name']}, "
        f"p={auto_result['p_value']:.4f}, "
        f"效应量={auto_result['effect_size']:.4f}"
    )

    # ---- 8.2 CUPED 调整 ----
    df_cuped, cuped_metrics = cuped_adjust(
        df,
        outcome_col=outcome_col,
        covariate_col=covariate_col,
        treatment_col=treatment_col,
    )
    results["cuped"] = cuped_metrics

    # ---- 8.3 贝叶斯 A/B ----
    bayes_result = bayesian_ab_continuous(
        treatment=treat_y.to_numpy(),
        control=ctrl_y.to_numpy(),
        n_samples=AB_CONFIG.bayes_n_samples,
    )
    results["bayesian"] = bayes_result

    # ---- 8.4 序贯检验(OBF 边界) ----
    seq_df = sequential_test(
        df,
        outcome_col=outcome_col,
        treatment_col=treatment_col,
        n_looks=AB_CONFIG.sequential_looks,
        alpha=AB_CONFIG.alpha,
        boundary="obrien_fleming",
    )
    results["sequential"] = seq_df.to_dict(orient="records")

    # ---- 8.5 异质性效应(按 monetary 分位数 segment) ----
    df_seg = df.copy()
    if "monetary" in df_seg.columns:
        # qcut 可能因重复值失败,降级为 rank-based 切分
        try:
            df_seg["monetary_quartile"] = pd.qcut(
                df_seg["monetary"],
                q=4,
                labels=["Q1", "Q2", "Q3", "Q4"],
                duplicates="drop",
            )
        except ValueError:
            df_seg["monetary_quartile"] = pd.qcut(
                df_seg["monetary"].rank(method="first"),
                q=4,
                labels=["Q1", "Q2", "Q3", "Q4"],
            )
        hte_df = heterogeneous_effect_analysis(
            df_seg,
            outcome_col=outcome_col,
            treatment_col=treatment_col,
            segment_col="monetary_quartile",
        )
        # 序列化时把 Categorical 转 str
        hte_records = hte_df.assign(segment=hte_df["segment"].astype(str)).to_dict(orient="records")
        results["heterogeneous_effects"] = hte_records
        logger.info(f"[HTE] {hte_df}")

    # ---- 8.6 绘图 ----
    _plot_cuped_variance(
        cuped_metrics,
        PATHS.figures_dir / "ab_cuped_variance_reduction.png",
    )
    _plot_sequential_trajectory(
        seq_df,
        PATHS.figures_dir / "ab_sequential_trajectory.png",
    )

    # ---- 8.7 结果落盘 ----
    results["config"] = {
        "alpha": AB_CONFIG.alpha,
        "power": AB_CONFIG.power,
        "cuped_covariate": AB_CONFIG.cuped_covariate,
        "bayes_n_samples": AB_CONFIG.bayes_n_samples,
        "sequential_looks": AB_CONFIG.sequential_looks,
    }
    out_json = PATHS.processed_dir / "ab_results.json"
    out_json.write_text(json.dumps(_to_jsonable(results), indent=2, ensure_ascii=False))
    logger.info(f"📝 综合分析结果 → {out_json}")

    # ---- 8.8 文本总结 ----
    logger.info(
        f"\n========== 综合发现 ==========\n"
        f"• 自动检验({auto_result['test_name']}): "
        f"p={auto_result['p_value']:.4f}, "
        f"CI=[{auto_result['ci_low']:.4f}, {auto_result['ci_high']:.4f}]\n"
        f"• CUPED 方差缩减: {cuped_metrics['variance_reduction']:.2%} "
        f"(θ={cuped_metrics['theta']:.4f})\n"
        f"• 贝叶斯 P(T>C): {bayes_result['prob_treatment_better']:.4f}\n"
        f"• 序贯检验: {int(seq_df['reject'].sum())}/{len(seq_df)} 拒绝\n"
        f"==============================="
    )
    logger.success("✅ A/B 分析阶段完成")


if __name__ == "__main__":
    main()
