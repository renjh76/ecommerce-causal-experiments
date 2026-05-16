"""A/B 测试事前设计工具集.

本模块封装实验启动前所需的统计设计能力,涵盖:

- 二分类与连续型指标的功效分析(样本量 / MDE 反推)
- 分层随机分流(Stratified Assignment)以提高基线均衡性
- A/A 检验:在零效应数据上模拟拒绝率,验证一类错误控制
- SRM(Sample Ratio Mismatch)卡方检测:监控分流系统是否健康
- 综合设计报告图与设计参数表

设计哲学:
    所有函数均保持纯粹(pure),仅 main() 触发 I/O 与绘图,
    便于在 notebook 中按需调用、单元测试与流水线集成。

Examples:
    >>> from src import config
    >>> n = sample_size_for_proportions(0.15, 0.05, 0.05, 0.80)
    >>> print(f"每组所需样本量: {n}")
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.power import NormalIndPower, TTestIndPower

from src.config import AB_CONFIG, PATHS
from src.utils import (
    ANTHROPIC_COLORS,
    apply_plot_style,
    load_parquet,
    logger,
    save_parquet,
    timer,
)


# ---------------------------------------------------------------------------
# 1) 功效分析 —— 比例型指标
# ---------------------------------------------------------------------------
def sample_size_for_proportions(
    baseline: float,
    mde: float,
    alpha: float,
    power: float,
) -> int:
    """计算两比例 z 检验所需的每组样本量.

    采用解析公式(Fleiss 近似),对相对/绝对 MDE 均适用 ——
    此处 mde 解释为 **相对提升幅度**(例如 0.05 表示对照组 15% 升至 15.75%).

    公式:
        n = (z_{α/2} + z_β)^2 · [p1(1-p1) + p2(1-p2)] / (p2 - p1)^2

    Args:
        baseline: 对照组基线转化率,如 0.15.
        mde: 相对最小可检测效应,如 0.05.
        alpha: 显著性水平(双尾).
        power: 统计功效 1 - β.

    Returns:
        每组所需的最小样本量(向上取整).
    """
    # 处理边界条件:MDE 非正或基线过小则返回非常大的样本量
    if mde <= 0 or baseline <= 0 or baseline >= 1:
        raise ValueError("baseline ∈ (0,1) 且 mde 必须 > 0")

    p1 = baseline
    p2 = baseline * (1 + mde)
    # 防御:p2 不能超过 1
    p2 = min(p2, 1 - 1e-9)

    z_alpha = stats.norm.ppf(1 - alpha / 2)  # 双尾临界值
    z_beta = stats.norm.ppf(power)  # 单尾,因 β 是单侧
    pooled = p1 * (1 - p1) + p2 * (1 - p2)
    diff_sq = (p2 - p1) ** 2

    n = (z_alpha + z_beta) ** 2 * pooled / diff_sq
    return int(np.ceil(n))


# ---------------------------------------------------------------------------
# 2) 功效分析 —— 连续型指标
# ---------------------------------------------------------------------------
def sample_size_for_means(
    sigma: float,
    mde: float,
    alpha: float,
    power: float,
) -> int:
    """连续型指标的两样本 t 检验样本量.

    此处 mde 解释为 **绝对均值差**,与 sigma 同量纲。
    使用 Cohen's d = mde / sigma,再委托给 statsmodels.

    Args:
        sigma: 总体标准差(由历史数据估计).
        mde: 期望检测到的绝对差值.
        alpha: 显著性水平.
        power: 统计功效.

    Returns:
        每组所需样本量(向上取整).
    """
    if sigma <= 0:
        raise ValueError("sigma 必须为正数")
    effect_size = mde / sigma  # Cohen's d
    analysis = TTestIndPower()
    # solve_power 在 nobs1 未给定时返回该未知量
    n = analysis.solve_power(
        effect_size=effect_size,
        alpha=alpha,
        power=power,
        ratio=1.0,
        alternative="two-sided",
    )
    return int(np.ceil(n))


# ---------------------------------------------------------------------------
# 3) MDE 反推:在样本量已锁定的情况下评估最小可检测效应
# ---------------------------------------------------------------------------
def mde_from_sample_size(
    n_per_arm: int,
    baseline: float,
    alpha: float,
    power: float,
) -> float:
    """已知每组样本量,反推可检测的最小相对效应(比例型).

    思路:固定 n,通过 NormalIndPower.solve_power 求 effect_size,
    再换算到相对 MDE。

    Args:
        n_per_arm: 每组样本量.
        baseline: 基线转化率.
        alpha: 显著性水平.
        power: 目标功效.

    Returns:
        相对 MDE(如 0.043 表示 4.3% 相对提升).
    """
    if n_per_arm <= 1:
        raise ValueError("n_per_arm 必须 > 1")

    analysis = NormalIndPower()
    # 求解可检测的 Cohen's h 或等价 effect size
    effect_size = analysis.solve_power(
        nobs1=n_per_arm,
        alpha=alpha,
        power=power,
        ratio=1.0,
        alternative="two-sided",
    )
    # Cohen's h ≈ 2(arcsin√p2 - arcsin√p1);此处用近似:
    # 在小效应下 effect_size ≈ (p2 - p1) / sqrt(p̄(1-p̄))
    sigma_p = np.sqrt(baseline * (1 - baseline))
    abs_diff = effect_size * sigma_p
    return float(abs_diff / baseline)


# ---------------------------------------------------------------------------
# 4) 分层随机分流
# ---------------------------------------------------------------------------
def stratified_assignment(
    df: pd.DataFrame,
    strata_col: str,
    seed: int = 42,
) -> pd.Series:
    """按 strata_col 各层等比例(50/50)分配 treatment.

    相比简单随机化(Simple Random),分层分流能保证关键协变量
    在实验组与对照组之间天然均衡,降低方差并避免抽样偶然偏差。

    Args:
        df: 输入数据,需包含 strata_col 列.
        strata_col: 分层依据的离散/分桶列(若为连续值需先分桶).
        seed: 随机种子.

    Returns:
        与 df 等长、与 df.index 对齐的 0/1 treatment 序列.
    """
    if strata_col not in df.columns:
        raise KeyError(f"strata_col '{strata_col}' 不存在于 DataFrame")

    rng = np.random.default_rng(seed)
    treatment = pd.Series(0, index=df.index, dtype=int)

    # 对每层独立打乱并取前一半作为 treatment
    for stratum, idx in df.groupby(strata_col).groups.items():
        idx_arr = np.array(list(idx))
        rng.shuffle(idx_arr)
        half = len(idx_arr) // 2
        treatment.loc[idx_arr[:half]] = 1  # 前一半为实验组
        # 若样本量为奇数,剩余一个进入对照组(已默认 0)

    return treatment


# ---------------------------------------------------------------------------
# 5) A/A 检验:在零效应下验证一类错误率
# ---------------------------------------------------------------------------
def aa_test(
    df: pd.DataFrame,
    outcome_col: str,
    group_col: str,
    n_bootstrap: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict:
    """A/A 模拟:重复随机分组并跑 t 检验,验证拒绝率 ≈ α.

    若拒绝率显著偏离 α,提示:
    - 分流系统存在偏差(SRM 或 hash 不均匀)
    - 指标分布过度偏态,需考虑非参数检验或 winsorize

    Args:
        df: 输入数据.
        outcome_col: 结局指标列名(连续).
        group_col: 占位参数(此函数实际重新随机分组,不依赖原列).
        n_bootstrap: 模拟次数,默认 1000.
        alpha: 显著性阈值.
        seed: 随机种子.

    Returns:
        dict 包含 rejection_rate / mean_pvalue / ks_uniform_p / n_bootstrap.
        其中 ks_uniform_p 为 p 值分布与均匀分布的 KS 检验 p 值
        (理论上 p 值在零假设下服从 Uniform(0,1)).
    """
    rng = np.random.default_rng(seed)
    outcome = df[outcome_col].to_numpy()
    n = len(outcome)
    if n < 20:
        logger.warning(f"AA 检验样本过小 (n={n}),结果可能不稳定")

    p_values = np.empty(n_bootstrap)
    for i in range(n_bootstrap):
        # 重新洗牌:随机将一半样本指派为 A,另一半为 B,模拟纯零效应
        mask = rng.random(n) < 0.5
        if mask.sum() < 2 or (~mask).sum() < 2:
            p_values[i] = 1.0
            continue
        _, p = stats.ttest_ind(outcome[mask], outcome[~mask], equal_var=False)
        p_values[i] = p

    rejection_rate = float(np.mean(p_values < alpha))
    # KS 一致性检验:零假设下 p 值应服从均匀分布
    ks_stat, ks_p = stats.kstest(p_values, "uniform")

    result = {
        "rejection_rate": rejection_rate,
        "expected_alpha": alpha,
        "mean_pvalue": float(np.mean(p_values)),
        "ks_uniform_p": float(ks_p),
        "ks_stat": float(ks_stat),
        "n_bootstrap": n_bootstrap,
        "n_samples": int(n),
        "is_calibrated": abs(rejection_rate - alpha) < 0.02,  # 容差 ±2pp
    }
    logger.info(
        f"AA 检验:rejection={rejection_rate:.4f} (期望 {alpha:.3f}), " f"KS-uniform p={ks_p:.3f}"
    )
    return result


# ---------------------------------------------------------------------------
# 6) SRM(Sample Ratio Mismatch)检测
# ---------------------------------------------------------------------------
def srm_check(
    df: pd.DataFrame,
    group_col: str,
    expected_ratio: float = 0.5,
) -> dict:
    """卡方检验分流比例是否偏离预期.

    SRM 是 A/B 测试最致命的隐患之一 —— 若分组比例与设计不符
    (例如设计 50/50 但实际 48/52),即使指标显著也无法信任,
    因为可能由分流系统 bug / 跟踪缺失 / 灰度策略偏差导致。

    Args:
        df: 实验数据.
        group_col: treatment 列(取值 0/1).
        expected_ratio: 实验组(=1)的期望占比,默认 0.5.

    Returns:
        dict: observed_ratio, chi2, p_value, has_srm(p<0.001 视为告警).
    """
    if group_col not in df.columns:
        raise KeyError(f"group_col '{group_col}' 不存在")

    counts = df[group_col].value_counts().to_dict()
    n_treat = int(counts.get(1, 0))
    n_ctrl = int(counts.get(0, 0))
    n_total = n_treat + n_ctrl
    if n_total == 0:
        raise ValueError("分组列全为空,无法计算 SRM")

    observed = np.array([n_ctrl, n_treat])
    expected = np.array([n_total * (1 - expected_ratio), n_total * expected_ratio])
    chi2, p_value = stats.chisquare(f_obs=observed, f_exp=expected)

    observed_ratio = n_treat / n_total
    result = {
        "n_total": n_total,
        "n_treatment": n_treat,
        "n_control": n_ctrl,
        "observed_ratio": float(observed_ratio),
        "expected_ratio": float(expected_ratio),
        "chi2": float(chi2),
        "p_value": float(p_value),
        # 工业界惯例:p < 0.001 才告警 SRM,避免过度敏感
        "has_srm": bool(p_value < 0.001),
    }
    logger.info(
        f"SRM 检测:treat={n_treat:,} / total={n_total:,} "
        f"(ratio={observed_ratio:.4f}), p={p_value:.4f}"
    )
    return result


# ---------------------------------------------------------------------------
# 7) 设计报告绘图
# ---------------------------------------------------------------------------
def _plot_design_report(
    design_table: pd.DataFrame,
    aa_result: dict,
    srm_result: dict,
    out_path: Path,
) -> None:
    """绘制综合设计报告:MDE 扫描、AA p 值分布、SRM 占比."""
    apply_plot_style()
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    primary = ANTHROPIC_COLORS["primary"]
    accent = ANTHROPIC_COLORS["accent"]
    muted = ANTHROPIC_COLORS["muted"]

    # 子图 1:不同 MDE 下的样本量需求
    ax = axes[0]
    ax.bar(
        design_table["mde"].astype(str),
        design_table["n_per_arm"],
        color=primary,
        edgecolor=ANTHROPIC_COLORS["secondary"],
    )
    ax.set_xlabel("相对 MDE")
    ax.set_ylabel("每组所需样本量")
    ax.set_title("功效分析:MDE → 样本量")
    for i, v in enumerate(design_table["n_per_arm"]):
        ax.text(i, v, f"{v:,}", ha="center", va="bottom", fontsize=9)

    # 子图 2:AA 检验关键指标条形图
    ax = axes[1]
    metrics = ["rejection_rate", "expected_alpha", "ks_uniform_p"]
    values = [aa_result.get(m, np.nan) for m in metrics]
    ax.bar(metrics, values, color=[primary, muted, accent])
    ax.axhline(aa_result["expected_alpha"], color="red", linestyle="--", alpha=0.5, label="α=0.05")
    ax.set_title("A/A 检验:一类错误校准")
    ax.set_ylabel("数值")
    ax.legend()
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right")

    # 子图 3:SRM 实测 vs 期望比例
    ax = axes[2]
    labels = ["对照组 (ctrl)", "实验组 (treat)"]
    observed = [srm_result["n_control"], srm_result["n_treatment"]]
    expected_n = [
        srm_result["n_total"] * (1 - srm_result["expected_ratio"]),
        srm_result["n_total"] * srm_result["expected_ratio"],
    ]
    x = np.arange(len(labels))
    width = 0.35
    ax.bar(x - width / 2, observed, width, label="实测", color=primary)
    ax.bar(x + width / 2, expected_n, width, label="期望", color=muted)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    title_color = "red" if srm_result["has_srm"] else ANTHROPIC_COLORS["secondary"]
    ax.set_title(
        f"SRM 检测 (p={srm_result['p_value']:.3f})",
        color=title_color,
    )
    ax.legend()

    fig.suptitle("A/B 实验设计综合报告", fontsize=15, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    logger.info(f"📊 设计报告图已保存 → {out_path}")


# ---------------------------------------------------------------------------
# 8) 主入口
# ---------------------------------------------------------------------------
@timer
def main() -> None:
    """串联所有设计工具,产出报告图 + 设计表."""
    PATHS.ensure_all()
    data_path = PATHS.processed_dir / "experiment_data.parquet"

    if not data_path.exists():
        logger.error(
            f"实验数据缺失:{data_path}。"
            "请先运行 src/01_data_pipeline.py 生成 experiment_data.parquet"
        )
        sys.exit(1)

    df = load_parquet(data_path)

    # --- 8.1 不同 MDE 下的样本量扫描 ---
    mde_grid = [0.01, 0.02, 0.03, 0.05, 0.08, 0.10]
    design_rows = []
    for mde in mde_grid:
        n_prop = sample_size_for_proportions(
            baseline=AB_CONFIG.baseline_conversion,
            mde=mde,
            alpha=AB_CONFIG.alpha,
            power=AB_CONFIG.power,
        )
        # 连续型样本量(以 post_gmv 标准差作为 σ 估计,若不存在则跳过)
        if "post_gmv" in df.columns:
            sigma = float(df["post_gmv"].std(ddof=1))
            abs_mde = sigma * mde  # 把相对 MDE 折算为绝对差
            n_mean = sample_size_for_means(
                sigma=sigma, mde=abs_mde, alpha=AB_CONFIG.alpha, power=AB_CONFIG.power
            )
        else:
            n_mean = np.nan
        design_rows.append({"mde": mde, "n_per_arm": n_prop, "n_per_arm_means": n_mean})

    design_table = pd.DataFrame(design_rows)
    logger.info("\n" + design_table.to_string(index=False))

    # --- 8.2 反推:基于当前数据规模可检测的最小效应 ---
    n_available = len(df) // 2
    detectable_mde = mde_from_sample_size(
        n_per_arm=n_available,
        baseline=AB_CONFIG.baseline_conversion,
        alpha=AB_CONFIG.alpha,
        power=AB_CONFIG.power,
    )
    logger.info(f"基于现有 {n_available:,}/组,可检测的最小相对 MDE ≈ {detectable_mde:.4f}")

    # --- 8.3 分层分流示例(仅作演示,不覆盖既有 treatment 列) ---
    # 用 monetary 分位数桶作为分层依据
    if "monetary" in df.columns:
        df_demo = df.copy()
        df_demo["_strata"] = pd.qcut(df_demo["monetary"], q=4, labels=False, duplicates="drop")
        new_assignment = stratified_assignment(df_demo, "_strata", seed=42)
        balance = df_demo.assign(treat=new_assignment).groupby("treat")["monetary"].mean()
        logger.info(f"分层分流后 monetary 均值平衡:\n{balance}")

    # --- 8.4 A/A 检验(用 post_gmv 在零效应下模拟) ---
    outcome_col = "post_gmv" if "post_gmv" in df.columns else df.select_dtypes("number").columns[0]
    aa_result = aa_test(df, outcome_col=outcome_col, group_col="treatment", n_bootstrap=1000)

    # --- 8.5 SRM 检测(基于真实 treatment 列) ---
    srm_result = srm_check(df, group_col="treatment", expected_ratio=0.5)

    # --- 8.6 持久化结果 ---
    save_parquet(design_table, PATHS.processed_dir / "ab_design_table.parquet")
    summary = {
        "design_table": design_table.to_dict(orient="records"),
        "detectable_mde_at_current_n": detectable_mde,
        "n_per_arm_available": n_available,
        "aa_test": aa_result,
        "srm_check": srm_result,
        "config": {
            "alpha": AB_CONFIG.alpha,
            "power": AB_CONFIG.power,
            "baseline_conversion": AB_CONFIG.baseline_conversion,
            "default_mde": AB_CONFIG.mde,
        },
    }
    summary_path = PATHS.processed_dir / "ab_design_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    logger.info(f"📝 设计摘要 JSON 已写入 → {summary_path}")

    # --- 8.7 综合报告图 ---
    _plot_design_report(
        design_table=design_table,
        aa_result=aa_result,
        srm_result=srm_result,
        out_path=PATHS.figures_dir / "ab_design_report.png",
    )

    logger.success("✅ A/B 设计阶段完成")


if __name__ == "__main__":
    main()
