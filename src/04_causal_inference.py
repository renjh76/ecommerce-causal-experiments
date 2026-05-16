"""因果推断方法库:PSM / DID / DR / Synthetic Control.

本模块是 "ecommerce-causal-experiments" 项目的核心差异点。在仅有观测数据
(treatment 由用户自选,非随机分配)的场景下,朴素的均值差会被混杂因素污染,
本模块通过四种主流因果识别策略消除选择偏差,并与已知真实 ATE 进行对照:

1. **PSM (Propensity Score Matching)** 倾向得分匹配:用协变量预测 treatment 概率,
   再做卡钳近邻匹配,使匹配后两组协变量分布近似平衡。
2. **DID (Difference-in-Differences)** 双重差分:利用 pre/post 两期数据,
   抵消时间趋势与个体固定效应,前提是 "平行趋势" 假设成立。
3. **DR (Doubly Robust Estimator)** 双重稳健:同时建模 propensity 与 outcome,
   只要其中之一正确,估计就无偏;支持交叉拟合避免过拟合偏差。
4. **Synthetic Control (KNN 简化版)** 合成控制:为每个处理单元寻找近邻对照构成
   合成反事实,适合小样本/单一处理组场景。

Examples:
    >>> from src.config import PATHS, CAUSAL_CONFIG
    >>> df = load_parquet(PATHS.processed_dir / "experiment_data.parquet")
    >>> result = propensity_score_matching(df, CAUSAL_CONFIG.covariates)
    >>> print(result["ate"])
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from src.config import CAUSAL_CONFIG, PATHS
from src.utils import (
    ANTHROPIC_COLORS,
    apply_plot_style,
    load_parquet,
    logger,
    save_parquet,
    timer,
)

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)


# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------
def compute_naive_ate(
    df: pd.DataFrame,
    outcome_col: str = "post_gmv",
    treatment_col: str = "treatment",
) -> float:
    """计算朴素 ATE = E[Y|T=1] - E[Y|T=0].

    这是 *有偏* 估计,作为基线展示混杂因素带来的偏差。

    Args:
        df: 实验数据.
        outcome_col: 结果变量列名.
        treatment_col: 处理变量列名 (0/1).

    Returns:
        朴素均值差 (float).
    """
    # 直接两组均值差,不做任何调整 —— 这是后续方法将要 "击败" 的基线
    mean_t = df.loc[df[treatment_col] == 1, outcome_col].mean()
    mean_c = df.loc[df[treatment_col] == 0, outcome_col].mean()
    return float(mean_t - mean_c)


def _smd(treated: np.ndarray, control: np.ndarray) -> float:
    """标准化均值差 (Standardized Mean Difference).

    SMD = (μ_t - μ_c) / sqrt((σ²_t + σ²_c) / 2)
    工业界常以 |SMD| < 0.1 作为协变量平衡判据。
    """
    var_t = np.var(treated, ddof=0)
    var_c = np.var(control, ddof=0)
    pooled = np.sqrt((var_t + var_c) / 2.0)
    if pooled == 0:
        return 0.0
    return float((np.mean(treated) - np.mean(control)) / pooled)


def _compute_smd_dict(
    df: pd.DataFrame, covariates: tuple[str, ...], treatment_col: str = "treatment"
) -> dict[str, float]:
    """对一组协变量计算 SMD 字典."""
    out: dict[str, float] = {}
    t_mask = df[treatment_col] == 1
    for c in covariates:
        out[c] = _smd(df.loc[t_mask, c].values, df.loc[~t_mask, c].values)
    return out


# ---------------------------------------------------------------------------
# 方法一:倾向得分匹配 (PSM)
# ---------------------------------------------------------------------------
@timer
def propensity_score_matching(
    df: pd.DataFrame,
    covariates: tuple[str, ...],
    outcome_col: str = "post_gmv",
    treatment_col: str = "treatment",
    caliper: float = 0.05,
) -> dict[str, Any]:
    """倾向得分匹配 (PSM).

    流程:
    1) Logistic Regression 拟合 propensity e(X) = P(T=1|X).
    2) 1:1 最近邻匹配(带卡钳 caliper)消除不可比对照.
    3) 在匹配样本上计算 ATT(近似 ATE).
    4) Bootstrap 标准误 + 匹配前后协变量 SMD 对比.

    Args:
        df: 实验数据,需包含 covariates / treatment / outcome.
        covariates: 协变量元组.
        outcome_col: 结果列.
        treatment_col: 处理列 (0/1).
        caliper: propensity 差距上限,典型 0.05 ~ 0.20.

    Returns:
        dict: ate / ate_se / smd_before / smd_after / n_matched / propensity.
    """
    logger.info("🔧 [PSM] 拟合倾向得分模型 ...")
    X = df[list(covariates)].values
    t = df[treatment_col].values.astype(int)
    y = df[outcome_col].values

    # 标准化协变量,提升 LR 数值稳定性
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 拟合 logistic propensity model
    lr = LogisticRegression(max_iter=1000, solver="lbfgs", C=1.0)
    lr.fit(X_scaled, t)
    propensity = lr.predict_proba(X_scaled)[:, 1]

    # 1:1 最近邻匹配(每个 treated 找最近 control,要求 propensity 差距 < caliper)
    treated_idx = np.where(t == 1)[0]
    control_idx = np.where(t == 0)[0]

    nn = NearestNeighbors(n_neighbors=1, metric="euclidean")
    nn.fit(propensity[control_idx].reshape(-1, 1))
    distances, neighbor_pos = nn.kneighbors(propensity[treated_idx].reshape(-1, 1))
    distances = distances.flatten()
    neighbor_pos = neighbor_pos.flatten()

    # 应用 caliper:剔除距离过远的低质量配对
    keep = distances <= caliper
    matched_treated = treated_idx[keep]
    matched_control = control_idx[neighbor_pos[keep]]
    n_matched = int(keep.sum())
    logger.info(
        f"🔧 [PSM] 匹配完成: {n_matched}/{len(treated_idx)} treated 单元被保留 (caliper={caliper})"
    )

    # 匹配后 ATE = 处理结果 - 对照结果(在配对样本上)
    ate = float(np.mean(y[matched_treated] - y[matched_control]))

    # Bootstrap 标准误(对匹配后配对重抽样,简便实现)
    rng = np.random.default_rng(seed=42)
    boot_ates = []
    for _ in range(200):
        idx = rng.integers(0, n_matched, size=n_matched)
        boot_ates.append(np.mean(y[matched_treated[idx]] - y[matched_control[idx]]))
    ate_se = float(np.std(boot_ates, ddof=1)) if n_matched > 1 else float("nan")

    # 协变量平衡诊断:匹配前 vs 匹配后 SMD
    smd_before = _compute_smd_dict(df, covariates, treatment_col)
    matched_df = pd.concat([df.iloc[matched_treated], df.iloc[matched_control]], axis=0)
    smd_after = _compute_smd_dict(matched_df, covariates, treatment_col)

    return {
        "ate": ate,
        "ate_se": ate_se,
        "smd_before": smd_before,
        "smd_after": smd_after,
        "n_matched": n_matched,
        "propensity": propensity,
    }


# ---------------------------------------------------------------------------
# 方法二:双重差分 (DID)
# ---------------------------------------------------------------------------
@timer
def did_estimator(
    df: pd.DataFrame,
    outcome_col: str = "post_gmv",
    treatment_col: str = "treatment",
    pre_outcome_col: str = "pre_gmv",
) -> dict[str, Any]:
    """双重差分 (Difference-in-Differences).

    设 y_diff = y_post - y_pre。在平行趋势假设下,
        E[y_diff | T=1] - E[y_diff | T=0] = ATE.
    用 OLS 估计 y_diff = α + β·T,系数 β 即 DID 估计.

    Args:
        df: 需包含 pre/post 两期结果.
        outcome_col: 后期结果列.
        treatment_col: 处理列.
        pre_outcome_col: 前期结果列.

    Returns:
        dict: ate_did / se / ci_low / ci_high / p_value.
    """
    y_diff = df[outcome_col].values - df[pre_outcome_col].values
    t = df[treatment_col].values.astype(int)

    # OLS 回归 y_diff ~ 1 + T,statsmodels 提供完整推断
    X_design = sm.add_constant(t)
    model = sm.OLS(y_diff, X_design).fit()

    beta = float(model.params[1])
    se = float(model.bse[1])
    ci_low, ci_high = model.conf_int(alpha=0.05)[1]
    p_value = float(model.pvalues[1])

    return {
        "ate_did": beta,
        "se": se,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "p_value": p_value,
    }


def parallel_trends_test(
    df: pd.DataFrame,
    outcome_col: str = "post_gmv",
    treatment_col: str = "treatment",
    time_col: str | None = None,
) -> dict[str, Any]:
    """平行趋势检验 (简化版).

    DID 的关键假设是处理组与对照组在 *无处理* 时具有平行的时间趋势。
    若无显式时间列,这里以 pre_gmv 为代理:对 pre 期数据按随机切片,
    比较两个半期的均值变化率在 T/C 组是否一致(用交互项 t 检验).

    Args:
        df: 实验数据.
        outcome_col: 结果列(此处只用作占位).
        treatment_col: 处理列.
        time_col: 时间列名;None 时使用随机切片模拟.

    Returns:
        dict: p_value / passes (p > 0.05 视为通过).
    """
    rng = np.random.default_rng(42)

    if time_col is not None and time_col in df.columns:
        # 真实时间列:取中位数为切点
        cutoff = df[time_col].median()
        half1_mask = df[time_col] <= cutoff
    else:
        # 随机模拟:将样本随机一分为二
        logger.warning("⚠️  [Parallel Trends] 无时间列,采用随机切片模拟")
        half1_mask = rng.random(len(df)) < 0.5

    # 在 pre_gmv 上对比 (group × half) 的交互效应
    pre = df["pre_gmv"].values
    t = df[treatment_col].values.astype(int)
    half = half1_mask.astype(int)

    # 构造设计矩阵: const + T + half + T*half
    X_design = np.column_stack([np.ones(len(df)), t, half, t * half])
    model = sm.OLS(pre, X_design).fit()
    # 交互项 p 值:若不显著,则不能拒绝平行趋势
    p_interact = float(model.pvalues[3])

    return {"p_value": p_interact, "passes": bool(p_interact > 0.05)}


# ---------------------------------------------------------------------------
# 方法三:双重稳健 (DR) 估计
# ---------------------------------------------------------------------------
@timer
def doubly_robust_estimator(
    df: pd.DataFrame,
    covariates: tuple[str, ...],
    outcome_col: str = "post_gmv",
    treatment_col: str = "treatment",
    n_folds: int = 5,
) -> dict[str, Any]:
    """交叉拟合双重稳健 ATE 估计 (DR / AIPW).

    DR 公式 (Augmented IPW):
        τ_DR = E[ T(Y - m1)/e + (1-T)(Y - m0)/(1-e) ... wait, more precisely:
        τ_DR = E[ m1(X) - m0(X)
                + T·(Y - m1(X))/e(X)
                - (1-T)·(Y - m0(X))/(1-e(X)) ]

    只要 e(X) 或 (m0, m1) 之一正确,估计即一致(故称双重稳健)。
    交叉拟合 (K-fold):在 fold k 上预测,其余 fold 训练 —— 避免过拟合偏差。

    Args:
        df: 实验数据.
        covariates: 协变量.
        outcome_col / treatment_col: 列名.
        n_folds: 交叉拟合折数.

    Returns:
        dict: ate / se / ci.
    """
    X = df[list(covariates)].values
    t = df[treatment_col].values.astype(int)
    y = df[outcome_col].values
    n = len(df)

    # 数值稳定:propensity 裁剪到 [ε, 1-ε]
    eps = 0.02

    # 交叉拟合
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)
    psi = np.zeros(n)  # 每个样本的 DR 影响函数

    for fold_idx, (train_idx, test_idx) in enumerate(kf.split(X)):
        X_tr, X_te = X[train_idx], X[test_idx]
        t_tr = t[train_idx]
        y_tr = y[train_idx]

        # 1) propensity model
        prop_model = LogisticRegression(max_iter=1000, C=1.0)
        prop_model.fit(X_tr, t_tr)
        e_hat = np.clip(prop_model.predict_proba(X_te)[:, 1], eps, 1 - eps)

        # 2) outcome models —— 分别在 T=1 / T=0 子样本上拟合
        m1 = GradientBoostingRegressor(n_estimators=100, max_depth=3, random_state=42)
        m0 = GradientBoostingRegressor(n_estimators=100, max_depth=3, random_state=42)
        m1.fit(X_tr[t_tr == 1], y_tr[t_tr == 1])
        m0.fit(X_tr[t_tr == 0], y_tr[t_tr == 0])

        m1_hat = m1.predict(X_te)
        m0_hat = m0.predict(X_te)

        # 3) DR 影响函数(逐样本)
        t_te = t[test_idx]
        y_te = y[test_idx]
        psi[test_idx] = (
            m1_hat
            - m0_hat
            + t_te * (y_te - m1_hat) / e_hat
            - (1 - t_te) * (y_te - m0_hat) / (1 - e_hat)
        )

    ate = float(np.mean(psi))
    se = float(np.std(psi, ddof=1) / np.sqrt(n))  # 影响函数 SE
    ci = (ate - 1.96 * se, ate + 1.96 * se)

    return {"ate": ate, "se": se, "ci": (float(ci[0]), float(ci[1]))}


# ---------------------------------------------------------------------------
# 方法四:合成控制 (KNN 简化版)
# ---------------------------------------------------------------------------
@timer
def synthetic_control_simple(
    df: pd.DataFrame,
    covariates: tuple[str, ...],
    outcome_col: str = "post_gmv",
    treatment_col: str = "treatment",
    k: int = 5,
) -> dict[str, Any]:
    """KNN 风格合成控制法.

    经典 Abadie SCM 是一个带约束的优化问题(权重 ≥0 且 Σw=1).
    本简化版以 *K 近邻平均* 作为合成反事实,等价于均匀权重的 SCM:
        Y_counterfactual(i) = mean_{j ∈ kNN_control(i)} Y_j
    随后:
        ATE = mean_i [ Y_treated(i) - Y_counterfactual(i) ]

    Args:
        df: 实验数据.
        covariates: 协变量(用于度量近邻).
        outcome_col / treatment_col: 列名.
        k: 近邻数.

    Returns:
        dict: ate / method / n_treated.
    """
    treated_mask = df[treatment_col] == 1
    X_t = df.loc[treated_mask, list(covariates)].values
    X_c = df.loc[~treated_mask, list(covariates)].values
    y_t = df.loc[treated_mask, outcome_col].values
    y_c = df.loc[~treated_mask, outcome_col].values

    # 标准化以确保各协变量等权
    scaler = StandardScaler().fit(np.vstack([X_t, X_c]))
    X_t_s = scaler.transform(X_t)
    X_c_s = scaler.transform(X_c)

    nn = NearestNeighbors(n_neighbors=min(k, len(X_c_s)))
    nn.fit(X_c_s)
    _, idx = nn.kneighbors(X_t_s)

    # 每个 treated 单元的反事实 = 其 K 近邻对照的平均结果
    y_counterfactual = y_c[idx].mean(axis=1)
    individual_effects = y_t - y_counterfactual
    ate = float(np.mean(individual_effects))

    return {
        "ate": ate,
        "method": "knn-synthetic-control",
        "n_treated": int(treated_mask.sum()),
    }


# ---------------------------------------------------------------------------
# 方法比较与可视化
# ---------------------------------------------------------------------------
def compare_methods(
    df: pd.DataFrame,
    ground_truth_abs: float,
    ground_truth_rel: float,
) -> pd.DataFrame:
    """统一执行 5 种方法 (Naive + 4 因果) 并返回对照表.

    各方法估计的是 post_gmv 的「绝对增量」(单位:金额),与 ground truth
    的绝对真值 ``true_ate_abs`` 同量纲,直接比较;同时换算相对提升口径用于叙事。

    Args:
        df: 实验数据.
        ground_truth_abs: 绝对真值 ATE(单位:金额),用于数值校验.
        ground_truth_rel: 相对真值 ATE(如 0.12),用于业务叙事.

    Returns:
        DataFrame: method / ate_estimate / ate_relative / bias / abs_bias_pct / se.
    """
    cov = CAUSAL_CONFIG.covariates
    rows: list[dict[str, Any]] = []

    # 1) 朴素估计(基线 / 有偏)
    naive = compute_naive_ate(df)
    rows.append({"method": "Naive Diff", "ate_estimate": naive, "se": np.nan})

    # 2) PSM
    psm = propensity_score_matching(df, cov, caliper=CAUSAL_CONFIG.psm_caliper)
    rows.append({"method": "PSM", "ate_estimate": psm["ate"], "se": psm["ate_se"]})

    # 3) DID
    did = did_estimator(df)
    rows.append({"method": "DID", "ate_estimate": did["ate_did"], "se": did["se"]})

    # 4) DR
    dr = doubly_robust_estimator(df, cov, n_folds=CAUSAL_CONFIG.dr_n_folds)
    rows.append({"method": "Doubly Robust", "ate_estimate": dr["ate"], "se": dr["se"]})

    # 5) Synthetic Control
    sc = synthetic_control_simple(df, cov)
    rows.append({"method": "Synthetic Control", "ate_estimate": sc["ate"], "se": np.nan})

    out = pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # bias 直接在绝对口径上计算(估计与 true_ate_abs 同量纲,最严谨);
    # 另外换算相对提升 = 绝对 ATE / E[post_gmv | control],供业务叙事展示。
    # ------------------------------------------------------------------
    baseline = float(df.loc[df["treatment"] == 0, "post_gmv"].mean())
    out["ate_relative"] = out["ate_estimate"] / baseline
    out["se_relative"] = out["se"] / baseline

    out["bias"] = out["ate_estimate"] - ground_truth_abs
    out["abs_bias_pct"] = (out["bias"].abs() / abs(ground_truth_abs)) * 100.0

    # 保存 PSM 平衡诊断字典到 attrs (供后续作图复用)
    out.attrs["smd_before"] = psm["smd_before"]
    out.attrs["smd_after"] = psm["smd_after"]
    out.attrs["baseline_post_gmv"] = baseline

    # 持久化到 processed/
    save_parquet(
        out[
            [
                "method",
                "ate_estimate",
                "ate_relative",
                "bias",
                "abs_bias_pct",
                "se",
                "se_relative",
            ]
        ],
        PATHS.processed_dir / "causal_results.parquet",
    )
    return out


def plot_smd_balance(
    smd_before: dict[str, float],
    smd_after: dict[str, float],
    save_path: Path,
) -> None:
    """绘制 PSM 匹配前后 |SMD| 对比.

    工业界约定 |SMD| < 0.1 即视为协变量平衡。
    图形采用横向 dot plot,直观对比 before vs after。
    """
    apply_plot_style()
    covariates = list(smd_before.keys())
    before_vals = [abs(smd_before[c]) for c in covariates]
    after_vals = [abs(smd_after[c]) for c in covariates]

    fig, ax = plt.subplots(figsize=(9, 0.6 * len(covariates) + 2))
    y_pos = np.arange(len(covariates))

    ax.scatter(
        before_vals,
        y_pos,
        s=140,
        color=ANTHROPIC_COLORS["muted"],
        label="Before matching",
        zorder=3,
    )
    ax.scatter(
        after_vals,
        y_pos,
        s=140,
        color=ANTHROPIC_COLORS["primary"],
        label="After matching",
        zorder=3,
    )
    # 连接线:展示 SMD 改善幅度
    for i in range(len(covariates)):
        ax.plot(
            [before_vals[i], after_vals[i]],
            [i, i],
            color=ANTHROPIC_COLORS["accent"],
            alpha=0.5,
            zorder=2,
        )

    ax.axvline(0.1, color="red", linestyle="--", alpha=0.7, label="|SMD|=0.1 threshold")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(covariates)
    ax.set_xlabel("|Standardized Mean Difference|")
    ax.set_title("Covariate Balance: PSM Before vs After")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close(fig)
    logger.info(f"🖼  保存 {save_path.name}")


def plot_method_comparison(results_df: pd.DataFrame, ground_truth: float, save_path: Path) -> None:
    """绘制各方法 ATE 估计对比柱状图,红虚线为真值."""
    apply_plot_style()
    fig, ax = plt.subplots(figsize=(10, 6))

    methods = results_df["method"].values
    # 用相对提升口径作图,与 ground truth (0.12) 同量纲
    estimates = results_df["ate_relative"].values
    errors = results_df["se_relative"].fillna(0).values

    bar_colors = [
        ANTHROPIC_COLORS["muted"] if m == "Naive Diff" else ANTHROPIC_COLORS["primary"]
        for m in methods
    ]

    ax.bar(
        methods,
        estimates,
        yerr=errors,
        capsize=6,
        color=bar_colors,
        edgecolor=ANTHROPIC_COLORS["secondary"],
        linewidth=1.2,
    )
    ax.axhline(
        ground_truth,
        color="red",
        linestyle="--",
        linewidth=2,
        label=f"Ground Truth ATE = {ground_truth:.4f}",
    )
    ax.set_ylabel("Relative ATE (lift vs control baseline)")
    ax.set_title("Causal Inference Method Comparison")
    ax.legend()
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close(fig)
    logger.info(f"🖼  保存 {save_path.name}")


# ---------------------------------------------------------------------------
# main 入口
# ---------------------------------------------------------------------------
def main() -> None:
    """端到端因果推断流水线."""
    data_path = PATHS.processed_dir / "experiment_data.parquet"
    gt_path = PATHS.processed_dir / "ground_truth.json"

    # 前置数据检查
    if not data_path.exists():
        logger.error(f"❌ 未找到 {data_path};请先运行 src/01_data_pipeline.py 生成实验数据")
        sys.exit(1)

    # 加载数据与真值
    df = load_parquet(data_path)
    if gt_path.exists():
        with open(gt_path, encoding="utf-8") as f:
            gt = json.load(f)
        ground_truth_rel = float(gt.get("true_ate", CAUSAL_CONFIG.ground_truth_ate))
        # 绝对真值用于数值校验;若旧版 ground_truth.json 无该字段则按相对口径换算
        ground_truth_abs = float(
            gt.get(
                "true_ate_abs",
                ground_truth_rel * gt.get("control_mean_post_gmv", 1.0),
            )
        )
    else:
        ground_truth_rel = CAUSAL_CONFIG.ground_truth_ate
        ground_truth_abs = ground_truth_rel * float(df.loc[df["treatment"] == 0, "post_gmv"].mean())
        logger.warning(
            f"⚠️  未找到 ground_truth.json,使用 CAUSAL_CONFIG 默认相对值 {ground_truth_rel}"
        )

    logger.info(f"🎯 真实 ATE:相对 {ground_truth_rel:.4f} | 绝对 {ground_truth_abs:.2f}")

    # 平行趋势检验
    pt = parallel_trends_test(df)
    logger.info(
        f"🧪 平行趋势检验: p={pt['p_value']:.4f}  "
        f"{'通过 ✓' if pt['passes'] else '未通过 ✗ (DID 估计需谨慎解读)'}"
    )

    # 方法对照
    results = compare_methods(
        df,
        ground_truth_abs=ground_truth_abs,
        ground_truth_rel=ground_truth_rel,
    )
    logger.info("\n" + results.to_string(index=False))

    # 可视化(相对口径,与 0.12 同量纲,业务可读)
    PATHS.figures_dir.mkdir(parents=True, exist_ok=True)
    plot_method_comparison(
        results, ground_truth_rel, PATHS.figures_dir / "causal_method_comparison.png"
    )
    plot_smd_balance(
        results.attrs["smd_before"],
        results.attrs["smd_after"],
        PATHS.figures_dir / "psm_smd_balance.png",
    )

    logger.info("✅ 04_causal_inference 流程完成")


if __name__ == "__main__":
    main()
