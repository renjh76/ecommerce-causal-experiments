"""05_uplift_modeling —— 增益建模(Uplift Modeling).

================================================================================
项目核心 2:回答「对谁干预最有效」,而非「谁会流失」。

与传统监督学习的本质区别
--------------------------------------------------------------------------------
传统做法(简历常见)::

    XGBoost 二分类预测「谁会购买 / 谁会流失」 → 对高概率人群投放

Uplift 做法(本模块)::

    建模「干预带来的增量(treatment effect)」 → 对增量最大人群投放

二者优化目标完全不同:前者可能把营销预算浪费在「本来就会买」的人(sure things)
身上,后者精准定位「被营销推动才会买」的「可说服人群」(persuadables)。

实现的四种 Meta-Learner / 因果机器学习方法
--------------------------------------------------------------------------------
1. T-Learner —— 双模型,分别建模 treated / control 的 outcome
2. S-Learner —— 单模型,treatment 作为特征
3. X-Learner —— 改进版,适合处置组/对照组不平衡
4. Causal Forest —— econml SOTA 实现(不可用时回退到随机森林 T-Learner)

评估指标:Qini 曲线、Uplift 曲线、AUUC(Area Under Uplift Curve)。
业务输出:按预测 uplift 排序,Top-K 即「营销敏感人群」。
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from src.config import PATHS, UPLIFT_CONFIG
from src.utils import (
    ANTHROPIC_COLORS,
    apply_plot_style,
    load_parquet,
    logger,
    save_parquet,
    timer,
)

# numpy 2.x 将 np.trapz 更名为 np.trapezoid;此处做向后兼容
_trapz = getattr(np, "trapezoid", getattr(np, "trapz", None))


# ---------------------------------------------------------------------------
# 数据准备
# ---------------------------------------------------------------------------
def make_uplift_data(
    df: pd.DataFrame,
    covariates: list[str],
    outcome_col: str,
    treatment_col: str,
    test_size: float = 0.30,
    seed: int = 42,
) -> dict[str, Any]:
    """切分训练 / 测试集,并保持处置组比例稳定(分层抽样).

    Args:
        df: 实验数据.
        covariates: 特征列名列表.
        outcome_col: 结果变量列名.
        treatment_col: 处置标记列名(0/1).
        test_size: 测试集比例.
        seed: 随机种子.

    Returns:
        含 X_train/X_test/y_train/y_test/t_train/t_test/ids_test 的字典.
    """
    x = df[covariates].to_numpy(dtype=float)
    y = df[outcome_col].to_numpy(dtype=float)
    t = df[treatment_col].to_numpy(dtype=int)
    ids = df["customer_id"].to_numpy()

    # 按 treatment 分层,保证训练/测试集处置比例一致
    x_tr, x_te, y_tr, y_te, t_tr, t_te, _, id_te = train_test_split(
        x, y, t, ids, test_size=test_size, random_state=seed, stratify=t
    )
    logger.info(
        f"📦 数据切分:train={len(x_tr):,} test={len(x_te):,} " f"(test 处置率={t_te.mean():.3f})"
    )
    return {
        "X_train": x_tr,
        "X_test": x_te,
        "y_train": y_tr,
        "y_test": y_te,
        "t_train": t_tr,
        "t_test": t_te,
        "ids_test": id_te,
    }


# ---------------------------------------------------------------------------
# Meta-Learners
# ---------------------------------------------------------------------------
def _base_regressor() -> GradientBoostingRegressor:
    """统一的基学习器构造器,保证四种方法可比."""
    return GradientBoostingRegressor(
        n_estimators=UPLIFT_CONFIG.n_estimators,
        max_depth=UPLIFT_CONFIG.max_depth,
        random_state=UPLIFT_CONFIG.random_state,
    )


@timer
def t_learner(
    x_train: np.ndarray, y_train: np.ndarray, t_train: np.ndarray, x_test: np.ndarray
) -> np.ndarray:
    """T-Learner(Two-Model 法).

    分别在 treated / control 子样本上训练 outcome 模型,
    个体 uplift = mu1(x) - mu0(x)。

    缺点:两个模型独立训练,误差不抵消,小样本不稳定。
    """
    m1 = _base_regressor().fit(x_train[t_train == 1], y_train[t_train == 1])
    m0 = _base_regressor().fit(x_train[t_train == 0], y_train[t_train == 0])
    return m1.predict(x_test) - m0.predict(x_test)


@timer
def s_learner(
    x_train: np.ndarray, y_train: np.ndarray, t_train: np.ndarray, x_test: np.ndarray
) -> np.ndarray:
    """S-Learner(Single-Model 法).

    将 treatment 作为一个特征拼入 X,单模型拟合;
    预测时分别令 T=1 / T=0,差值即 uplift。

    缺点:treatment 特征可能被弱化(正则化淹没),低估效应。
    """
    xt_train = np.column_stack([x_train, t_train])
    model = _base_regressor().fit(xt_train, y_train)

    x1 = np.column_stack([x_test, np.ones(len(x_test))])
    x0 = np.column_stack([x_test, np.zeros(len(x_test))])
    return model.predict(x1) - model.predict(x0)


@timer
def x_learner(
    x_train: np.ndarray, y_train: np.ndarray, t_train: np.ndarray, x_test: np.ndarray
) -> np.ndarray:
    """X-Learner(Künzel et al. 2019).

    四阶段:
      1. 基模型 mu0, mu1(同 T-Learner)
      2. 估计个体处置效应代理:
         D_treated = Y_t - mu0(X_t),  D_control = mu1(X_c) - Y_c
      3. 在 treated / control 上分别拟合 tau1, tau0 模型
      4. 用倾向得分 g(x) 加权:tau(x) = g·tau0 + (1-g)·tau1

    对处置组 / 对照组样本量不平衡更稳健。
    """
    x1, y1 = x_train[t_train == 1], y_train[t_train == 1]
    x0, y0 = x_train[t_train == 0], y_train[t_train == 0]

    # Stage 1
    mu1 = _base_regressor().fit(x1, y1)
    mu0 = _base_regressor().fit(x0, y0)

    # Stage 2:个体处置效应代理
    d1 = y1 - mu0.predict(x1)  # treated:实际 - 反事实(对照模型预测)
    d0 = mu1.predict(x0) - y0  # control:反事实(处置模型预测)- 实际

    # Stage 3
    tau1 = _base_regressor().fit(x1, d1)
    tau0 = _base_regressor().fit(x0, d0)

    # Stage 4:倾向得分加权
    g = LogisticRegression(max_iter=1000).fit(x_train, t_train)
    ps = g.predict_proba(x_test)[:, 1]
    return ps * tau0.predict(x_test) + (1 - ps) * tau1.predict(x_test)


@timer
def causal_forest(
    x_train: np.ndarray, y_train: np.ndarray, t_train: np.ndarray, x_test: np.ndarray
) -> np.ndarray:
    """Causal Forest(econml CausalForestDML;不可用时回退随机森林 T-Learner).

    econml 的 CausalForestDML 是当前异质处置效应估计的 SOTA 之一,
    通过 honest splitting 给出渐近无偏的 CATE 估计。
    """
    try:
        from econml.dml import CausalForestDML  # 延迟导入,避免重依赖阻塞模块加载

        est = CausalForestDML(
            n_estimators=UPLIFT_CONFIG.n_estimators,
            max_depth=UPLIFT_CONFIG.max_depth,
            random_state=UPLIFT_CONFIG.random_state,
        )
        est.fit(Y=y_train, T=t_train, X=x_train)
        logger.info("🌲 Causal Forest:使用 econml CausalForestDML")
        return est.effect(x_test)
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            f"⚠️  econml 不可用或拟合失败({type(exc).__name__})," f"回退到 RandomForest T-Learner"
        )
        rf_kwargs = dict(
            n_estimators=UPLIFT_CONFIG.n_estimators,
            max_depth=UPLIFT_CONFIG.max_depth,
            random_state=UPLIFT_CONFIG.random_state,
        )
        m1 = RandomForestRegressor(**rf_kwargs).fit(x_train[t_train == 1], y_train[t_train == 1])
        m0 = RandomForestRegressor(**rf_kwargs).fit(x_train[t_train == 0], y_train[t_train == 0])
        return m1.predict(x_test) - m0.predict(x_test)


# ---------------------------------------------------------------------------
# 评估指标:Qini / Uplift / AUUC
# ---------------------------------------------------------------------------
def qini_curve(
    uplift_pred: np.ndarray, y_test: np.ndarray, t_test: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Qini 曲线.

    将用户按预测 uplift 降序排列,逐步纳入人群,计算累计增益::

        Qini(k) = Y_t(k) - Y_c(k) * N_t(k) / N_c(k)

    Args:
        uplift_pred: 预测的个体 uplift.
        y_test: 实际结果.
        t_test: 实际处置标记.

    Returns:
        (人群覆盖比例数组, Qini 值数组).
    """
    order = np.argsort(-uplift_pred)
    y = y_test[order]
    t = t_test[order]

    cum_t = np.cumsum(t)  # 累计处置人数
    cum_c = np.cumsum(1 - t)  # 累计对照人数
    cum_yt = np.cumsum(y * t)  # 累计处置组结果
    cum_yc = np.cumsum(y * (1 - t))  # 累计对照组结果

    # 避免除零:对照人数为 0 时 ratio 记 0
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(cum_c > 0, cum_t / cum_c, 0.0)
    qini = cum_yt - cum_yc * ratio

    frac = np.arange(1, len(y) + 1) / len(y)
    return frac, qini


def uplift_curve(
    uplift_pred: np.ndarray, y_test: np.ndarray, t_test: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Uplift 曲线(基于响应率差,而非绝对计数)."""
    order = np.argsort(-uplift_pred)
    y = y_test[order]
    t = t_test[order]

    cum_t = np.cumsum(t)
    cum_c = np.cumsum(1 - t)
    cum_yt = np.cumsum(y * t)
    cum_yc = np.cumsum(y * (1 - t))

    with np.errstate(divide="ignore", invalid="ignore"):
        rate_t = np.where(cum_t > 0, cum_yt / cum_t, 0.0)
        rate_c = np.where(cum_c > 0, cum_yc / cum_c, 0.0)
    n = np.arange(1, len(y) + 1)
    uplift = (rate_t - rate_c) * n  # 增益人数当量

    frac = n / len(y)
    return frac, uplift


def auuc_score(uplift_pred: np.ndarray, y_test: np.ndarray, t_test: np.ndarray) -> float:
    """AUUC(Area Under Uplift Curve),用梯形积分并按曲线尺度归一化.

    归一化方式:除以「完美排序」可达到的最大面积近似(末端总增益 × 0.5),
    使不同方法可横向比较,数值越大越好。
    """
    frac, uplift = uplift_curve(uplift_pred, y_test, t_test)
    area = _trapz(uplift, frac)
    # 随机策略基线面积 = 末端值 × 0.5(直线三角形)
    rand_area = 0.5 * uplift[-1] if len(uplift) else 0.0
    denom = abs(rand_area) if rand_area != 0 else 1.0
    return float(area / denom)


def qini_coefficient(uplift_pred: np.ndarray, y_test: np.ndarray, t_test: np.ndarray) -> float:
    """Qini 系数 = (模型 Qini 曲线下面积 - 随机基线面积) 的归一化值."""
    frac, qini = qini_curve(uplift_pred, y_test, t_test)
    model_area = _trapz(qini, frac)
    rand_area = 0.5 * qini[-1] if len(qini) else 0.0
    denom = abs(rand_area) if rand_area != 0 else 1.0
    return float((model_area - rand_area) / denom)


def evaluate_models(
    model_predictions: dict[str, np.ndarray],
    y_test: np.ndarray,
    t_test: np.ndarray,
) -> pd.DataFrame:
    """对每个方法计算 AUUC 与 Qini 系数,返回评估表."""
    rows = []
    for name, pred in model_predictions.items():
        rows.append(
            {
                "method": name,
                "auuc": auuc_score(pred, y_test, t_test),
                "qini_coef": qini_coefficient(pred, y_test, t_test),
            }
        )
    out = pd.DataFrame(rows).sort_values("qini_coef", ascending=False)
    return out.reset_index(drop=True)


# ---------------------------------------------------------------------------
# 业务输出:Top-K 营销名单
# ---------------------------------------------------------------------------
def select_top_k_users(
    uplift_pred: np.ndarray,
    user_ids: np.ndarray,
    k_ratio: float = 0.30,
) -> pd.DataFrame:
    """按预测 uplift 降序取 Top-K 用户作为「营销敏感人群」.

    Args:
        uplift_pred: 个体 uplift 预测.
        user_ids: 与预测一一对应的用户 ID.
        k_ratio: Top 比例(默认 0.30,即 Top 30%).

    Returns:
        含 rank / customer_id / predicted_uplift 的 DataFrame.
    """
    k = max(1, int(len(uplift_pred) * k_ratio))
    order = np.argsort(-uplift_pred)[:k]
    return pd.DataFrame(
        {
            "rank": np.arange(1, k + 1),
            "customer_id": user_ids[order],
            "predicted_uplift": uplift_pred[order],
        }
    )


# ---------------------------------------------------------------------------
# 可视化
# ---------------------------------------------------------------------------
def plot_qini_curves(
    model_predictions: dict[str, np.ndarray],
    y_test: np.ndarray,
    t_test: np.ndarray,
    save_path: Path,
) -> None:
    """叠加绘制四种方法的 Qini 曲线 + 随机基线."""
    apply_plot_style()
    fig, ax = plt.subplots(figsize=(10, 6))

    palette = [
        ANTHROPIC_COLORS["primary"],
        ANTHROPIC_COLORS["accent"],
        ANTHROPIC_COLORS["muted"],
        ANTHROPIC_COLORS["secondary"],
    ]
    for (name, pred), color in zip(model_predictions.items(), palette):
        frac, qini = qini_curve(pred, y_test, t_test)
        ax.plot(frac, qini, label=name, color=color, linewidth=2)

    # 随机基线:从 (0,0) 到曲线末端的直线
    any_pred = next(iter(model_predictions.values()))
    _, q_ref = qini_curve(any_pred, y_test, t_test)
    ax.plot(
        [0, 1],
        [0, q_ref[-1]],
        linestyle="--",
        color="gray",
        label="Random targeting",
        linewidth=1.5,
    )

    ax.set_xlabel("Fraction of users targeted")
    ax.set_ylabel("Cumulative incremental gain (Qini)")
    ax.set_title("Uplift Modeling: Qini Curve Comparison")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close(fig)
    logger.info(f"🖼  保存 {save_path.name}")


# ---------------------------------------------------------------------------
# main 入口
# ---------------------------------------------------------------------------
def main() -> None:
    """端到端 Uplift Modeling 流水线."""
    data_path = PATHS.processed_dir / "experiment_data.parquet"
    if not data_path.exists():
        logger.error(f"❌ 未找到 {data_path};请先运行 src/01_data_pipeline.py 生成实验数据")
        sys.exit(1)

    df = load_parquet(data_path)
    covariates = ["pre_gmv", "recency", "frequency", "monetary", "is_weekend_buyer"]

    split = make_uplift_data(
        df,
        covariates=covariates,
        outcome_col="post_gmv",
        treatment_col="treatment",
        test_size=UPLIFT_CONFIG.test_size,
        seed=UPLIFT_CONFIG.random_state,
    )

    logger.info("🚀 训练四种 Uplift 模型 ...")
    preds = {
        "T-Learner": t_learner(
            split["X_train"], split["y_train"], split["t_train"], split["X_test"]
        ),
        "S-Learner": s_learner(
            split["X_train"], split["y_train"], split["t_train"], split["X_test"]
        ),
        "X-Learner": x_learner(
            split["X_train"], split["y_train"], split["t_train"], split["X_test"]
        ),
        "Causal Forest": causal_forest(
            split["X_train"], split["y_train"], split["t_train"], split["X_test"]
        ),
    }

    # 评估
    eval_df = evaluate_models(preds, split["y_test"], split["t_test"])
    logger.info("\n📊 模型评估(按 Qini 系数降序):\n" + eval_df.to_string(index=False))

    # 选最佳模型产出营销名单
    best_method = eval_df.iloc[0]["method"]
    best_pred = preds[best_method]
    top_users = select_top_k_users(best_pred, split["ids_test"], k_ratio=UPLIFT_CONFIG.top_k_ratio)
    logger.info(
        f"🎯 最佳模型 = {best_method};Top {UPLIFT_CONFIG.top_k_ratio:.0%} "
        f"营销敏感人群共 {len(top_users):,} 人"
    )

    # 可视化
    PATHS.figures_dir.mkdir(parents=True, exist_ok=True)
    plot_qini_curves(
        preds,
        split["y_test"],
        split["t_test"],
        PATHS.figures_dir / "uplift_qini_curves.png",
    )

    # 持久化
    eval_df["best_model"] = best_method
    save_parquet(eval_df, PATHS.processed_dir / "uplift_results.parquet")
    save_parquet(top_users, PATHS.processed_dir / "uplift_top_users.parquet")

    logger.info("✅ 05_uplift_modeling 流程完成")


if __name__ == "__main__":
    main()
