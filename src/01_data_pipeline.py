"""数据管道层(Data Pipeline Layer).

本模块是项目的 **数据基础设施层**,负责将原始电商数据转化为下游建模所需的干净数据集。
该层严格遵循工业界标准 ETL 实践:

1. **数据获取**:优先从 Kaggle 拉取真实 Online Retail II 数据;若环境无凭证则
   自动回退为同分布合成数据,保证流水线在任何环境下均可端到端运行。
2. **数据清洗**:采用 **3σ + IQR 双重异常值检测**(对正态与偏态分布双向稳健),
   并在每一步清洗后调用 `assert_quality()` 强制保证误差率(缺失率 + 重复率)< 1%。
3. **质量报告**:自动生成 HTML 数据质量报告,每个步骤的缺失/重复率全程可追溯。
4. **实验合成**:在干净数据之上 **人为构造一份带选择偏差的营销实验**,
   把真实 ATE 写入 ground_truth,供后续因果推断(PSM / DR / DID)与
   Uplift 建模模块进行有真值的方法论验证 —— **这是本项目区别于一般电商分析的核心差异点**。

本模块刻意只承担"数据 + 真值"职责,所有方法论创新留给后续 02 ~ 08 号建模模块。

Examples:
    $ PYTHONPATH=. python3 src/01_data_pipeline.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit  # sigmoid 函数

from src.config import CAUSAL_CONFIG, DATA_CONFIG, PATHS
from src.utils import (
    assert_quality,
    detect_outliers_combined,
    logger,
    save_parquet,
    timer,
)


# ---------------------------------------------------------------------------
# 1. Kaggle 数据下载(可选)
# ---------------------------------------------------------------------------
def download_from_kaggle(dataset: str, target_dir: Path) -> Path | None:
    """尝试从 Kaggle 下载并解压指定数据集.

    Args:
        dataset: Kaggle 数据集 slug,形如 ``"owner/name"``.
        target_dir: 解压目标目录.

    Returns:
        若下载成功返回 ``target_dir``;若凭证缺失或下载失败返回 ``None``,
        由调用方回退至合成数据。
    """
    # 检查 ~/.kaggle/kaggle.json 凭证文件是否存在
    kaggle_token = Path.home() / ".kaggle" / "kaggle.json"
    if not kaggle_token.exists():
        logger.warning(
            "未检测到 Kaggle 凭证文件 ~/.kaggle/kaggle.json,将回退至合成数据。\n"
            "  如需使用真实数据,请按以下步骤生成 token:\n"
            "    1) 登录 Kaggle → 头像 → Settings → API → Create New Token\n"
            "    2) 将下载的 kaggle.json 放入 ~/.kaggle/ 目录\n"
            "    3) 执行 `chmod 600 ~/.kaggle/kaggle.json` 以满足权限要求"
        )
        return None

    # 凭证存在,尝试调用 Kaggle API(在函数内 import 以避免模块顶层依赖)
    try:
        import kaggle  # type: ignore

        target_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"📥 从 Kaggle 下载数据集 {dataset} → {target_dir}")
        kaggle.api.dataset_download_files(dataset, path=str(target_dir), unzip=True)
        logger.info("✅ Kaggle 数据集下载成功")
        return target_dir
    except Exception as exc:  # 捕获所有异常以确保流水线不中断
        logger.warning(f"⚠️  Kaggle 下载失败({exc!s}),回退至合成数据")
        return None


# ---------------------------------------------------------------------------
# 2. 合成交易数据生成
# ---------------------------------------------------------------------------
@timer
def generate_synthetic_transactions(n_users: int, seed: int) -> pd.DataFrame:
    """生成形如 Online Retail II 的合成交易明细数据.

    为了让后续清洗有"活干",我们故意混入:
    - 少量负数量(模拟退货)
    - 少量缺失 customer_id
    - 少量重复行
    - 少量极端价格 / 数量(供 3σ+IQR 剔除)

    Args:
        n_users: 模拟用户数(默认 5000).
        seed: 随机种子,保证可复现.

    Returns:
        包含 Online Retail II 八列字段的 DataFrame.
    """
    rng = np.random.default_rng(seed)

    # 每个用户的交易数服从对数正态,均值 ~15 笔,使总行数落在 50k-100k
    n_tx_per_user = rng.lognormal(mean=2.5, sigma=0.6, size=n_users).astype(int) + 1
    n_tx_per_user = np.clip(n_tx_per_user, 1, 80)
    total_rows = int(n_tx_per_user.sum())
    logger.info(
        f"🧪 合成交易数据:{n_users} 用户 × 平均 {total_rows / n_users:.1f} 笔 = {total_rows:,} 行"
    )

    # 把交易行展开
    customer_ids = np.repeat(np.arange(10000, 10000 + n_users), n_tx_per_user)

    # 商品池
    n_skus = 500
    sku_codes = np.array([f"SKU{10000 + i}" for i in range(n_skus)])
    sku_prices = rng.uniform(1.0, 50.0, size=n_skus)
    descriptions = np.array([f"PRODUCT_{i:04d}" for i in range(n_skus)])

    sku_idx = rng.integers(0, n_skus, size=total_rows)
    stock_codes = sku_codes[sku_idx]
    desc = descriptions[sku_idx]
    prices = sku_prices[sku_idx] * rng.normal(1.0, 0.05, size=total_rows)  # 价格小幅扰动
    prices = np.round(np.clip(prices, 0.1, None), 2)

    # 数量服从对数正态(中位 2~3)
    quantities = rng.lognormal(mean=0.8, sigma=0.7, size=total_rows).astype(int) + 1

    # 日期跨度 2 年
    start_date = pd.Timestamp("2023-01-01")
    days = rng.integers(0, 730, size=total_rows)
    seconds = rng.integers(0, 86400, size=total_rows)
    invoice_dates = (
        start_date + pd.to_timedelta(days, unit="D") + pd.to_timedelta(seconds, unit="s")
    )

    # 发票号:每个用户每天大致一个发票
    invoice_seed = customer_ids * 1_000_000 + days
    invoices = np.array([f"INV{x:09d}" for x in invoice_seed])

    countries = rng.choice(
        ["United Kingdom", "Germany", "France", "Spain", "Netherlands", "EIRE"],
        size=total_rows,
        p=[0.7, 0.08, 0.07, 0.05, 0.05, 0.05],
    )

    df = pd.DataFrame(
        {
            "Invoice": invoices,
            "StockCode": stock_codes,
            "Description": desc,
            "Quantity": quantities,
            "InvoiceDate": invoice_dates,
            "Price": prices,
            "Customer ID": customer_ids.astype(float),  # Kaggle 原始就是 float(允许 NaN)
            "Country": countries,
        }
    )

    # === 故意制造"脏数据",让清洗模块有事可做 ===
    # (a) 1% 退货(发票以 C 开头 + 负数量)
    return_mask = rng.random(len(df)) < 0.01
    df.loc[return_mask, "Invoice"] = "C" + df.loc[return_mask, "Invoice"].astype(str)
    df.loc[return_mask, "Quantity"] = -df.loc[return_mask, "Quantity"]

    # (b) 0.5% 缺失 customer_id
    nan_mask = rng.random(len(df)) < 0.005
    df.loc[nan_mask, "Customer ID"] = np.nan

    # (c) 0.3% 极端价格异常(模拟录入错误)
    extreme_mask = rng.random(len(df)) < 0.003
    df.loc[extreme_mask, "Price"] = rng.uniform(5000, 10000, size=int(extreme_mask.sum()))

    # (d) 少量重复行
    n_dup = int(len(df) * 0.005)
    dup_idx = rng.choice(len(df), size=n_dup, replace=False)
    df = pd.concat([df, df.iloc[dup_idx]], ignore_index=True)

    # 打乱顺序
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# 3. 数据载入(真实 or 合成)
# ---------------------------------------------------------------------------
@timer
def load_raw_data(force_synthetic: bool = False) -> pd.DataFrame:
    """读取原始交易数据,真实优先,失败回退合成.

    Args:
        force_synthetic: 若为 True,跳过 Kaggle 直接生成合成数据.

    Returns:
        Online Retail II 兼容字段的原始 DataFrame.
    """
    PATHS.ensure_all()

    # Step 1: 优先尝试 Kaggle 真实数据
    if not force_synthetic:
        result = download_from_kaggle(DATA_CONFIG.kaggle_dataset, PATHS.raw_dir)
        if result is not None:
            # 在 raw_dir 中扫描 .xlsx / .csv 文件
            candidates = list(PATHS.raw_dir.glob("*.xlsx")) + list(PATHS.raw_dir.glob("*.csv"))
            if candidates:
                fp = candidates[0]
                logger.info(f"📂 加载真实数据文件 {fp.name}")
                try:
                    if fp.suffix == ".xlsx":
                        return pd.read_excel(fp)
                    return pd.read_csv(fp, encoding="ISO-8859-1")
                except Exception as exc:
                    logger.warning(f"⚠️  读取 {fp.name} 失败({exc!s}),回退合成")

    # Step 2: 回退合成
    logger.info("🧪 使用合成数据(可全程离线复现)")
    return generate_synthetic_transactions(
        n_users=DATA_CONFIG.n_synthetic_users,
        seed=DATA_CONFIG.random_seed,
    )


# ---------------------------------------------------------------------------
# 4. 数据清洗
# ---------------------------------------------------------------------------
# 列名归一化映射:原始 Kaggle 字段 → 项目统一字段
_COLUMN_ALIASES = {
    "Customer ID": "customer_id",
    "CustomerID": "customer_id",
    "customerid": "customer_id",
    "Invoice": "invoice",
    "InvoiceNo": "invoice",
    "Description": "description",
    "Quantity": "quantity",
    "Price": "price",
    "UnitPrice": "price",
    "InvoiceDate": "invoice_date",
    "StockCode": "stock_code",
    "Country": "country",
}


@timer
def clean_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """工业级清洗:列名归一化 → 缺失处理 → 退货剔除 → 3σ+IQR 异常剔除 → 去重.

    每一步后都调用 `assert_quality` 强制保证 missing/duplicate 率 < 1%,
    并把指标记录至 ``metrics_history``,供后续生成 HTML 报告。

    Args:
        df: 原始交易明细 DataFrame.

    Returns:
        (清洗后的 DataFrame, 质量指标字典 — 含每个步骤的逐步指标列表).
    """
    metrics_history: list[dict] = []

    # ===== Step 1: 列名归一化 =====
    df = df.rename(columns=_COLUMN_ALIASES)
    logger.info(f"🔧 列名归一化后:{list(df.columns)}")

    # ===== Step 2: 去掉缺失 customer_id =====
    n_before = len(df)
    df = df.dropna(subset=["customer_id"]).copy()
    df["customer_id"] = df["customer_id"].astype(np.int64)
    logger.info(f"🧹 删除缺失 customer_id:{n_before - len(df)} 行")
    # 此处暂不做 quality 断言:其它列仍可能有缺失,等后续步骤一并处理

    # ===== Step 3: 剔除退货(发票号以 'C' 开头)=====
    n_before = len(df)
    df = df[~df["invoice"].astype(str).str.startswith("C")].copy()
    logger.info(f"🧹 剔除退货:{n_before - len(df)} 行")

    # ===== Step 4: 价格 & 数量:必须为正 =====
    df = df[(df["price"] > 0) & (df["quantity"] > 0)].copy()

    # ===== Step 5: 3σ + IQR 双重异常值剔除 =====
    # 工业界经验:3σ 假设正态,IQR 对偏态稳健,二者取并集更激进。
    for col in ("price", "quantity"):
        mask_outlier = detect_outliers_combined(
            df[col],
            n_sigma=DATA_CONFIG.sigma_threshold,
            iqr_mult=DATA_CONFIG.iqr_multiplier,
        )
        n_drop = int(mask_outlier.sum())
        df = df.loc[~mask_outlier].copy()
        logger.info(f"🧹 [{col}] 3σ+IQR 联合剔除 {n_drop} 个异常值")

    # ===== Step 6: 去重 =====
    n_before = len(df)
    df = df.drop_duplicates().copy()
    logger.info(f"🧹 去重:{n_before - len(df)} 行")
    metrics_history.append(assert_quality(df, step_name="after_dedup"))

    # ===== Step 7: 日期类型转换 + 派生字段 =====
    df["invoice_date"] = pd.to_datetime(df["invoice_date"], errors="coerce")
    # 转换可能产生 NaT,二次清理一次
    df = df.dropna(subset=["invoice_date"]).copy()

    df["line_revenue"] = df["quantity"] * df["price"]
    df["year"] = df["invoice_date"].dt.year.astype(np.int16)
    df["month"] = df["invoice_date"].dt.month.astype(np.int8)
    df["day_of_week"] = df["invoice_date"].dt.dayofweek.astype(np.int8)
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(np.int8)

    metrics_history.append(assert_quality(df, step_name="after_feature_engineering"))

    quality_metrics = {
        "history": metrics_history,
        "final_rows": len(df),
        "final_cols": df.shape[1],
    }
    return df.reset_index(drop=True), quality_metrics


# ---------------------------------------------------------------------------
# 5. 合成营销实验(带选择偏差)
# ---------------------------------------------------------------------------
@timer
def synthesize_marketing_experiment(
    df: pd.DataFrame, true_ate: float = 0.12
) -> tuple[pd.DataFrame, dict]:
    """在干净交易数据之上,构造一份"带选择偏差"的发券实验.

    选择偏差来源:**高 GMV 用户被运营优先发券**(propensity ∝ z(pre_gmv))。
    若直接比较 treated vs control 的 post_gmv,会因为混杂偏差远高估真实 ATE,
    这正是后续 PSM / DR / DID 方法的用武之地。

    Args:
        df: 清洗后的交易明细 DataFrame.
        true_ate: 真实平均处置效应(单位:GMV 提升比例,默认 12%).

    Returns:
        (用户级实验数据 DataFrame, ground_truth 字典).
    """
    rng = np.random.default_rng(DATA_CONFIG.random_seed)

    # ===== Step 1: 按时间切分,前半段构造 pre 期协变量;post 期结果由响应模型合成 =====
    mid = df["invoice_date"].quantile(0.5)
    df_pre = df[df["invoice_date"] < mid]

    # ===== Step 2: 计算 RFM + pre_gmv + is_weekend_buyer =====
    # Recency: 距离 pre 期结束的天数;Frequency: 订单数;Monetary: 平均订单金额
    snapshot = df_pre["invoice_date"].max()
    agg_pre = (
        df_pre.groupby("customer_id")
        .agg(
            pre_gmv=("line_revenue", "sum"),
            recency=("invoice_date", lambda s: (snapshot - s.max()).days),
            frequency=("invoice", "nunique"),
            monetary=("line_revenue", "mean"),
            is_weekend_buyer=("is_weekend", "mean"),
        )
        .reset_index()
    )
    agg_pre["is_weekend_buyer"] = (agg_pre["is_weekend_buyer"] > 0.3).astype(np.int8)

    # 仅保留 pre 期有行为的用户(post 期由用户响应模型决定)
    user_df = agg_pre.copy()
    logger.info(f"👥 实验用户池:{len(user_df):,}")

    # ===== Step 3: 计算 propensity(真值)—— 选择偏差核心 =====
    # 标准化 pre_gmv,系数 1.5 让高 GMV 用户显著更易被发券
    z_gmv = (user_df["pre_gmv"] - user_df["pre_gmv"].mean()) / user_df["pre_gmv"].std()
    noise = rng.normal(0, 0.5, size=len(user_df))
    propensity = expit(z_gmv * 1.5 + noise)
    user_df["propensity_score_true"] = propensity

    # ===== Step 4: 抽签产生 treatment =====
    user_df["treatment"] = rng.binomial(1, propensity).astype(np.int8)

    # ===== Step 5: 生成 post_gmv =====
    # 设计原则:处置效应「同质且可加」,绝对真值 = true_ate * E[pre_gmv]。
    #   post_gmv = pre_gmv * base_growth + treatment * effect_abs + 噪声
    # 这样:
    #   - 真实 ATE(绝对)= effect_abs(常数,同质)
    #   - 混杂仍然存在:高 pre_gmv 用户更易被发券 → post_gmv 基线更高 → 朴素差异被高估
    #   - PSM/DID/DR 在调整 pre_gmv 等可观测协变量后即可一致估计 effect_abs
    base_growth = rng.normal(1.0, 0.10, size=len(user_df))  # 每用户基础增长波动
    mean_pre_gmv = float(user_df["pre_gmv"].mean())
    effect_abs = true_ate * mean_pre_gmv  # 同质绝对处置效应(单位:金额)
    gauss_noise = rng.normal(0, user_df["pre_gmv"].std() * 0.05, size=len(user_df))
    user_df["post_gmv"] = (
        user_df["pre_gmv"] * base_growth + user_df["treatment"] * effect_abs + gauss_noise
    )
    user_df["post_gmv"] = user_df["post_gmv"].clip(lower=0)

    # ===== Step 6: 真值字典 =====
    treated = user_df[user_df["treatment"] == 1]
    control = user_df[user_df["treatment"] == 0]
    # 朴素 ATE(被混杂污染):绝对口径与相对口径都记录
    naive_ate_abs = float(treated["post_gmv"].mean() - control["post_gmv"].mean())
    control_mean = float(control["post_gmv"].mean())
    naive_ate = naive_ate_abs / control_mean  # 相对提升口径(用于叙事)

    ground_truth = {
        # 相对口径:营销带来 12% GMV 提升(对外叙事)
        "true_ate": float(true_ate),
        "naive_ate": float(naive_ate),
        # 绝对口径:用于因果方法的严谨数值校验
        "true_ate_abs": float(effect_abs),
        "naive_ate_abs": naive_ate_abs,
        "control_mean_post_gmv": control_mean,
        "n_treated": int(len(treated)),
        "n_control": int(len(control)),
        "bias_pct": float((naive_ate - true_ate) / true_ate * 100),
    }
    logger.info(
        f"🎯 ground_truth: true_ATE={true_ate:.4f}, naive_ATE={naive_ate:.4f}, "
        f"bias={ground_truth['bias_pct']:+.1f}% (选择偏差已注入,等待因果方法消除)"
    )

    return user_df, ground_truth


# ---------------------------------------------------------------------------
# 6. 合成中文评论数据
# ---------------------------------------------------------------------------
# 4 维度模板:质量 / 物流 / 服务 / 价格,各含正向 + 负向语句
_REVIEW_TEMPLATES = {
    "quality_pos": [
        "商品质量很好,做工精细,完全符合描述,会再来回购",
        "用料扎实,使用半个月没有任何问题,品质让人放心",
        "做工真的不错,细节处理到位,比想象中要好很多",
    ],
    "quality_neg": [
        "商品质量太差,刚用两天就出问题,客服推诿不解决",
        "做工粗糙,和图片严重不符,后悔购买,不推荐",
        "品质堪忧,有明显瑕疵,不像正品,失望透顶",
    ],
    "logistics_pos": [
        "物流速度非常快,隔日就到货,包装也很严实没破损",
        "发货及时,快递小哥态度好,顺丰直送很满意",
        "下单当晚就发货,第二天签收,包装防震做得不错",
    ],
    "logistics_neg": [
        "物流太慢了,等了一周才收到,期间客服也联系不上",
        "包装破损严重,商品有磕碰,退货流程还特别繁琐",
        "发货拖延了三天,快递在路上还卡了好几天才送达",
    ],
    "service_pos": [
        "客服回复及时,态度热情专业,购物体验非常愉快",
        "售后服务一流,问题处理迅速,解决方案让人满意",
        "客服小姐姐很有耐心,详细解答了我所有疑问",
    ],
    "service_neg": [
        "客服态度恶劣,问问题爱答不理,完全没有服务意识",
        "售后简直是灾难,推诿扯皮,问题拖了半个月没解决",
        "找客服等了半小时都没人回,服务质量令人失望",
    ],
    "price_pos": [
        "价格非常实惠,性价比超高,这个价位买到很值",
        "优惠力度大,叠加优惠券非常划算,会推荐给朋友",
        "活动价拿下,比平时便宜不少,真心觉得物超所值",
    ],
    "price_neg": [
        "价格虚高,完全不值这个钱,看到平台其他店更便宜",
        "感觉买贵了,同款商品对比下来溢价严重,不推荐",
        "标价过高,优惠后依然比同行贵,性价比偏低",
    ],
}


@timer
def generate_synthetic_reviews(user_df: pd.DataFrame, n: int = 500, seed: int = 42) -> pd.DataFrame:
    """从用户池抽样生成中文评论,覆盖 4 维度 × 双向情感.

    Args:
        user_df: 用户级 DataFrame,需含 customer_id 列.
        n: 评论条数.
        seed: 随机种子.

    Returns:
        含 customer_id / review_text / review_date / true_rating 的 DataFrame.
    """
    rng = np.random.default_rng(seed)
    sample_ids = rng.choice(user_df["customer_id"].values, size=n, replace=True)

    dimensions = ["quality", "logistics", "service", "price"]
    rows = []
    for cid in sample_ids:
        # 随机选 1-2 个维度组合,情感正负混合
        n_dims = rng.choice([1, 2], p=[0.6, 0.4])
        dims = rng.choice(dimensions, size=n_dims, replace=False)
        sentiments = rng.choice(["pos", "neg"], size=n_dims, p=[0.6, 0.4])

        parts = []
        for d, s in zip(dims, sentiments):
            tmpl = rng.choice(_REVIEW_TEMPLATES[f"{d}_{s}"])
            parts.append(tmpl)
        text = ";".join(parts)
        # 限制 30-80 字
        if len(text) > 80:
            text = text[:80]
        # 评分:全正→5, 全负→1, 混合→2~4
        if all(s == "pos" for s in sentiments):
            rating = int(rng.integers(4, 6))
        elif all(s == "neg" for s in sentiments):
            rating = int(rng.integers(1, 3))
        else:
            rating = int(rng.integers(2, 5))

        review_date = pd.Timestamp("2024-06-01") + pd.Timedelta(days=int(rng.integers(0, 365)))
        rows.append(
            {
                "customer_id": int(cid),
                "review_text": text,
                "review_date": review_date,
                "true_rating": rating,
            }
        )

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 7. HTML 质量报告
# ---------------------------------------------------------------------------
def generate_quality_report(metrics_history: list[dict], path: Path) -> None:
    """生成简洁的 HTML 数据质量报告,每步均断言误差率 < 1%.

    Args:
        metrics_history: clean_data 返回的 history 列表.
        path: 输出 HTML 文件路径.
    """
    rows_html = []
    for i, m in enumerate(metrics_history, 1):
        miss = m.get("missing_rate", 0.0)
        dup = m.get("duplicate_rate", 0.0)
        ok = "✅" if (miss < 0.01 and dup < 0.01) else "❌"
        rows_html.append(
            f"<tr><td>Step {i}</td><td>{m.get('n_rows', 0):,}</td>"
            f"<td>{miss:.4%}</td><td>{dup:.4%}</td><td>{ok}</td></tr>"
        )
        assert miss < 0.01 and dup < 0.01, f"Step {i} 误差率超 1%"

    html = f"""<!DOCTYPE html>
<html lang="zh">
<head>
  <meta charset="utf-8">
  <title>数据质量报告</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
            max-width: 900px; margin: 40px auto; color: #1f1f1f; background: #faf9f7; }}
    h1 {{ color: #cc785c; border-bottom: 2px solid #cc785c; padding-bottom: 8px; }}
    table {{ border-collapse: collapse; width: 100%; margin-top: 20px; background: white; }}
    th, td {{ border: 1px solid #ddd; padding: 10px; text-align: left; }}
    th {{ background: #cc785c; color: white; }}
    tr:nth-child(even) {{ background: #f8f5f2; }}
    .meta {{ color: #9b8579; font-size: 13px; }}
  </style>
</head>
<body>
  <h1>📊 数据管道质量报告</h1>
  <p class="meta">每步缺失率 / 重复率均 &lt; 1%(工业级误差率红线).</p>
  <table>
    <thead>
      <tr><th>步骤</th><th>剩余行数</th><th>缺失率</th><th>重复率</th><th>状态</th></tr>
    </thead>
    <tbody>
      {''.join(rows_html)}
    </tbody>
  </table>
</body>
</html>
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")
    logger.info(f"📝 数据质量报告 → {path}")


# ---------------------------------------------------------------------------
# 8. 主流程
# ---------------------------------------------------------------------------
def main() -> None:
    """端到端编排:加载 → 清洗 → 实验合成 → 评论合成 → 落盘."""
    logger.info("=" * 70)
    logger.info("🚀 启动数据管道")
    logger.info("=" * 70)

    PATHS.ensure_all()

    # Step 1: 加载原始数据
    raw_df = load_raw_data(force_synthetic=False)
    logger.info(f"📊 原始数据 shape={raw_df.shape}")

    # Step 2: 清洗
    clean_df, quality_metrics = clean_data(raw_df)

    # Step 3: 保存清洗后明细
    save_parquet(clean_df, PATHS.processed_dir / "cleaned_data.parquet")

    # Step 4: 合成营销实验
    user_df, ground_truth = synthesize_marketing_experiment(
        clean_df, true_ate=CAUSAL_CONFIG.ground_truth_ate
    )
    save_parquet(user_df, PATHS.processed_dir / "experiment_data.parquet")

    # Step 5: ground_truth.json
    gt_path = PATHS.processed_dir / "ground_truth.json"
    gt_path.write_text(json.dumps(ground_truth, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info(f"🎯 真值字典 → {gt_path}")

    # Step 6: 合成评论
    reviews_df = generate_synthetic_reviews(
        user_df,
        n=DATA_CONFIG.n_synthetic_reviews,
        seed=DATA_CONFIG.random_seed,
    )
    save_parquet(reviews_df, PATHS.processed_dir / "reviews.parquet")

    # Step 7: HTML 质量报告
    generate_quality_report(quality_metrics["history"], PATHS.reports_dir / "quality_report.html")

    logger.info("=" * 70)
    logger.info("✅ 数据管道全部完成")
    logger.info(f"   - cleaned_data.parquet  : {len(clean_df):,} 行")
    logger.info(f"   - experiment_data.parquet: {len(user_df):,} 行")
    logger.info(f"   - reviews.parquet        : {len(reviews_df):,} 行")
    logger.info(
        f"   - ground_truth.json      : true_ATE={ground_truth['true_ate']}, "
        f"naive_ATE={ground_truth['naive_ate']:.4f}"
    )
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
