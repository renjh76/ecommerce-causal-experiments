"""通用工具函数集合.

包含:
- 日志器配置(基于 loguru)
- 函数耗时装饰器
- DataFrame 内存占用与摘要打印
- 3σ / IQR 异常值检测(数据预处理基础设施)
- I/O 辅助(parquet 安全读写)
"""

from __future__ import annotations

import functools
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from loguru import logger as _loguru_logger

from src.config import LOG_LEVEL


# ---------------------------------------------------------------------------
# 日志配置
# ---------------------------------------------------------------------------
def setup_logger(name: str = "ecommerce") -> Any:
    """返回项目标准 logger.

    Args:
        name: logger 名称(目前 loguru 用于全局,此参数仅作语义占位).

    Returns:
        loguru.Logger 实例.
    """
    _loguru_logger.remove()
    _loguru_logger.add(
        sys.stderr,
        level=LOG_LEVEL,
        format=(
            "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
            "<level>{level: <8}</level> | "
            f"<cyan>{name}</cyan> | "
            "<level>{message}</level>"
        ),
        colorize=True,
    )
    return _loguru_logger


logger = setup_logger()


# ---------------------------------------------------------------------------
# 耗时装饰器
# ---------------------------------------------------------------------------
def timer(func: Callable) -> Callable:
    """函数耗时与返回 DataFrame 形状的统一装饰器.

    Example:
        >>> @timer
        ... def load(): return pd.DataFrame({"a": [1, 2]})
    """

    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        t0 = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - t0

        shape_info = ""
        if isinstance(result, pd.DataFrame):
            shape_info = f" | shape={result.shape}"
        elif isinstance(result, tuple) and result and isinstance(result[0], pd.DataFrame):
            shape_info = f" | first_shape={result[0].shape}"

        logger.info(f"⏱️  {func.__name__} 耗时 {elapsed:.2f}s{shape_info}")
        return result

    return wrapper


# ---------------------------------------------------------------------------
# 异常值检测(数据预处理基础设施 —— 工业界标准方法)
# ---------------------------------------------------------------------------
def detect_outliers_sigma(series: pd.Series, n_sigma: float = 3.0) -> pd.Series:
    """3σ 准则异常值检测.

    在正态分布假设下,|x - μ| > nσ 的样本被视为异常值。

    Args:
        series: 数值型 Series.
        n_sigma: 标准差倍数,默认 3.0.

    Returns:
        与输入等长的布尔 Series,True 表示异常.
    """
    if series.empty:
        return pd.Series([], dtype=bool)
    mu = series.mean()
    sigma = series.std(ddof=0)
    if sigma == 0 or np.isnan(sigma):
        return pd.Series([False] * len(series), index=series.index)
    return (series - mu).abs() > n_sigma * sigma


def detect_outliers_iqr(series: pd.Series, multiplier: float = 1.5) -> pd.Series:
    """IQR(四分位距)异常值检测.

    定义:[Q1 - k·IQR, Q3 + k·IQR] 之外的样本为异常.
    相比 3σ,IQR 对偏态分布更稳健。

    Args:
        series: 数值型 Series.
        multiplier: IQR 倍数,默认 1.5(箱线图离群标准).

    Returns:
        与输入等长的布尔 Series,True 表示异常.
    """
    if series.empty:
        return pd.Series([], dtype=bool)
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - multiplier * iqr
    upper = q3 + multiplier * iqr
    return (series < lower) | (series > upper)


def detect_outliers_combined(
    series: pd.Series, n_sigma: float = 3.0, iqr_mult: float = 1.5
) -> pd.Series:
    """双重检测:3σ 与 IQR 取并集,提供更激进的异常值标记."""
    return detect_outliers_sigma(series, n_sigma) | detect_outliers_iqr(series, iqr_mult)


# ---------------------------------------------------------------------------
# 数据质量监控
# ---------------------------------------------------------------------------
def assert_quality(
    df: pd.DataFrame,
    *,
    step_name: str,
    max_missing_rate: float = 0.01,
    max_duplicate_rate: float = 0.01,
) -> dict[str, float]:
    """断言数据质量满足误差率 < 1% 的要求,并返回指标字典.

    Args:
        df: 待检查的 DataFrame.
        step_name: 当前步骤名,用于日志.
        max_missing_rate: 允许的缺失率上限.
        max_duplicate_rate: 允许的重复率上限.

    Returns:
        包含 missing_rate / duplicate_rate / n_rows 的字典.

    Raises:
        AssertionError: 任一指标超过阈值时抛出.
    """
    n_rows = len(df)
    if n_rows == 0:
        logger.warning(f"[{step_name}] 数据为空,跳过质量检查")
        return {"missing_rate": 0.0, "duplicate_rate": 0.0, "n_rows": 0}

    missing_rate = float(df.isna().sum().sum()) / (n_rows * df.shape[1])
    duplicate_rate = float(df.duplicated().sum()) / n_rows

    logger.info(
        f"[{step_name}] rows={n_rows:,} missing={missing_rate:.4%} "
        f"duplicate={duplicate_rate:.4%}"
    )

    assert (
        missing_rate <= max_missing_rate
    ), f"[{step_name}] 缺失率 {missing_rate:.4%} 超过阈值 {max_missing_rate:.4%}"
    assert (
        duplicate_rate <= max_duplicate_rate
    ), f"[{step_name}] 重复率 {duplicate_rate:.4%} 超过阈值 {max_duplicate_rate:.4%}"

    return {
        "missing_rate": missing_rate,
        "duplicate_rate": duplicate_rate,
        "n_rows": n_rows,
    }


# ---------------------------------------------------------------------------
# Parquet I/O
# ---------------------------------------------------------------------------
def save_parquet(df: pd.DataFrame, path: Path, **kwargs: Any) -> None:
    """安全写入 parquet,父目录不存在时自动创建."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False, **kwargs)
    logger.info(f"💾 保存 {path.name}  ({len(df):,} 行, {df.shape[1]} 列)")


def load_parquet(path: Path) -> pd.DataFrame:
    """从 parquet 读取并打印形状."""
    df = pd.read_parquet(path)
    logger.info(f"📂 读取 {Path(path).name}  ({len(df):,} 行, {df.shape[1]} 列)")
    return df


# ---------------------------------------------------------------------------
# 可视化通用风格
# ---------------------------------------------------------------------------
ANTHROPIC_COLORS = {
    "primary": "#cc785c",
    "secondary": "#1f1f1f",
    "accent": "#d4a27f",
    "muted": "#9b8579",
    "background": "#faf9f7",
}


def _resolve_cjk_font() -> str | None:
    """探测系统可用的中文字体,供 matplotlib 渲染中文标签.

    Returns:
        可用字体名;若系统无 CJK 字体则返回 None(图表标签建议用英文).
    """
    import matplotlib.font_manager as fm

    candidates = [
        "Noto Sans CJK SC",
        "Noto Sans CJK JP",
        "WenQuanYi Zen Hei",
        "WenQuanYi Micro Hei",
        "Microsoft YaHei",
        "SimHei",
        "PingFang SC",
        "Source Han Sans SC",
    ]
    available = {f.name for f in fm.fontManager.ttflist}
    for name in candidates:
        if name in available:
            return name
    return None


def apply_plot_style() -> None:
    """统一 matplotlib 风格,使用 Anthropic 品牌色调色板.

    自动探测中文字体;若不可用则回退到 DejaVu Sans(此时建议图表标签使用英文,
    项目内置图表标签已统一英文以保证跨环境一致渲染)。
    """
    import matplotlib.pyplot as plt

    cjk_font = _resolve_cjk_font()
    font_family = [cjk_font] if cjk_font else []
    font_family += ["DejaVu Sans", "sans-serif"]

    plt.rcParams.update(
        {
            "figure.figsize": (10, 6),
            "figure.dpi": 100,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "font.sans-serif": font_family,
            "axes.unicode_minus": False,
        }
    )


__all__ = [
    "logger",
    "setup_logger",
    "timer",
    "detect_outliers_sigma",
    "detect_outliers_iqr",
    "detect_outliers_combined",
    "assert_quality",
    "save_parquet",
    "load_parquet",
    "apply_plot_style",
    "ANTHROPIC_COLORS",
]
