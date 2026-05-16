"""项目全局配置中心.

集中管理所有可调参数与路径,避免在脚本中硬编码常量散落。
所有脚本均从此处导入配置,任何调参只需修改本文件。

Examples:
    >>> from src.config import PATHS, AB_CONFIG
    >>> PATHS.processed_dir
    PosixPath('.../data/processed')
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# 加载 .env(若存在),允许通过环境变量覆盖默认值
# ---------------------------------------------------------------------------
load_dotenv()


# ---------------------------------------------------------------------------
# 路径配置
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Paths:
    """统一管理项目路径,使用 pathlib.Path 跨平台兼容."""

    root: Path = field(default_factory=lambda: Path(__file__).resolve().parent.parent)

    @property
    def data_dir(self) -> Path:
        return self.root / "data"

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def figures_dir(self) -> Path:
        return self.root / "figures"

    @property
    def prompts_dir(self) -> Path:
        return self.root / "prompts"

    @property
    def reports_dir(self) -> Path:
        return self.root / "reports"

    def ensure_all(self) -> None:
        """确保所有输出目录存在(项目首次运行时调用)."""
        for p in (self.raw_dir, self.processed_dir, self.figures_dir, self.reports_dir):
            p.mkdir(parents=True, exist_ok=True)


PATHS = Paths()


# ---------------------------------------------------------------------------
# 数据配置
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DataConfig:
    """数据获取与清洗参数."""

    # Kaggle 数据集 slug(owner/name 形式)
    kaggle_dataset: str = os.getenv("KAGGLE_DATASET", "mashlyn/online-retail-ii-uci")
    kaggle_fallback: str = os.getenv("KAGGLE_DATASET_FALLBACK", "carrie1/ecommerce-data")

    # 清洗阈值
    sigma_threshold: float = 3.0  # 3σ 离群值阈值
    iqr_multiplier: float = 1.5  # IQR 离群值倍数
    max_error_rate: float = 0.01  # 各步骤误差率上限 1%

    # 合成实验参数
    n_synthetic_users: int = 5000
    n_synthetic_reviews: int = 500
    random_seed: int = int(os.getenv("RANDOM_SEED", "42"))


DATA_CONFIG = DataConfig()


# ---------------------------------------------------------------------------
# A/B 测试配置
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ABConfig:
    """A/B 测试设计与分析参数."""

    alpha: float = 0.05  # 显著性水平
    power: float = 0.80  # 统计功效(1-β)
    mde: float = 0.05  # 最小可检测效应 (Minimum Detectable Effect)
    baseline_conversion: float = 0.15  # 基线转化率(用于功效分析)

    # CUPED 配置
    cuped_covariate: str = "pre_gmv"  # 事前协变量名

    # 贝叶斯 A/B
    bayes_prior_alpha: float = 1.0  # Beta 先验 α
    bayes_prior_beta: float = 1.0  # Beta 先验 β
    bayes_n_samples: int = 20_000  # 蒙特卡洛采样数

    # 序贯检验
    sequential_looks: int = 5  # 中途窥视次数


AB_CONFIG = ABConfig()


# ---------------------------------------------------------------------------
# 因果推断配置
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CausalConfig:
    """因果推断方法参数."""

    # 真实 ATE(用于合成数据验证模型)
    ground_truth_ate: float = float(os.getenv("GROUND_TRUTH_ATE", "0.12"))

    # 倾向得分匹配(PSM)
    psm_caliper: float = 0.05  # 卡钳:propensity score 差距上限
    psm_match_ratio: int = 1  # 1:N 匹配

    # 双重稳健估计
    dr_n_folds: int = 5  # 交叉拟合折数

    # 协变量列表(供 PSM / DR / DID 共用)
    covariates: tuple[str, ...] = (
        "pre_gmv",
        "recency",
        "frequency",
        "monetary",
        "is_weekend_buyer",
    )


CAUSAL_CONFIG = CausalConfig()


# ---------------------------------------------------------------------------
# Uplift Modeling 配置
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class UpliftConfig:
    """增益建模参数."""

    test_size: float = 0.30
    n_estimators: int = 200
    max_depth: int = 5
    random_state: int = 42

    # Top-K 营销人群占比
    top_k_ratio: float = 0.30


UPLIFT_CONFIG = UpliftConfig()


# ---------------------------------------------------------------------------
# LLM 配置(Anthropic Claude)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class LLMConfig:
    """Anthropic Claude API 参数."""

    api_key: str = os.getenv("ANTHROPIC_API_KEY", "")
    model: str = os.getenv("LLM_MODEL", "claude-sonnet-4-7")
    max_tokens: int = int(os.getenv("LLM_MAX_TOKENS", "4096"))

    # 不同任务的温度策略
    temperature_analysis: float = 0.0  # 评论归因 / 洞察生成 —— 确定性输出
    temperature_creative: float = 0.7  # 用户画像撰写 —— 适度创造性

    # 重试与超时
    max_retries: int = 3
    timeout_seconds: int = 60

    # 成本监控(claude-sonnet-4-7 参考价格,USD per 1M tokens)
    input_price_per_mtok: float = 3.0
    output_price_per_mtok: float = 15.0

    @property
    def is_configured(self) -> bool:
        """是否已配置 API key."""
        return bool(self.api_key) and self.api_key.startswith("sk-ant-")


LLM_CONFIG = LLMConfig()


# ---------------------------------------------------------------------------
# 日志配置
# ---------------------------------------------------------------------------
LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")


# ---------------------------------------------------------------------------
# 工具:暴露给外部的精简 API
# ---------------------------------------------------------------------------
__all__ = [
    "PATHS",
    "DATA_CONFIG",
    "AB_CONFIG",
    "CAUSAL_CONFIG",
    "UPLIFT_CONFIG",
    "LLM_CONFIG",
    "LOG_LEVEL",
]
