"""A/B 测试模块单测:样本量计算 + CUPED 方差缩减."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tests.conftest import load_module

ab_design = load_module("02_ab_test_design")
ab_analysis = load_module("03_ab_test_analysis")


# ---------------------------------------------------------------------------
# 样本量计算
# ---------------------------------------------------------------------------
class TestSampleSize:
    def test_returns_positive_int(self):
        n = ab_design.sample_size_for_proportions(0.15, 0.05, 0.05, 0.80)
        assert isinstance(n, int)
        assert n > 0

    def test_smaller_mde_needs_more_samples(self):
        """MDE 越小,所需样本量越大(单调性)."""
        n_big = ab_design.sample_size_for_proportions(0.15, 0.10, 0.05, 0.80)
        n_small = ab_design.sample_size_for_proportions(0.15, 0.02, 0.05, 0.80)
        assert n_small > n_big

    def test_higher_power_needs_more_samples(self):
        n_low = ab_design.sample_size_for_proportions(0.15, 0.05, 0.05, 0.80)
        n_high = ab_design.sample_size_for_proportions(0.15, 0.05, 0.05, 0.95)
        assert n_high > n_low

    def test_means_sample_size_monotone_in_sigma(self):
        n_small = ab_design.sample_size_for_means(10.0, 5.0, 0.05, 0.80)
        n_large = ab_design.sample_size_for_means(40.0, 5.0, 0.05, 0.80)
        assert n_large > n_small

    def test_mde_sample_size_roundtrip(self):
        """样本量 → MDE → 样本量 应大致自洽(方向一致)."""
        n = ab_design.sample_size_for_proportions(0.15, 0.05, 0.05, 0.80)
        mde = ab_design.mde_from_sample_size(n, 0.15, 0.05, 0.80)
        assert mde > 0
        # 反推的 MDE 应接近原始 0.05(允许公式近似带来的偏差)
        assert mde == pytest.approx(0.05, rel=0.5)


# ---------------------------------------------------------------------------
# CUPED 方差缩减
# ---------------------------------------------------------------------------
class TestCUPED:
    @pytest.fixture
    def df(self) -> pd.DataFrame:
        rng = np.random.default_rng(0)
        n = 4000
        pre = rng.normal(100, 20, n)
        t = rng.binomial(1, 0.5, n)
        # post 与 pre 强相关 → CUPED 应显著降方差
        post = 0.8 * pre + 5 * t + rng.normal(0, 10, n)
        return pd.DataFrame({"pre_gmv": pre, "post_gmv": post, "treatment": t})

    def test_variance_reduction_positive(self, df):
        _, m = ab_analysis.cuped_adjust(df, "post_gmv", "pre_gmv", "treatment")
        assert 0.0 < m["variance_reduction"] < 1.0

    def test_cuped_preserves_mean_diff_sign(self, df):
        _, m = ab_analysis.cuped_adjust(df, "post_gmv", "pre_gmv", "treatment")
        # CUPED 是无偏调整:处置效应方向(符号)不应改变
        assert np.sign(m["raw_mean_diff"]) == np.sign(m["cuped_mean_diff"])

    def test_cuped_column_added(self, df):
        out, _ = ab_analysis.cuped_adjust(df, "post_gmv", "pre_gmv", "treatment")
        assert "outcome_cuped" in out.columns
        assert len(out) == len(df)

    def test_strong_correlation_yields_large_reduction(self, df):
        """pre/post 相关性强时方差缩减应较大(>20%)."""
        _, m = ab_analysis.cuped_adjust(df, "post_gmv", "pre_gmv", "treatment")
        assert m["variance_reduction"] > 0.2
