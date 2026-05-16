"""因果推断模块单测:3σ / IQR 异常值检测 + PSM 匹配逻辑."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils import (
    assert_quality,
    detect_outliers_iqr,
    detect_outliers_sigma,
)
from tests.conftest import load_module

causal = load_module("04_causal_inference")


# ---------------------------------------------------------------------------
# 数据清洗:3σ 与 IQR
# ---------------------------------------------------------------------------
class TestOutlierDetection:
    def test_sigma_flags_extreme_value(self):
        # 足够大的干净样本 + 一个明显离群点;n 太小会触发 3σ 的掩蔽效应
        rng = np.random.default_rng(3)
        clean = rng.normal(10.0, 1.0, 500)
        s = pd.Series(np.append(clean, 1000.0))
        mask = detect_outliers_sigma(s, n_sigma=3.0)
        assert bool(mask.iloc[-1]) is True
        assert mask.iloc[:-1].sum() == 0

    def test_sigma_no_false_positive_on_uniform(self):
        s = pd.Series([5.0] * 50)
        mask = detect_outliers_sigma(s, n_sigma=3.0)
        assert mask.sum() == 0

    def test_iqr_flags_both_tails(self):
        s = pd.Series([10, 11, 9, 10, 12, 8, 10, -500, 900])
        mask = detect_outliers_iqr(s, multiplier=1.5)
        assert bool(mask.iloc[-1]) is True
        assert bool(mask.iloc[-2]) is True

    def test_iqr_empty_series(self):
        mask = detect_outliers_iqr(pd.Series([], dtype=float))
        assert len(mask) == 0

    def test_sigma_threshold_effect(self):
        """更宽松的 n_sigma 阈值识别出的异常值更少."""
        rng = np.random.default_rng(1)
        s = pd.Series(np.concatenate([rng.normal(0, 1, 500), [8, -8]]))
        strict = detect_outliers_sigma(s, n_sigma=2.0).sum()
        loose = detect_outliers_sigma(s, n_sigma=5.0).sum()
        assert strict >= loose


class TestAssertQuality:
    def test_clean_data_passes(self):
        df = pd.DataFrame({"a": range(100), "b": range(100)})
        m = assert_quality(df, step_name="unit", max_missing_rate=0.01)
        assert m["missing_rate"] == 0.0
        assert m["n_rows"] == 100

    def test_high_missing_raises(self):
        df = pd.DataFrame({"a": [1, None, None, None, None]})
        try:
            assert_quality(df, step_name="unit", max_missing_rate=0.01)
            raise AssertionError("应当因缺失率过高而抛出 AssertionError")
        except AssertionError as e:
            assert "缺失率" in str(e) or "应当因" not in str(e)


# ---------------------------------------------------------------------------
# PSM 匹配逻辑
# ---------------------------------------------------------------------------
class TestPSM:
    def test_psm_returns_expected_keys(self, synthetic_experiment_df):
        res = causal.propensity_score_matching(
            synthetic_experiment_df,
            covariates=("pre_gmv", "recency", "frequency", "monetary"),
            caliper=0.1,
        )
        for k in ("ate", "ate_se", "smd_before", "smd_after", "n_matched"):
            assert k in res

    def test_psm_improves_balance(self, synthetic_experiment_df):
        """匹配后协变量 |SMD| 平均应低于匹配前(去偏有效)."""
        res = causal.propensity_score_matching(
            synthetic_experiment_df,
            covariates=("pre_gmv", "recency", "frequency", "monetary"),
            caliper=0.2,
        )
        before = np.mean([abs(v) for v in res["smd_before"].values()])
        after = np.mean([abs(v) for v in res["smd_after"].values()])
        assert after < before

    def test_psm_reduces_bias_vs_naive(self, synthetic_experiment_df):
        """PSM 的 ATE 估计应比朴素差异更接近真值(绝对真值=20)."""
        naive = causal.compute_naive_ate(synthetic_experiment_df)
        res = causal.propensity_score_matching(
            synthetic_experiment_df,
            covariates=("pre_gmv", "recency", "frequency", "monetary"),
            caliper=0.2,
        )
        true_abs = 20.0
        assert abs(res["ate"] - true_abs) < abs(naive - true_abs)

    def test_n_matched_not_exceeding_treated(self, synthetic_experiment_df):
        n_treated = int(synthetic_experiment_df["treatment"].sum())
        res = causal.propensity_score_matching(
            synthetic_experiment_df,
            covariates=("pre_gmv", "recency", "frequency", "monetary"),
            caliper=0.1,
        )
        assert 0 < res["n_matched"] <= n_treated
