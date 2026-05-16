"""Uplift 模块单测:评估指标 (Qini/AUUC) 与 Top-K 选择逻辑."""

from __future__ import annotations

import numpy as np

from tests.conftest import load_module

uplift = load_module("05_uplift_modeling")


# ---------------------------------------------------------------------------
# Qini / Uplift / AUUC 指标
# ---------------------------------------------------------------------------
class TestQiniMetrics:
    def _toy(self):
        """构造完美可分场景:预测 uplift 与真实增益完全一致."""
        rng = np.random.default_rng(7)
        n = 600
        t = rng.binomial(1, 0.5, n)
        # 前一半用户高增益,后一半零增益
        true_gain = np.concatenate([np.ones(n // 2), np.zeros(n - n // 2)])
        y = (true_gain * t + rng.normal(0, 0.05, n)).astype(float)
        pred = true_gain + rng.normal(0, 0.01, n)  # 近乎完美的预测
        return pred, y, t

    def test_qini_curve_shapes(self):
        pred, y, t = self._toy()
        frac, qini = uplift.qini_curve(pred, y, t)
        assert len(frac) == len(qini) == len(y)
        assert frac[0] > 0 and frac[-1] == 1.0
        assert np.all(np.diff(frac) > 0)  # 单调递增

    def test_auuc_returns_float(self):
        pred, y, t = self._toy()
        score = uplift.auuc_score(pred, y, t)
        assert isinstance(score, float)
        assert np.isfinite(score)

    def test_good_model_beats_random(self):
        """好模型的 Qini 系数应高于随机预测."""
        pred, y, t = self._toy()
        rng = np.random.default_rng(0)
        random_pred = rng.normal(0, 1, len(y))
        good = uplift.qini_coefficient(pred, y, t)
        rand = uplift.qini_coefficient(random_pred, y, t)
        assert good > rand

    def test_uplift_curve_length(self):
        pred, y, t = self._toy()
        frac, up = uplift.uplift_curve(pred, y, t)
        assert len(frac) == len(up) == len(y)


# ---------------------------------------------------------------------------
# Top-K 选择
# ---------------------------------------------------------------------------
class TestTopK:
    def test_select_top_k_size(self):
        pred = np.array([0.1, 0.9, 0.5, 0.3, 0.7])
        ids = np.array([10, 11, 12, 13, 14])
        out = uplift.select_top_k_users(pred, ids, k_ratio=0.4)
        assert len(out) == 2  # 5 * 0.4 = 2

    def test_select_top_k_sorted_desc(self):
        pred = np.array([0.1, 0.9, 0.5, 0.3, 0.7])
        ids = np.array([10, 11, 12, 13, 14])
        out = uplift.select_top_k_users(pred, ids, k_ratio=1.0)
        assert list(out["predicted_uplift"]) == sorted(out["predicted_uplift"], reverse=True)
        # 最高 uplift 用户应排第一
        assert out.iloc[0]["customer_id"] == 11
        assert list(out["rank"]) == [1, 2, 3, 4, 5]

    def test_at_least_one_user(self):
        pred = np.array([0.5, 0.2])
        ids = np.array([1, 2])
        out = uplift.select_top_k_users(pred, ids, k_ratio=0.0)
        assert len(out) >= 1


# ---------------------------------------------------------------------------
# 数据切分
# ---------------------------------------------------------------------------
class TestSplit:
    def test_make_uplift_data_keys_and_balance(self, synthetic_experiment_df):
        split = uplift.make_uplift_data(
            synthetic_experiment_df,
            covariates=["pre_gmv", "recency", "frequency", "monetary"],
            outcome_col="post_gmv",
            treatment_col="treatment",
            test_size=0.3,
            seed=42,
        )
        for k in ("X_train", "X_test", "y_train", "y_test", "t_train", "t_test"):
            assert k in split
        n = len(synthetic_experiment_df)
        assert len(split["X_test"]) == int(round(n * 0.3))
        # 分层抽样:训练/测试处置率应接近
        assert abs(split["t_train"].mean() - split["t_test"].mean()) < 0.05
