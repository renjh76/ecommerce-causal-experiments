"""Streamlit 交互看板 —— 电商因果实验平台.

5 个标签页:
  1. 实验设计沙盒    —— 输入 MDE/α/power 实时算样本量
  2. A/B 实验结果    —— frequentist vs Bayesian + CUPED 方差缩减
  3. 因果推断对比    —— 4 种方法 ATE 对比 + 协变量平衡
  4. Uplift 名单     —— 预算上限 → 应营销用户排序名单
  5. LLM 智能助手    —— 业务问题 → LLM 分析结论

UI 采用 Anthropic 品牌色(#cc785c)。

运行:streamlit run app/app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy import stats

# 让 app/ 能 import 到 src 包
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PROCESSED = ROOT / "data" / "processed"
FIGURES = ROOT / "figures"
PRIMARY = "#cc785c"

st.set_page_config(
    page_title="电商因果实验平台",
    page_icon="🧪",
    layout="wide",
)

# ---------------------------------------------------------------------------
# 全局样式(Anthropic 品牌色)
# ---------------------------------------------------------------------------
st.markdown(
    f"""
    <style>
      .stTabs [aria-selected="true"] {{ color: {PRIMARY}; }}
      h1, h2, h3 {{ color: {PRIMARY}; }}
      .stMetric {{ background: #faf9f7; border-radius: 8px; padding: 8px; }}
      div.stButton > button {{ background: {PRIMARY}; color: white; border: none; }}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def _read_json(name: str) -> dict | None:
    """缓存读取 processed/ 下的 JSON."""
    p = PROCESSED / name
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


@st.cache_data(show_spinner=False)
def _read_parquet(name: str) -> pd.DataFrame | None:
    """缓存读取 processed/ 下的 parquet."""
    p = PROCESSED / name
    if not p.exists():
        return None
    try:
        return pd.read_parquet(p)
    except (OSError, ValueError):
        return None


def sample_size_two_proportions(baseline: float, mde: float, alpha: float, power: float) -> int:
    """两比例 z 检验单臂样本量(与 src/02 公式一致,内联以避免数字开头模块名导入问题).

    Args:
        baseline: 基线转化率.
        mde: 最小可检测的绝对提升.
        alpha: 显著性水平(双侧).
        power: 统计功效.

    Returns:
        每组所需样本量.
    """
    p1 = baseline
    p2 = baseline + mde
    z_alpha = stats.norm.ppf(1 - alpha / 2)
    z_beta = stats.norm.ppf(power)
    p_bar = (p1 + p2) / 2
    num = (
        z_alpha * np.sqrt(2 * p_bar * (1 - p_bar)) + z_beta * np.sqrt(p1 * (1 - p1) + p2 * (1 - p2))
    ) ** 2
    return int(np.ceil(num / (mde**2)))


# ---------------------------------------------------------------------------
# 侧边栏
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("🧪 项目导航")
    st.markdown("**电商因果实验平台**\n\n" "因果推断 · A/B 测试 · Uplift · LLM 用研\n\n" "---")
    gt = _read_json("ground_truth.json")
    if gt:
        st.metric("真实 ATE(相对)", f"{gt.get('true_ate', 0.12):.0%}")
        st.metric("朴素估计偏差", f"{gt.get('bias_pct', float('nan')):.0f}%")
    else:
        st.info("尚未生成数据,请先运行 `python main.py`")
    if st.button("🔄 清空缓存并刷新"):
        st.cache_data.clear()
        st.rerun()
    st.caption("MIT License · ecommerce-causal-experiments")

st.title("电商因果实验与营销优化平台")
st.caption("从数据 → A/B → 因果 → Uplift → LLM 洞察的全链路决策系统")

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "1 · 实验设计沙盒",
        "2 · A/B 实验结果",
        "3 · 因果推断对比",
        "4 · Uplift 名单",
        "5 · LLM 智能助手",
    ]
)

# ---------------------------------------------------------------------------
# Tab 1:实验设计沙盒
# ---------------------------------------------------------------------------
with tab1:
    st.subheader("实验设计沙盒 —— 样本量实时测算")
    c1, c2 = st.columns([1, 1.4])
    with c1:
        baseline = st.slider("基线转化率", 0.01, 0.50, 0.15, 0.01)
        mde = st.slider("最小可检测效应 MDE(绝对)", 0.005, 0.10, 0.02, 0.005)
        alpha = st.slider("显著性水平 α", 0.01, 0.10, 0.05, 0.01)
        power = st.slider("统计功效 power", 0.70, 0.95, 0.80, 0.05)
        daily_traffic = st.number_input("每日可分流用户数", 100, 1_000_000, 5000, 100)

    n_per_arm = sample_size_two_proportions(baseline, mde, alpha, power)
    total_n = n_per_arm * 2
    days = int(np.ceil(total_n / max(daily_traffic, 1)))

    with c2:
        m1, m2, m3 = st.columns(3)
        m1.metric("每组样本量", f"{n_per_arm:,}")
        m2.metric("总样本量", f"{total_n:,}")
        m3.metric("预计实验时长", f"{days} 天")

        # MDE 敏感性曲线
        mde_grid = np.linspace(0.005, 0.10, 30)
        n_grid = [sample_size_two_proportions(baseline, m, alpha, power) for m in mde_grid]
        fig = px.line(
            x=mde_grid,
            y=n_grid,
            labels={"x": "MDE(绝对)", "y": "每组样本量"},
            title="样本量 vs MDE 敏感性",
        )
        fig.update_traces(line_color=PRIMARY)
        fig.add_vline(x=mde, line_dash="dash", line_color="gray")
        st.plotly_chart(fig, use_container_width=True)
    st.info("💡 MDE 越小,所需样本量按平方反比急剧上升;实验设计需在灵敏度与成本间权衡。")

# ---------------------------------------------------------------------------
# Tab 2:A/B 实验结果
# ---------------------------------------------------------------------------
with tab2:
    st.subheader("A/B 实验结果 —— Frequentist vs Bayesian")
    ab = _read_json("ab_results.json")
    if not ab:
        st.warning("未找到 `ab_results.json`,请先运行 `python src/03_ab_test_analysis.py`")
    else:
        c1, c2, c3 = st.columns(3)
        freq = ab.get("frequentist", {})
        bayes = ab.get("bayesian", {})
        cuped = ab.get("cuped", {})
        c1.metric("Frequentist p 值", f"{freq.get('p_value', float('nan')):.4f}")
        c2.metric("Bayesian P(T>C)", f"{bayes.get('prob_treatment_better', float('nan')):.2%}")
        c3.metric("CUPED 方差缩减", f"{cuped.get('variance_reduction', 0.0):.1%}")

        st.markdown("#### CUPED 方差缩减效果")
        vr = cuped.get("variance_reduction", 0.0)
        fig = go.Figure(
            go.Bar(
                x=["原始方差", "CUPED 调整后"],
                y=[1.0, max(1.0 - vr, 0.0)],
                marker_color=[PRIMARY, "#d4a27f"],
            )
        )
        fig.update_layout(title="方差(归一化)对比", yaxis_title="相对方差", height=380)
        st.plotly_chart(fig, use_container_width=True)
        st.caption("CUPED 用实验前协变量解释部分结果方差,等效降低样本量需求(工业界主流方法)。")
        with st.expander("查看完整 A/B 结果 JSON"):
            st.json(ab)

# ---------------------------------------------------------------------------
# Tab 3:因果推断对比
# ---------------------------------------------------------------------------
with tab3:
    st.subheader("因果推断方法对比 —— 谁能消除选择偏差?")
    causal = _read_parquet("causal_results.parquet")
    gt = _read_json("ground_truth.json") or {}
    if causal is None:
        st.warning("未找到 `causal_results.parquet`,请先运行 `python src/04_causal_inference.py`")
    else:
        truth_rel = gt.get("true_ate", 0.12)
        ycol = "ate_relative" if "ate_relative" in causal.columns else "ate_estimate"
        fig = px.bar(
            causal,
            x="method",
            y=ycol,
            title="各方法 ATE 估计(相对口径)对比",
            labels={ycol: "相对 ATE", "method": "方法"},
            color="method",
            color_discrete_sequence=px.colors.sequential.Oranges,
        )
        fig.add_hline(
            y=truth_rel,
            line_dash="dash",
            line_color="red",
            annotation_text=f"Ground Truth = {truth_rel:.0%}",
        )
        st.plotly_chart(fig, use_container_width=True)

        st.dataframe(causal, use_container_width=True)
        smd_png = FIGURES / "psm_smd_balance.png"
        if smd_png.exists():
            st.markdown("#### PSM 协变量平衡诊断(匹配前后 |SMD|)")
            st.image(str(smd_png), use_container_width=True)
        st.info(
            "朴素估计被选择偏差严重高估;DID / 双重稳健等方法在调整可观测混杂后"
            "回归真实效应附近,体现因果方法相对相关性分析的核心价值。"
        )

# ---------------------------------------------------------------------------
# Tab 4:Uplift 名单
# ---------------------------------------------------------------------------
with tab4:
    st.subheader("Uplift 营销名单 —— 预算约束下该营销谁?")
    top = _read_parquet("uplift_top_users.parquet")
    ev = _read_parquet("uplift_results.parquet")
    if top is None:
        st.warning("未找到 `uplift_top_users.parquet`,请先运行 `python src/05_uplift_modeling.py`")
    else:
        if ev is not None:
            st.markdown("#### 模型评估(Qini 系数越高越好)")
            st.dataframe(ev, use_container_width=True)

        max_n = len(top)
        budget = st.slider("营销预算可覆盖人数", 10, max_n, min(200, max_n), 10)
        chosen = top.nsmallest(budget, "rank")
        st.metric("建议营销人数", f"{budget:,}", f"覆盖 Top {budget / max_n:.0%}")
        fig = px.histogram(
            top,
            x="predicted_uplift",
            nbins=40,
            title="预测 uplift 分布(全 Top-K 池)",
            color_discrete_sequence=[PRIMARY],
        )
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("#### 应优先营销用户名单")
        st.dataframe(chosen, use_container_width=True, height=360)
        st.download_button(
            "⬇️ 下载营销名单 CSV",
            chosen.to_csv(index=False).encode("utf-8"),
            file_name="marketing_target_list.csv",
            mime="text/csv",
        )

# ---------------------------------------------------------------------------
# Tab 5:LLM 智能助手
# ---------------------------------------------------------------------------
with tab5:
    st.subheader("LLM 智能助手 —— 把统计结果翻译成业务语言")
    llm = _read_json("llm_analysis_results.json")
    if llm and llm.get("insights"):
        st.markdown("#### 已自动生成的洞察")
        for i, ins in enumerate(llm["insights"], 1):
            with st.container(border=True):
                st.markdown(f"**洞察 {i}:{ins.get('insight', '')}**")
                st.caption(f"证据:{ins.get('evidence', '')}")
                st.caption(f"建议:{ins.get('recommendation', '')}")
                st.caption(f"预估影响:{ins.get('estimated_impact', '')}")

    st.markdown("#### 向助手提问")
    q = st.text_input("输入业务问题", "我们应该把优惠券预算投给哪类用户?")
    if st.button("提交问题"):
        try:
            from src.config import LLM_CONFIG  # noqa: PLC0415

            configured = LLM_CONFIG.is_configured
        except Exception:  # noqa: BLE001
            configured = False

        if not configured:
            st.warning("未配置 ANTHROPIC_API_KEY,以下为基于已有结论的本地 mock 回答:")
            st.write(
                "根据 Uplift 模型评估,建议将预算优先投放到预测增益最高的 Top 30% "
                "「营销敏感人群」;对高 RFM 老客边际效应低,可减少投放。因果分析显示"
                "营销真实增量约 12%,而朴素对比会显著高估,务必以去偏后效应为决策依据。"
            )
        else:
            import anthropic  # noqa: PLC0415

            from src.config import LLM_CONFIG  # noqa: PLC0415

            client = anthropic.Anthropic(api_key=LLM_CONFIG.api_key)
            ctx = json.dumps(
                {"ground_truth": gt, "ab": _read_json("ab_results.json")},
                ensure_ascii=False,
            )[:4000]
            with st.spinner("Claude 正在分析 ..."):
                msg = client.messages.create(
                    model=LLM_CONFIG.model,
                    max_tokens=LLM_CONFIG.max_tokens,
                    temperature=0,
                    messages=[
                        {
                            "role": "user",
                            "content": (
                                f"你是电商用研专家。基于以下分析结论用中文回答业务问题。\n"
                                f"结论上下文:{ctx}\n问题:{q}"
                            ),
                        }
                    ],
                )
            st.write(msg.content[0].text)
    st.caption("LLM 不替代统计学家,而是把统计结论翻译成管理层可读的业务语言。")
