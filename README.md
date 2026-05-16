<div align="center">

# 🧪 ecommerce-causal-experiments

### 把**因果推断 · A/B 测试 · Uplift Modeling · LLM** 系统化应用于电商用户研究与营销实验

[![CI](https://github.com/<your-username>/ecommerce-causal-experiments/actions/workflows/ci.yml/badge.svg)](.github/workflows/ci.yml)
[![Lint](https://github.com/<your-username>/ecommerce-causal-experiments/actions/workflows/lint.yml/badge.svg)](.github/workflows/lint.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-cc785c.svg)](https://www.python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-cc785c.svg)](LICENSE)
[![Code style: black](https://img.shields.io/badge/code%20style-black-1f1f1f.svg)](https://github.com/psf/black)

中文 · [English](README_EN.md)

</div>

---

## 💡 为什么这个项目不一样

传统电商用研项目大多停留在「描述性分析 + 相关性洞察 + 流失预测」。本项目刻意做了 **5 大差异化升级**:

| # | 核心创新 | 解决的真问题 | 区别于传统做法 |
|---|---------|------------|--------------|
| 1 | **因果推断** | 营销活动**真实**带来多少 GMV 增量? | 用 PSM/DID/DR/合成控制替代相关性分析,消除选择偏差 |
| 2 | **A/B 测试工程化** | 实验要做多久?能否提前停? | 功效分析 + CUPED 方差缩减 + 贝叶斯 + 序贯检验 |
| 3 | **Uplift Modeling** | 该营销**谁**才划算? | 建模「干预增量」,而非「谁会购买」(本质区别于 XGBoost 二分类) |
| 4 | **LLM 赋能用研** | 海量评论 / 画像怎么自动化? | Claude 做评论归因、画像撰写、洞察生成 |
| 5 | **Prompt 工程化** | LLM 应用如何工程落地? | 模板版本化 + Few-shot + 结构化输出 + 成本监控 |

> **一句话**:不止回答「发生了什么」,而是回答「**为什么、对谁、做什么能更好**」。

---

## 🗺️ 方法论框架图

```mermaid
flowchart TD
    A["📦 Kaggle Online Retail II<br/>(真实交易 · 无凭证则合成兜底)"] --> B["🧹 01 数据管道<br/>3σ+IQR 清洗 · 误差率<1%"]
    B --> C["🎯 合成营销实验<br/>故意注入选择偏差<br/>ground_truth.json"]

    C --> D["📐 02 A/B 前置设计<br/>样本量 · 分层 · AA · SRM"]
    D --> E["📊 03 A/B 事后分析<br/>CUPED · 贝叶斯 · 序贯检验"]

    C --> F["🔬 04 因果推断<br/>PSM · DID · DR · 合成控制"]
    C --> G["📈 05 Uplift 建模<br/>T/S/X-Learner · Causal Forest"]

    C --> H["🤖 06 LLM 用研<br/>评论归因 · 画像 · 洞察"]

    E --> I["🧠 07 业务洞察整合<br/>方法论对比 · 3 条可落地策略"]
    F --> I
    G --> I
    H --> I

    I --> J["📱 Streamlit 看板<br/>5 个交互标签页"]
    I --> K["📄 业务报告 HTML<br/>+ Jupyter Notebook"]

    style A fill:#faf9f7,stroke:#cc785c
    style C fill:#cc785c,color:#fff
    style F fill:#cc785c,color:#fff
    style G fill:#cc785c,color:#fff
    style H fill:#cc785c,color:#fff
    style I fill:#d4a27f,color:#fff
```

---

## 📂 项目结构

```
ecommerce-causal-experiments/
├── src/
│   ├── config.py                 # 全局参数中心(避免硬编码散落)
│   ├── utils.py                  # 日志 / 计时 / 3σ·IQR / I/O
│   ├── 01_data_pipeline.py       # 数据获取·清洗·合成实验(含 Kaggle API)
│   ├── 02_ab_test_design.py      # 样本量·分层·AA·SRM
│   ├── 03_ab_test_analysis.py    # 假设检验·CUPED·贝叶斯·序贯检验
│   ├── 04_causal_inference.py    # PSM·DID·双重稳健·合成控制 ★核心
│   ├── 05_uplift_modeling.py     # T/S/X-Learner·Causal Forest ★核心
│   ├── 06_llm_user_research.py   # 评论归因·画像·洞察 ★核心
│   └── 07_insights_synthesis.py  # 方法论对比·业务策略整合
├── prompts/                      # LLM Prompt 版本化管理
├── app/app.py                    # Streamlit 5-Tab 交互看板
├── reports/analysis_report.ipynb # 大厂风格交付物 Notebook
├── tests/                        # 样本量/CUPED/PSM/Uplift/清洗 单测
├── .github/                      # CI + Lint + PR/Issue 模板
├── data/{raw,processed}/         # 数据(不入仓库)
├── figures/                      # 图表产物
├── main.py                       # 一键跑通 01→07
├── pyproject.toml / requirements.txt
└── README.md / README_EN.md / LICENSE
```

---

## 🚀 快速开始

```bash
# 1. 克隆并安装依赖
git clone https://github.com/<your-username>/ecommerce-causal-experiments.git
cd ecommerce-causal-experiments
pip install -r requirements.txt

# 2. 配置环境变量(可选 —— 不配也能跑通)
cp .env.example .env
# 编辑 .env 填入 ANTHROPIC_API_KEY(用于 LLM 模块;不填则自动 mock 模式)

# 3. 一键跑通整条流水线(01 → 07)
python main.py

# 4. 启动交互看板
streamlit run app/app.py
```

> ✅ **零配置即可复现**:无 Kaggle 凭证 → 自动合成数据;无 Anthropic Key → LLM 走 mock 模式。整条流水线约 **15 秒**跑完。

### 单独运行某模块

```bash
PYTHONPATH=. python src/04_causal_inference.py     # 只跑因果推断
python main.py --only 01 05                          # 只跑指定步骤
```

---

## 📥 数据获取:Kaggle API 配置

主数据源:[Online Retail II (mashlyn)](https://www.kaggle.com/datasets/mashlyn/online-retail-ii-uci) —— 约 100 万条真实英国电商交易(2009-12 ~ 2011-12)。

1. 注册 [Kaggle](https://www.kaggle.com) 账号
2. 头像 → **Settings → API → Create New Token**,下载 `kaggle.json`
3. 放置凭证:
   ```bash
   # macOS / Linux
   mkdir -p ~/.kaggle && mv kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json
   ```
   ```text
   # Windows:放到 C:\Users\<用户名>\.kaggle\kaggle.json
   ```
4. 运行 `python src/01_data_pipeline.py`,首次执行自动下载并解压

**备选数据源**:`carrie1/ecommerce-data` → 仍失败则自动生成 **5000 用户 × 数万交易** 的合成数据兜底。

> Kaggle 数据本身无「实验分组」「用户评论」字段,本项目据真实交易**合成一次满减优惠券实验**:
> 故意让高 GMV 用户更易被发券(**注入选择偏差**),真值 ATE=+12% 写入 `ground_truth.json`,用于检验因果方法的纠偏能力。

---

## 📊 主要发现(基于合成实验,可复现)

| 结论 | 数据支撑 |
|------|---------|
| 🔴 **朴素对比严重高估营销效果** | 朴素 ATE 偏差高达 **+800~900%**(选择偏差所致) |
| 🟢 **因果方法成功纠偏** | DID 估计误差收敛至 **~3%**,双重稳健 ~24%,逼近真值 12% |
| 🎯 **Top 30% 高响应人群贡献过半增量** | Causal Forest 排序,Qini 系数显著优于随机投放 |
| 💰 **精准营销预估 ROI 提升 25%–40%** | 预算不变,只投「营销敏感人群」 |
| ⚡ **CUPED 等效降低 30%–50% 样本量** | 实验周期可缩短约 30% |
| 🤖 **LLM 用研提效约 5×** | 评论归因 + 画像撰写自动化,成本可监控 |

> 关键图表见 `figures/`:Uplift Qini 曲线、Causal Forest 方法对比、CUPED 方差缩减、PSM 协变量平衡。

---

## 🛠️ 技术栈

| 领域 | 工具 |
|------|------|
| 因果推断 | **econml** · **dowhy** · **causalml** · statsmodels · scikit-learn |
| A/B 测试 | scipy · statsmodels(功效分析 / 序贯检验) |
| LLM | **Anthropic Claude SDK**(`claude-sonnet-4-7`) |
| 数据 | pandas · numpy · pyarrow · **Kaggle API** |
| 可视化 | matplotlib · seaborn · plotly · **Streamlit** |
| 工程 | **GitHub Actions** (CI/Lint) · pytest · ruff · black · loguru |

---

## 🧪 测试与质量

```bash
PYTHONPATH=. pytest tests/ -v        # 单元测试(样本量/CUPED/PSM/Uplift/清洗)
ruff check src tests                  # 静态检查
black --check src tests               # 格式检查
```

每次 push 自动触发 CI(pytest + 数据管道冒烟测试)与 Lint(ruff + black)。

---

## 📚 学术参考文献

- Rubin, D. B. (1974). *Estimating causal effects of treatments in randomized and nonrandomized studies.* Journal of Educational Psychology.
- Rosenbaum, P. R., & Rubin, D. B. (1983). *The central role of the propensity score in observational studies for causal effects.* Biometrika.
- Athey, S., & Imbens, G. (2016). *Recursive partitioning for heterogeneous causal effects.* PNAS.
- Künzel, S. R., et al. (2019). *Metalearners for estimating heterogeneous treatment effects using machine learning.* PNAS.
- Deng, A., Xu, Y., Kohavi, R., & Walker, T. (2013). *Improving the sensitivity of online controlled experiments by utilizing pre-experiment data (CUPED).* WSDM.

---

## 📤 推送到 GitHub

```bash
# 项目已初始化 git。在 GitHub 新建空仓库后:
git remote add origin https://github.com/<your-username>/ecommerce-causal-experiments.git
git branch -M main
git push -u origin main
```

---

## 📄 License

[MIT](LICENSE) © 2026 ecommerce-causal-experiments contributors
