<div align="center">

# 🧪 ecommerce-causal-experiments

### **Causal Inference · A/B Testing · Uplift Modeling · LLM** applied systematically to e-commerce user research & marketing experiments

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-cc785c.svg)](https://www.python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-cc785c.svg)](LICENSE)
[![Code style: black](https://img.shields.io/badge/code%20style-black-1f1f1f.svg)](https://github.com/psf/black)

[中文](README.md) · English

</div>

---

## 💡 Why this project is different

Most e-commerce user-research projects stop at *descriptive analytics + correlation insights + churn prediction*. This project deliberately makes **5 differentiating upgrades**:

| # | Core innovation | Real question answered | vs. traditional approach |
|---|----------------|------------------------|--------------------------|
| 1 | **Causal Inference** | How much GMV lift did the campaign *truly* cause? | PSM/DID/DR/Synthetic Control instead of correlation; removes selection bias |
| 2 | **A/B Testing engineering** | How long to run? Can we stop early? | Power analysis + CUPED + Bayesian + Sequential testing |
| 3 | **Uplift Modeling** | *Whom* is it profitable to target? | Models the **incremental effect**, not "who will buy" (fundamentally different from XGBoost classification) |
| 4 | **LLM for user research** | Automate review/persona at scale? | Claude for review attribution, persona writing, insight generation |
| 5 | **Prompt engineering** | How to productionize LLM apps? | Versioned templates + few-shot + structured output + cost monitoring |

> **In one line**: not just *what happened*, but *why, for whom, and what to do better*.

---

## 🗺️ Methodology Pipeline

```mermaid
flowchart TD
    A["📦 Kaggle Online Retail II<br/>(real txns · synthetic fallback)"] --> B["🧹 01 Data Pipeline<br/>3σ+IQR cleaning · err<1%"]
    B --> C["🎯 Synthetic experiment<br/>injected selection bias<br/>ground_truth.json"]

    C --> D["📐 02 A/B Design<br/>sample size · strata · AA · SRM"]
    D --> E["📊 03 A/B Analysis<br/>CUPED · Bayesian · Sequential"]

    C --> F["🔬 04 Causal Inference<br/>PSM · DID · DR · SynthControl"]
    C --> G["📈 05 Uplift Modeling<br/>T/S/X-Learner · Causal Forest"]
    C --> H["🤖 06 LLM Research<br/>attribution · persona · insight"]

    E --> I["🧠 07 Insight Synthesis<br/>methodology comparison · strategies"]
    F --> I
    G --> I
    H --> I

    I --> J["📱 Streamlit dashboard"]
    I --> K["📄 HTML report + Notebook"]

    style C fill:#cc785c,color:#fff
    style F fill:#cc785c,color:#fff
    style G fill:#cc785c,color:#fff
    style H fill:#cc785c,color:#fff
    style I fill:#d4a27f,color:#fff
```

---

## 🚀 Quick Start

```bash
git clone https://github.com/<your-username>/ecommerce-causal-experiments.git
cd ecommerce-causal-experiments
pip install -r requirements.txt

cp .env.example .env          # optional: set ANTHROPIC_API_KEY (mock mode otherwise)

python main.py                # run the whole pipeline (01 → 07), ~15s
streamlit run app/app.py      # launch interactive dashboard
```

> **Zero-config reproducible**: no Kaggle token → synthetic data; no Anthropic key → LLM mock mode.

---

## 📥 Kaggle API Setup

Primary dataset: [Online Retail II (mashlyn)](https://www.kaggle.com/datasets/mashlyn/online-retail-ii-uci) — ~1M real UK e-commerce transactions (2009-12 → 2011-12).

1. Create a [Kaggle](https://www.kaggle.com) account
2. Avatar → **Settings → API → Create New Token** → download `kaggle.json`
3. Place credentials:
   ```bash
   # macOS / Linux
   mkdir -p ~/.kaggle && mv kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json
   # Windows: C:\Users\<username>\.kaggle\kaggle.json
   ```
4. Run `python src/01_data_pipeline.py` — auto-downloads & unzips on first run.

Fallback chain: `carrie1/ecommerce-data` → synthetic generator (5000 users × tens of thousands of txns).

> Kaggle data has no *experiment group* / *review* fields. We synthesize a coupon campaign that **deliberately injects selection bias** (high-GMV users more likely to be treated). The true ATE (+12%) is written to `ground_truth.json` to validate de-biasing power of causal methods.

---

## 📊 Key Findings (reproducible on synthetic experiment)

| Finding | Evidence |
|---------|----------|
| 🔴 Naive comparison **massively overstates** campaign effect | Naive ATE bias up to **+800–900%** (selection bias) |
| 🟢 Causal methods successfully de-bias | DID error converges to **~3%**, Doubly Robust ~24%, vs. true 12% |
| 🎯 Top 30% high-responders carry >half the incremental gain | Causal Forest ranking, Qini >> random targeting |
| 💰 Targeted marketing → est. **+25–40% ROI** | Same budget, only "persuadables" |
| ⚡ CUPED → **30–50% effective sample-size reduction** | ~30% shorter experiments |
| 🤖 LLM research **~5× efficiency** | Automated review attribution + persona, cost-monitored |

---

## 🛠️ Tech Stack

**Causal**: econml · dowhy · causalml · statsmodels · scikit-learn
**A/B**: scipy · statsmodels · **LLM**: Anthropic Claude SDK (`claude-sonnet-4-7`)
**Data**: pandas · numpy · pyarrow · Kaggle API
**Viz**: matplotlib · seaborn · plotly · Streamlit
**Eng**: GitHub Actions · pytest · ruff · black · loguru

---

## 📚 References

- Rubin (1974). *Estimating causal effects of treatments.* J. Educ. Psychol.
- Rosenbaum & Rubin (1983). *The central role of the propensity score.* Biometrika.
- Athey & Imbens (2016). *Recursive partitioning for heterogeneous causal effects.* PNAS.
- Künzel et al. (2019). *Metalearners for heterogeneous treatment effects.* PNAS.
- Deng, Xu, Kohavi & Walker (2013). *CUPED.* WSDM.

---

## 📄 License

[MIT](LICENSE) © 2026 ecommerce-causal-experiments contributors
