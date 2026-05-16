# 数据目录说明

```
data/
├── raw/         # 原始数据(Kaggle 下载或合成生成),不入 git
└── processed/   # 中间产物(parquet / json / html),不入 git
```

## 数据来源

### 主数据源:Online Retail II(Kaggle)

- 链接:<https://www.kaggle.com/datasets/mashlyn/online-retail-ii-uci>
- 规模:~100 万条真实英国电商交易记录(2009-12 至 2011-12)
- 字段:Invoice、StockCode、Description、Quantity、InvoiceDate、Price、Customer ID、Country

### 备选数据源

1. <https://www.kaggle.com/datasets/carrie1/ecommerce-data>(carrie1 版本)
2. 项目内置合成数据生成器(`src/01_data_pipeline.py` 中的 `generate_synthetic_transactions`)
   兜底场景:无 Kaggle 凭证或无网络时自动启用,可生成 5,000 用户 × 50 万交易。

## 合成实验数据

Kaggle 原始数据中没有「实验分组」与「用户评论」字段,本项目通过 **`synthesize_marketing_experiment`**
合成一次「满减优惠券」营销活动:

| 字段 | 含义 |
| ---- | ---- |
| `customer_id` | 用户 ID |
| `pre_gmv` | 实验前期 GMV(协变量) |
| `recency / frequency / monetary` | RFM 三要素 |
| `is_weekend_buyer` | 是否周末活跃 |
| `propensity_score_true` | 真实倾向得分(选择偏差来源) |
| `treatment` | 0/1,1 表示发券 |
| `post_gmv` | 实验后期 GMV(结果变量) |

**关键设计**:故意制造选择偏差——高 GMV 用户被发券概率显著更高,
真实 ATE = +12% GMV 提升,保存在 `data/processed/ground_truth.json`,
用于验证 PSM / DID / DR / Causal Forest 等方法的纠偏能力。

## Kaggle API 配置(强烈推荐)

1. 注册 Kaggle 账号:<https://www.kaggle.com>
2. Settings → API → **Create New Token** → 下载 `kaggle.json`
3. 放置到正确路径并设置权限:

   ```bash
   # macOS / Linux
   mkdir -p ~/.kaggle
   mv ~/Downloads/kaggle.json ~/.kaggle/kaggle.json
   chmod 600 ~/.kaggle/kaggle.json
   ```

   ```powershell
   # Windows PowerShell
   New-Item -ItemType Directory -Force -Path "$env:USERPROFILE\.kaggle"
   Move-Item -Path "$env:USERPROFILE\Downloads\kaggle.json" `
             -Destination "$env:USERPROFILE\.kaggle\kaggle.json"
   ```

4. 运行 `python src/01_data_pipeline.py`,首次执行会自动下载并解压数据集。

> **未配置 Kaggle API 也可运行**:脚本会自动切换到内置合成数据生成器,
> 整条流水线依然可端到端跑通。

## 数据质量

每一步清洗操作均会调用 `src.utils.assert_quality`,保证:

| 指标 | 阈值 |
| ---- | ---- |
| 缺失率 | < 1% |
| 重复率 | < 1% |
| 异常值识别 | 3σ + IQR 双重检测 |

最终生成 `data/processed/data_quality_report.html` 作为数据质量交付物。
