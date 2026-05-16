"""pytest 公共夹具与工具.

src/ 下的脚本以数字开头(如 ``01_data_pipeline.py``),无法用常规
``import src.01_data_pipeline`` 语法导入,故提供 ``load_module`` helper
基于 importlib 按文件路径动态加载。
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def load_module(stem: str) -> ModuleType:
    """按文件名(不含扩展名)动态加载 src/ 下的模块.

    Args:
        stem: 如 "01_data_pipeline".

    Returns:
        已执行的模块对象.
    """
    path = ROOT / "src" / f"{stem}.py"
    spec = importlib.util.spec_from_file_location(f"srcmod_{stem}", path)
    assert spec and spec.loader, f"无法加载 {path}"
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def synthetic_experiment_df() -> pd.DataFrame:
    """构造一份带已知处置效应与选择偏差的小型实验数据.

    真实绝对 ATE = 20(同质可加);高 pre_gmv 用户更易被处置(选择偏差)。
    """
    rng = np.random.default_rng(42)
    n = 1200
    pre_gmv = rng.gamma(shape=2.0, scale=120.0, size=n)
    recency = rng.integers(1, 90, size=n).astype(float)
    frequency = rng.poisson(5, size=n).astype(float) + 1
    monetary = pre_gmv / frequency
    is_weekend_buyer = rng.binomial(1, 0.4, size=n).astype(float)

    # 选择偏差:pre_gmv 越高越易被处置
    z = (pre_gmv - pre_gmv.mean()) / pre_gmv.std()
    prob = 1 / (1 + np.exp(-(1.2 * z + rng.normal(0, 0.4, n))))
    treatment = rng.binomial(1, prob).astype(int)

    true_ate_abs = 20.0
    post_gmv = (
        pre_gmv * rng.normal(1.0, 0.05, n) + treatment * true_ate_abs + rng.normal(0, 8, n)
    ).clip(min=0)

    return pd.DataFrame(
        {
            "customer_id": np.arange(n),
            "pre_gmv": pre_gmv,
            "recency": recency,
            "frequency": frequency,
            "monetary": monetary,
            "is_weekend_buyer": is_weekend_buyer,
            "treatment": treatment,
            "post_gmv": post_gmv,
        }
    )
