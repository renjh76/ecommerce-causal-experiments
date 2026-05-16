"""一键运行端到端流水线.

按 01 → 07 顺序依次执行各模块的 ``main()``。任一步骤失败默认中断,
可用 ``--continue-on-error`` 跳过失败步骤继续(用于演示/调试)。

用法::

    python main.py                 # 完整跑通
    python main.py --only 01 04    # 只跑指定步骤
    python main.py --continue-on-error
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import PATHS  # noqa: E402
from src.utils import logger  # noqa: E402

# 流水线步骤:(模块文件名, 中文描述)
PIPELINE: list[tuple[str, str]] = [
    ("01_data_pipeline", "数据获取 / 清洗 / 合成实验"),
    ("02_ab_test_design", "A/B 测试前置设计"),
    ("03_ab_test_analysis", "A/B 测试事后分析"),
    ("04_causal_inference", "因果推断(PSM/DID/DR/SC)"),
    ("05_uplift_modeling", "Uplift 增益建模"),
    ("06_llm_user_research", "LLM 用户研究"),
    ("07_insights_synthesis", "业务洞察整合"),
]


def _run_step(stem: str) -> None:
    """动态加载并执行某步骤的 main()(模块名以数字开头需用 importlib)."""
    path = ROOT / "src" / f"{stem}.py"
    spec = importlib.util.spec_from_file_location(f"pipeline_{stem}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"无法加载模块 {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    if not hasattr(module, "main"):
        raise AttributeError(f"{stem} 缺少 main() 入口")
    module.main()


def main() -> None:
    """解析参数并按序运行流水线."""
    parser = argparse.ArgumentParser(description="电商因果实验端到端流水线")
    parser.add_argument(
        "--only",
        nargs="*",
        metavar="STEP",
        help="只运行指定步骤前缀,如 01 04 05",
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="某步骤失败时继续后续步骤(默认中断)",
    )
    args = parser.parse_args()

    PATHS.ensure_all()

    steps = PIPELINE
    if args.only:
        wanted = {s.zfill(2) for s in args.only}
        steps = [(stem, desc) for stem, desc in PIPELINE if stem[:2] in wanted]
        if not steps:
            logger.error(f"未匹配到任何步骤:{args.only}")
            sys.exit(1)

    logger.info("=" * 72)
    logger.info(f"🚀 流水线启动,共 {len(steps)} 个步骤")
    logger.info("=" * 72)

    t0 = time.perf_counter()
    failed: list[str] = []
    for idx, (stem, desc) in enumerate(steps, 1):
        logger.info(f"\n▶️  [{idx}/{len(steps)}] {stem} —— {desc}")
        step_t0 = time.perf_counter()
        try:
            _run_step(stem)
            logger.info(f"✅ {stem} 完成(耗时 {time.perf_counter() - step_t0:.1f}s)")
        except SystemExit as e:  # 子模块主动 sys.exit
            if e.code not in (0, None):
                logger.error(f"❌ {stem} 以退出码 {e.code} 终止")
                failed.append(stem)
                if not args.continue_on_error:
                    break
        except Exception as exc:  # noqa: BLE001
            logger.exception(f"❌ {stem} 抛出异常:{exc}")
            failed.append(stem)
            if not args.continue_on_error:
                break

    elapsed = time.perf_counter() - t0
    logger.info("\n" + "=" * 72)
    if failed:
        logger.error(f"流水线结束:{len(failed)} 个步骤失败 → {failed}")
        logger.info(f"总耗时 {elapsed:.1f}s")
        sys.exit(1)
    logger.info(f"🎉 全部 {len(steps)} 个步骤成功,总耗时 {elapsed:.1f}s")
    logger.info(f"📦 产物目录:{PATHS.processed_dir}  |  图表目录:{PATHS.figures_dir}")
    logger.info("=" * 72)


if __name__ == "__main__":
    main()
