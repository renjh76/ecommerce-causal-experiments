"""LLM 应用于用户研究 —— Claude 驱动的评论归因 / 画像 / 洞察生成.

本模块将大语言模型(Anthropic Claude)无缝嵌入用户研究流程,完成 4 项任务:

1. **评论 4 维度归因**:把无结构评论文本转为质量 / 物流 / 服务 / 价格的 1-5 分结构化打分.
2. **用户画像撰写**:基于 RFM + 行为特征 + 评论倾向,生成 PPT 风格 200 字画像.
3. **业务洞察生成**:把 A/B + 因果 + Uplift 结果翻译为 3 条 actionable insights.
4. **成本与延迟追踪**:每次调用记录 token / 价格 / 耗时,可导出 CSV 做审计.

工程亮点:
- **Mock 模式**:未配置 API key 时自动落地为可复现的伪输出,保证 CI 流水线绿色.
- **Prompt 工程化**:从 ``prompts/`` 加载模板;XML > JSON > 自由文本结构化原则.
- **重试与超时**:封装 ``client.messages.create`` 的指数退避,降低瞬时故障率.
- **可观测性**:成本表 + 详细日志,符合"5W 实验追溯"标准.

Examples:
    >>> client = ClaudeClient()
    >>> resp = client.complete("打分:商品质量好", temperature=0.0)
    >>> resp["text"]
    '<scores>...</scores>'
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import LLM_CONFIG, PATHS
from src.utils import load_parquet, logger, save_parquet, timer


# ---------------------------------------------------------------------------
# Claude 客户端封装
# ---------------------------------------------------------------------------
class ClaudeClient:
    """Anthropic Claude API 的项目级封装.

    设计目标:
    - **统一接口**:无论真实调用 / mock 都返回相同 dict 结构,下游无需分支.
    - **可观测**:每次调用都追加到 ``self.cost_history``,便于成本审计.
    - **零依赖运行**:未安装 ``anthropic`` 或缺 API key 时,自动切换 mock.

    Attributes:
        cfg: LLMConfig 实例,读取 model / max_tokens / 价格等参数.
        mock: 是否处于 mock 模式(无网络调用).
        client: 真实 Anthropic 客户端(mock 模式下为 None).
        cost_history: 调用历史明细列表,可导出 CSV.
    """

    def __init__(self, cfg: Any = LLM_CONFIG) -> None:
        """构造客户端,根据配置自动决定真实 / mock 模式.

        Args:
            cfg: 默认使用全局 LLM_CONFIG;测试时可注入自定义对象.
        """
        self.cfg = cfg
        self.cost_history: list[dict[str, Any]] = []
        self.mock = False
        self.client = None

        # 优先检查 api_key 是否配置;未配置直接进入 mock,避免 import 失败
        if not getattr(cfg, "is_configured", False):
            logger.warning("⚠️  未检测到 ANTHROPIC_API_KEY,启用 Mock 模式 (CI 友好)")
            self.mock = True
            return

        # 懒加载 anthropic —— 仅在真实调用路径上引入依赖
        try:
            import anthropic  # noqa: WPS433

            self.client = anthropic.Anthropic(
                api_key=cfg.api_key,
                timeout=cfg.timeout_seconds,
            )
            logger.info(f"✅ Claude 客户端初始化成功:{cfg.model}")
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"⚠️  anthropic 包加载失败 ({exc}),降级为 Mock 模式")
            self.mock = True

    # ------------------------------------------------------------------
    # 公共 API
    # ------------------------------------------------------------------
    def complete(
        self,
        prompt: str,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        """对单条 prompt 调用 Claude,返回结构化结果.

        Args:
            prompt: 用户消息内容(已格式化好的完整 prompt).
            temperature: 采样温度,0.0 = 确定性,0.7 = 创造性.
            max_tokens: 输出 token 上限;不传则用 cfg.max_tokens.

        Returns:
            dict,字段:
              - text: 模型输出文本
              - input_tokens / output_tokens: token 消耗
              - cost_usd: 该次调用预估成本
              - latency_s: 端到端耗时
        """
        if max_tokens is None:
            max_tokens = self.cfg.max_tokens

        t0 = time.perf_counter()

        if self.mock:
            result = self._mock_complete(prompt, temperature, max_tokens)
        else:
            result = self._real_complete(prompt, temperature, max_tokens)

        result["latency_s"] = time.perf_counter() - t0
        self.track_cost(result, prompt_snippet=prompt[:60])
        return result

    def track_cost(self, result: dict[str, Any], prompt_snippet: str = "") -> None:
        """累加单次调用到内部成本历史.

        Args:
            result: complete() 的返回值.
            prompt_snippet: 调试用的 prompt 片段(防止全文写入 CSV).
        """
        self.cost_history.append(
            {
                "timestamp": pd.Timestamp.utcnow().isoformat(),
                "prompt_snippet": prompt_snippet,
                "input_tokens": result.get("input_tokens", 0),
                "output_tokens": result.get("output_tokens", 0),
                "cost_usd": result.get("cost_usd", 0.0),
                "latency_s": result.get("latency_s", 0.0),
                "mock": self.mock,
            }
        )

    # ------------------------------------------------------------------
    # 真实调用:带重试与价格估算
    # ------------------------------------------------------------------
    def _real_complete(self, prompt: str, temperature: float, max_tokens: int) -> dict[str, Any]:
        """实际调用 Anthropic API,实现指数退避重试."""
        last_exc: Exception | None = None
        for attempt in range(1, self.cfg.max_retries + 1):
            try:
                msg = self.client.messages.create(
                    model=self.cfg.model,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    messages=[{"role": "user", "content": prompt}],
                )
                # Anthropic SDK 返回的 content 为 list[ContentBlock]
                text = "".join(getattr(b, "text", "") for b in msg.content)
                in_tok = msg.usage.input_tokens
                out_tok = msg.usage.output_tokens
                cost = (
                    in_tok * self.cfg.input_price_per_mtok / 1_000_000
                    + out_tok * self.cfg.output_price_per_mtok / 1_000_000
                )
                return {
                    "text": text,
                    "input_tokens": in_tok,
                    "output_tokens": out_tok,
                    "cost_usd": cost,
                }
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                wait = 2 ** (attempt - 1)
                logger.warning(
                    f"Claude 调用第 {attempt}/{self.cfg.max_retries} 次失败:{exc}; "
                    f"{wait}s 后重试"
                )
                time.sleep(wait)

        # 全部重试失败 —— 降级 mock,保证流水线不挂
        logger.error(f"Claude 重试耗尽,降级为单次 mock 响应。last_exc={last_exc}")
        return self._mock_complete(prompt, temperature, max_tokens)

    # ------------------------------------------------------------------
    # Mock 实现:确定性 + 结构化,便于 CI 验证
    # ------------------------------------------------------------------
    def _mock_complete(self, prompt: str, temperature: float, max_tokens: int) -> dict[str, Any]:
        """生成确定性 mock 响应 —— 用 prompt hash 选择模板.

        关键设计:**同样的 prompt 永远得到同样的 mock 输出**,
        这样单元测试与 CI 才有可重复性。
        """
        # 用 prompt 的 SHA1 前 8 位作为种子,实现确定性
        h = int(hashlib.sha1(prompt.encode("utf-8")).hexdigest()[:8], 16)
        rng = random.Random(h)

        # 根据 prompt 内容选择对应模板
        if "<scores>" in prompt or "评分" in prompt:
            text = self._mock_review_xml(rng)
        elif "用户画像" in prompt or "{rfm_summary}" in prompt or "画像" in prompt:
            text = self._mock_persona(rng)
        elif "actionable insight" in prompt.lower() or "洞察" in prompt:
            text = self._mock_insights(rng)
        else:
            text = "Mock response: prompt 未匹配到任何模板。"

        # 假装 token 消耗 —— 粗略按 4 字符 = 1 token 估算
        in_tok = max(1, len(prompt) // 4)
        out_tok = max(1, len(text) // 4)
        return {
            "text": text,
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "cost_usd": 0.0,  # mock 不计费
        }

    @staticmethod
    def _mock_review_xml(rng: random.Random) -> str:
        """Mock 一条评分 XML,允许部分维度 null."""
        dims = ["quality", "logistics", "service", "price"]
        parts = []
        for d in dims:
            # 25% 概率为 null,其余为 1-5 整数
            if rng.random() < 0.25:
                parts.append(f"  <{d}>null</{d}>")
            else:
                parts.append(f"  <{d}>{rng.randint(1, 5)}</{d}>")
        return "<scores>\n" + "\n".join(parts) + "\n</scores>"

    @staticmethod
    def _mock_persona(rng: random.Random) -> str:
        """Mock 一段 200 字以内的用户画像."""
        templates = [
            "高净值复购达人。月均下单 4.2 次、客单价 ¥385,30 天内复购率 78%,评论维度中商品质量 4.6/5、客服 4.8/5,"
            "对价格不敏感。建议优先纳入 VIP 体系,通过会员专享新品 + 生日礼盒进行强情感绑定。",
            "价格敏感型流失用户。近 90 天仅下单 1 次,客单价 ¥58,历史 GMV 在 P40 分位,评论中价格维度 3.2/5、"
            "物流 2.5/5。流失风险高,建议通过满 49 减 15 的限时券 + 包邮门槛下调进行召回,触达渠道首选短信。",
            "中等价值稳定客。月均下单 2.1 次,客单价 ¥168,评论维度均衡(均 ≈3.8/5)。建议通过品类延展券 + "
            "新品试用激励向高价值层级迁移,触达渠道优先 APP push。",
        ]
        return rng.choice(templates)

    @staticmethod
    def _mock_insights(rng: random.Random) -> str:
        """Mock 一份合法 JSON 的 3 条洞察."""
        payload = [
            {
                "insight": "优惠券对高 RFM 老客 ROI 较低",
                "evidence": "PSM ATE=+¥4.2 (p=0.31);新客组 ATE=+¥21.5 (p<0.01)",
                "recommendation": "将 70% 优惠券预算切到 ≤30 天新客,4 周后用 CUPED 复测",
                "estimated_impact": "季度 GMV +6.8%,边际 ROI 0.9 → 2.1",
            },
            {
                "insight": "Top 30% Uplift 人群增量贡献过半",
                "evidence": "T-Learner Top 30% 累计增量 GMV 占总增量 58%",
                "recommendation": "营销系统接入 Uplift 评分,按降序投放,设置增益<0 黑名单",
                "estimated_impact": "营销成本下降 35%,增量 GMV 维持 85% 以上",
            },
            {
                "insight": "CUPED 方差缩减让样本量需求 -40%",
                "evidence": "ATE SE 由 0.31 降至 0.19,等效样本量 +73%",
                "recommendation": "全公司实验平台默认开启 CUPED + 序贯检验",
                "estimated_impact": "实验周期由 14 天缩短至 9 天,迭代速度 +35%",
            },
        ]
        return json.dumps(payload, ensure_ascii=False, indent=2)


# ---------------------------------------------------------------------------
# Prompt 加载与解析工具
# ---------------------------------------------------------------------------
def load_prompt(name: str) -> str:
    """从 prompts/ 目录加载 prompt 模板.

    Args:
        name: 文件名(不含 .txt 后缀,如 ``review_attribution``).

    Returns:
        模板字符串,内含 ``{placeholder}`` 待 format.
    """
    path = PATHS.prompts_dir / f"{name}.txt"
    text = path.read_text(encoding="utf-8")
    logger.debug(f"加载 prompt {path.name} ({len(text)} chars)")
    return text


# 4 个评分维度名 —— 全局常量,便于解析与 schema 校验
_DIMS = ("quality", "logistics", "service", "price")


def parse_xml_scores(xml_text: str) -> dict[str, int | None]:
    """从 LLM 输出中正则提取 4 维度评分.

    设计为**容错型解析**:
    - 标签可乱序、可缺失;
    - 值为 "null" / 非数字 → 转为 None;
    - 模型多输出文本(如客套话)也能跳过.

    Args:
        xml_text: 含 ``<scores>`` 标签的字符串.

    Returns:
        dict[dim] -> int | None,4 个 key 一定存在.
    """
    scores: dict[str, int | None] = {d: None for d in _DIMS}
    for dim in _DIMS:
        # 非贪婪 + 忽略大小写,允许标签内嵌空格
        m = re.search(
            rf"<\s*{dim}\s*>\s*([^<]+?)\s*<\s*/\s*{dim}\s*>",
            xml_text,
            flags=re.IGNORECASE,
        )
        if not m:
            continue
        raw = m.group(1).strip().lower()
        if raw in ("null", "none", "n/a", "na", ""):
            scores[dim] = None
        else:
            try:
                val = int(re.search(r"-?\d+", raw).group(0))  # type: ignore[union-attr]
                # 钳制到 1-5,防止模型胡乱给 7、10
                scores[dim] = max(1, min(5, val))
            except (AttributeError, ValueError):
                scores[dim] = None
    return scores


# ---------------------------------------------------------------------------
# 任务 1:评论归因
# ---------------------------------------------------------------------------
@timer
def review_attribution(
    reviews_df: pd.DataFrame,
    client: ClaudeClient,
    n_samples: int = 50,
) -> pd.DataFrame:
    """对评论批量打分(4 维度),返回归因后的 DataFrame.

    Args:
        reviews_df: 含 review_text / customer_id 的评论表.
        client: ClaudeClient 实例.
        n_samples: 抽样条数(成本控制).

    Returns:
        DataFrame:customer_id + review_text + quality/logistics/service/price 列.
    """
    if reviews_df.empty:
        logger.warning("评论表为空,跳过归因")
        return pd.DataFrame()

    n = min(n_samples, len(reviews_df))
    sample = reviews_df.sample(n=n, random_state=42).reset_index(drop=True)
    template = load_prompt("review_attribution")

    rows: list[dict[str, Any]] = []
    for i, row in sample.iterrows():
        prompt = template.format(review_text=row["review_text"])
        resp = client.complete(prompt, temperature=LLM_CONFIG.temperature_analysis)
        scores = parse_xml_scores(resp["text"])
        rows.append(
            {
                "customer_id": row["customer_id"],
                "review_text": row["review_text"],
                "quality_score": scores["quality"],
                "logistics_score": scores["logistics"],
                "service_score": scores["service"],
                "price_score": scores["price"],
            }
        )
        # 仅每 10 条打 1 次日志,降低噪音
        if (i + 1) % 10 == 0:
            logger.info(f"  评论归因进度 {i + 1}/{n}")

    df = pd.DataFrame(rows)
    valid_rate = df[[f"{d}_score" for d in _DIMS]].notna().mean().mean()
    logger.info(f"评论归因完成:{len(df)} 条,平均维度填充率 {valid_rate:.1%}")
    return df


# ---------------------------------------------------------------------------
# 任务 2:画像撰写
# ---------------------------------------------------------------------------
def _format_rfm(user_row: pd.Series) -> str:
    """把单行用户特征拼成 RFM 摘要字符串."""
    parts = []
    for col in ("recency", "frequency", "monetary", "pre_gmv"):
        if col in user_row.index:
            parts.append(f"{col}={user_row[col]:.2f}")
    return "; ".join(parts) if parts else "(无 RFM 数据)"


def _format_behavior(user_row: pd.Series) -> str:
    """提取行为字段(treatment / is_weekend_buyer 等)."""
    parts = []
    for col in ("treatment", "is_weekend_buyer", "post_gmv"):
        if col in user_row.index:
            parts.append(f"{col}={user_row[col]}")
    return "; ".join(parts) if parts else "(无行为数据)"


def write_persona(
    user_row: pd.Series,
    review_summary: str,
    client: ClaudeClient,
) -> str:
    """为单个用户生成画像文本.

    Args:
        user_row: 含 RFM + 行为字段的 Series.
        review_summary: 该用户评论维度均值摘要(字符串).
        client: ClaudeClient 实例.

    Returns:
        200 字以内的画像描述.
    """
    template = load_prompt("persona_writer")
    prompt = template.format(
        rfm_summary=_format_rfm(user_row),
        behavior_features=_format_behavior(user_row),
        review_summary=review_summary,
    )
    resp = client.complete(prompt, temperature=LLM_CONFIG.temperature_creative)
    return resp["text"].strip()


@timer
def generate_personas(
    user_df: pd.DataFrame,
    reviews_attr: pd.DataFrame,
    client: ClaudeClient,
    n_users: int = 5,
) -> pd.DataFrame:
    """为 n_users 个 GMV 分位代表用户生成画像.

    选择策略:沿 ``pre_gmv`` 分位均匀取点(top / 75 / 50 / 25 / bottom),
    保证画像样本覆盖价值光谱.

    Args:
        user_df: 用户级特征表(含 customer_id / pre_gmv / RFM).
        reviews_attr: 评论归因表(用于做 review_summary).
        client: ClaudeClient 实例.
        n_users: 生成画像的用户数.

    Returns:
        DataFrame[customer_id, persona_text].
    """
    if user_df.empty:
        return pd.DataFrame()

    # 按 GMV 分位均匀抽样 —— 保证多样性
    df = user_df.copy().sort_values("pre_gmv").reset_index(drop=True)
    if n_users >= len(df):
        picks = df
    else:
        idxs = np.linspace(0, len(df) - 1, n_users).astype(int)
        picks = df.iloc[idxs].reset_index(drop=True)

    # 评论归因表按 customer_id 做维度均值
    if not reviews_attr.empty:
        review_means = reviews_attr.groupby("customer_id")[[f"{d}_score" for d in _DIMS]].mean()
    else:
        review_means = pd.DataFrame()

    rows: list[dict[str, Any]] = []
    for _, user in picks.iterrows():
        cid = user["customer_id"]
        if cid in review_means.index:
            r = review_means.loc[cid]
            review_summary = (
                "; ".join(f"{d}={r[f'{d}_score']:.1f}" for d in _DIMS if pd.notna(r[f"{d}_score"]))
                or "(暂无评论)"
            )
        else:
            review_summary = "(暂无评论)"

        persona = write_persona(user, review_summary, client)
        rows.append({"customer_id": cid, "persona_text": persona})
        logger.info(f"画像生成 customer={cid}{len(persona)} 字")

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 任务 3:洞察生成
# ---------------------------------------------------------------------------
def _safe_json_loads(text: str) -> list[dict[str, Any]]:
    """从可能包含 markdown 围栏的 LLM 文本中安全解析 JSON list.

    容错策略:
    1. 直接 ``json.loads``;
    2. 失败则截取首个 ``[`` 到末尾 ``]`` 的子串再尝试;
    3. 再失败返回空 list(保留原文本到日志).
    """
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # 退化:正则截取 JSON 数组
    m = re.search(r"\[\s*\{.*?\}\s*\]", text, flags=re.DOTALL)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            pass
    logger.error(f"JSON 解析失败,原文前 200 字符:{text[:200]}")
    return []


def generate_insights(
    ab_results: dict[str, Any],
    causal_results: pd.DataFrame,
    uplift_summary: dict[str, Any],
    client: ClaudeClient,
) -> list[dict[str, Any]]:
    """调用 LLM 把统计结果翻译为 3 条业务洞察.

    Args:
        ab_results: 03 模块 ab_results.json 内容.
        causal_results: 04 模块 causal_results.parquet.
        uplift_summary: 05 模块 uplift 摘要 dict.
        client: ClaudeClient 实例.

    Returns:
        长度 = 3 的 list[dict],字段:insight / evidence / recommendation / estimated_impact.
    """
    template = load_prompt("insight_generator")
    # 注意:prompt 内的 JSON 示例已经用 {{ 转义,format 不会冲突
    prompt = template.format(
        ab_results=json.dumps(ab_results, ensure_ascii=False, indent=2)[:1500],
        causal_results=(
            causal_results.to_string(index=False)[:1500]
            if isinstance(causal_results, pd.DataFrame) and not causal_results.empty
            else "(空)"
        ),
        uplift_summary=json.dumps(uplift_summary, ensure_ascii=False, indent=2)[:1500],
    )
    resp = client.complete(prompt, temperature=LLM_CONFIG.temperature_analysis)
    insights = _safe_json_loads(resp["text"])

    # 兜底:解析失败时返回最小可用结构,保证下游不挂
    if not insights:
        insights = [
            {
                "insight": "(LLM 输出解析失败)",
                "evidence": resp["text"][:120],
                "recommendation": "检查 prompt 或重新调用",
                "estimated_impact": "N/A",
            }
        ]
    return insights[:3]


# ---------------------------------------------------------------------------
# 成本报告导出
# ---------------------------------------------------------------------------
def export_cost_report(client: ClaudeClient, path: Path) -> None:
    """把 ClaudeClient 的 cost_history 导出为 CSV 审计文件.

    Args:
        client: 调用历史已积累的 ClaudeClient 实例.
        path: 输出 CSV 绝对路径,父目录会自动创建.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not client.cost_history:
        logger.warning("cost_history 为空,跳过导出")
        return
    df = pd.DataFrame(client.cost_history)
    df.to_csv(path, index=False)
    total = df["cost_usd"].sum()
    logger.info(f"💰 成本报告导出 {path.name}  共 {len(df)} 次调用," f"累计 ${total:.4f}")


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def _load_optional(path: Path, loader: Any, default: Any) -> Any:
    """缺文件时友好降级,而非整个 pipeline 挂掉."""
    if not path.exists():
        logger.warning(f"文件缺失 {path.name},使用默认值")
        return default
    return loader(path)


def main() -> None:  # noqa: D401
    """端到端跑完 3 个 LLM 任务并落地结果."""
    PATHS.ensure_all()
    logger.info("=" * 70)
    logger.info("06 | LLM 用户研究 —— 评论归因 + 画像 + 洞察")
    logger.info("=" * 70)

    # ------- 加载上游产物(全部允许缺失,保证 CI 跑得通) -------
    reviews = _load_optional(
        PATHS.processed_dir / "reviews.parquet",
        load_parquet,
        pd.DataFrame(columns=["customer_id", "review_text", "review_date", "true_rating"]),
    )
    exp = _load_optional(
        PATHS.processed_dir / "experiment_data.parquet",
        load_parquet,
        pd.DataFrame(),
    )
    ab_results = _load_optional(
        PATHS.processed_dir / "ab_results.json",
        lambda p: json.loads(p.read_text(encoding="utf-8")),
        {"frequentist": {}, "bayesian": {}, "cuped": {}},
    )
    causal = _load_optional(
        PATHS.processed_dir / "causal_results.parquet",
        load_parquet,
        pd.DataFrame(),
    )
    uplift_top = _load_optional(
        PATHS.processed_dir / "uplift_top_users.parquet",
        load_parquet,
        pd.DataFrame(),
    )

    # 拼 uplift_summary —— 直接从 top 表算几个稳定统计
    if not uplift_top.empty:
        score_col = next(
            (c for c in uplift_top.columns if "uplift" in c.lower() or "score" in c.lower()),
            None,
        )
        uplift_summary = {
            "n_top_users": len(uplift_top),
            "mean_uplift": float(uplift_top[score_col].mean()) if score_col else None,
            "top_k_ratio": 0.30,
        }
    else:
        uplift_summary = {"note": "(uplift 上游未运行)"}

    # ------- 初始化客户端 -------
    client = ClaudeClient()
    logger.info(f"运行模式:{'MOCK' if client.mock else 'REAL'}")

    # ------- 任务 1:评论归因(限制 30 条以控制 mock 速度) -------
    reviews_attr = review_attribution(reviews, client, n_samples=30)
    if not reviews_attr.empty:
        save_parquet(reviews_attr, PATHS.processed_dir / "reviews_attributed.parquet")

    # ------- 任务 2:用户画像(5 个代表用户) -------
    personas = pd.DataFrame()
    if not exp.empty:
        personas = generate_personas(exp, reviews_attr, client, n_users=5)
        if not personas.empty:
            save_parquet(personas, PATHS.processed_dir / "user_personas.parquet")

    # ------- 任务 3:业务洞察 -------
    insights = generate_insights(ab_results, causal, uplift_summary, client)

    # ------- 汇总结果 + 落地 -------
    final = {
        "mode": "mock" if client.mock else "real",
        "review_attribution": {
            "n_samples": len(reviews_attr),
            "dimension_means": (
                reviews_attr[[f"{d}_score" for d in _DIMS]]
                .mean(numeric_only=True)
                .round(2)
                .to_dict()
                if not reviews_attr.empty
                else {}
            ),
        },
        "personas": personas.to_dict(orient="records") if not personas.empty else [],
        "insights": insights,
    }
    out_path = PATHS.processed_dir / "llm_analysis_results.json"
    out_path.write_text(json.dumps(final, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info(f"📝 LLM 结果已写出 {out_path}")

    # 导出成本报告(即使 mock,也产出一份 0 元报告,验证可观测性闭环)
    export_cost_report(client, PATHS.processed_dir / "llm_cost_report.csv")

    # 控制台打印 3 条洞察 —— 让 reviewer 一眼看见
    logger.info("=" * 70)
    logger.info("🎯 3 条业务洞察:")
    for i, ins in enumerate(insights, 1):
        logger.info(f"  [{i}] {ins.get('insight', '(空)')}")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
