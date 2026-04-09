"""5 模型对比 Benchmark — 报告生成质量评测。

默认使用 Event 6 数据，对候选模型分别生成报告并评测。
通过环境变量 LLM_MODEL_HEAVY 切换模型。
支持通过命令行或环境变量覆盖 event_id：

    python scripts/benchmark_models.py --event-id 5
    BENCHMARK_EVENT_ID=5 python scripts/benchmark_models.py

指标从生成的报告 markdown 附录中提取（格式: "- key: value"），
因为 ReportResult dataclass 不含 benchmark 字段。
"""

import json
import os
import re
import sys
import time
from pathlib import Path

# 项目根目录加入 sys.path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

os.environ.setdefault("DATA_DIR", str(ROOT / "data"))

MODELS = {
    "kimi_k25": "Pro/moonshotai/Kimi-K2.5",
    "qwen35_397b": "Qwen/Qwen3.5-397B-A17B",
    "glm5": "Pro/zai-org/GLM-5",
    "dsv32": "Pro/deepseek-ai/DeepSeek-V3.2",
    "minimax_m25": "Pro/MiniMaxAI/MiniMax-M2.5",
}

DEFAULT_EVENT_ID = 6

# 需要从报告 markdown 附录中提取的指标 key
METRIC_KEYS = [
    "verification_errors",
    "verification_passed_sections",
    "verification_failed_sections",
    "benchmark_numeric_consistency",
    "benchmark_platform_consistency",
    "benchmark_unsupported_claim_rate",
    "benchmark_evidence_coverage",
    "benchmark_methodology_fidelity",
    "benchmark_theory_overreach_rate",
]


def _extract_metrics_from_markdown(markdown: str) -> dict:
    """从报告 markdown 附录中提取 benchmark 指标。

    附录格式示例:
        - benchmark_numeric_consistency: 0.773
        - verification_errors: 135
    """
    metrics = {}
    for key in METRIC_KEYS:
        match = re.search(rf"^- {key}:\s*(.+)$", markdown, re.MULTILINE)
        if match:
            val = match.group(1).strip()
            try:
                metrics[key] = int(val) if val.isdigit() else float(val)
            except ValueError:
                metrics[key] = val
    return metrics


def run_single(tag: str, model_id: str, event_id: int) -> dict:
    """对单个模型执行报告生成并返回 benchmark 结果。"""
    print(f"\n{'='*60}")
    print(f"  [{tag}] 模型: {model_id}")
    print(f"{'='*60}")

    # 通过环境变量覆盖 heavy 模型
    os.environ["LLM_MODEL_HEAVY"] = model_id

    # 每次重新导入以刷新配置（Pydantic Settings 读取环境变量）
    # 清除已缓存的模块
    mods_to_clear = [k for k in sys.modules if k.startswith("sinopulse")]
    for m in mods_to_clear:
        del sys.modules[m]

    from sinopulse.engines.report.engine import generate_report
    from sinopulse.models.database import init_db

    init_db()

    output_dir = str(ROOT / "reports" / f"benchmark_{tag}")
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    try:
        result = generate_report(event_id=event_id, output_dir=output_dir)
        elapsed = time.time() - t0

        # 从 ReportResult.markdown 附录中提取 benchmark 指标
        extracted = _extract_metrics_from_markdown(result.markdown)

        metrics = {
            "model": model_id,
            "tag": tag,
            "elapsed_seconds": round(elapsed, 1),
            "word_count": result.word_count,
            "section_count": result.section_count,
            **extracted,
            "error": None,
        }
    except Exception as exc:
        elapsed = time.time() - t0
        metrics = {
            "model": model_id,
            "tag": tag,
            "elapsed_seconds": round(elapsed, 1),
            "error": str(exc),
        }

    print(f"\n  结果: {json.dumps(metrics, ensure_ascii=False, indent=2)}")
    return metrics


def main():
    event_id = _resolve_event_id(sys.argv[1:])

    print("=" * 60)
    print("  Sino Pulse 模型对比 Benchmark")
    print(f"  Event ID: {event_id}")
    print(f"  候选模型: {len(MODELS)} 个")
    print("=" * 60)

    # 如果指定了单个模型 tag，只跑那一个
    model_tags = _extract_model_tags(sys.argv[1:])
    if model_tags:
        invalid_tags = [tag for tag in model_tags if tag not in MODELS]
        if invalid_tags:
            print(f"未知 tag: {invalid_tags}，可选: {list(MODELS.keys())}")
            sys.exit(1)
        results = [run_single(tag, MODELS[tag], event_id) for tag in model_tags]
    else:
        results = []
        for tag, model_id in MODELS.items():
            metrics = run_single(tag, model_id, event_id)
            results.append(metrics)

    # 汇总输出（单模型运行时合并已有结果）
    output_path = ROOT / "reports" / "benchmark_comparison.json"
    if model_tags and output_path.exists():
        with open(output_path, "r", encoding="utf-8") as f:
            existing = json.load(f)
        # 用新结果替换同 tag 的旧记录
        new_tags = {r["tag"] for r in results}
        merged = [r for r in existing if r["tag"] not in new_tags] + results
        results = merged
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\n\n{'='*60}")
    print("  汇总对比")
    print(f"{'='*60}")
    print(
        f"{'模型':<20} {'numeric':>8} {'platform':>9} {'fidelity':>9} "
        f"{'unsup':>6} {'errors':>7} {'sections':>9} {'words':>7} {'time(s)':>8}"
    )
    print("-" * 95)
    for r in results:
        if r.get("error"):
            print(f"{r['tag']:<20} ERROR: {r['error'][:60]}")
            continue
        passed = r.get("verification_passed_sections", "?")
        total = r.get("section_count", "?")
        print(
            f"{r['tag']:<20} "
            f"{r.get('benchmark_numeric_consistency', 0):>8.3f} "
            f"{r.get('benchmark_platform_consistency', 0):>9.3f} "
            f"{r.get('benchmark_methodology_fidelity', 0):>9.3f} "
            f"{r.get('benchmark_unsupported_claim_rate', 0):>6.3f} "
            f"{r.get('verification_errors', 0):>7} "
            f"{passed:>4}/{total:<4} "
            f"{r.get('word_count', 0):>7} "
            f"{r.get('elapsed_seconds', 0):>8.1f}"
        )

    print(f"\n结果已保存: {output_path}")


def _resolve_event_id(argv: list[str]) -> int:
    """解析 event_id，优先级：CLI > 环境变量 > 默认值。"""
    for idx, arg in enumerate(argv):
        if arg == "--event-id" and idx + 1 < len(argv):
            return int(argv[idx + 1])
        if arg.startswith("--event-id="):
            return int(arg.split("=", 1)[1])

    env_value = str(os.environ.get("BENCHMARK_EVENT_ID", "")).strip()
    if env_value:
        return int(env_value)

    return DEFAULT_EVENT_ID


def _extract_model_tags(argv: list[str]) -> list[str]:
    """从 argv 中提取模型 tag，忽略 event_id 相关参数。"""
    tags: list[str] = []
    skip_next = False
    for arg in argv:
        if skip_next:
            skip_next = False
            continue
        if arg == "--event-id":
            skip_next = True
            continue
        if arg.startswith("--event-id="):
            continue
        if arg.startswith("--"):
            continue
        tags.append(arg)
    return tags


if __name__ == "__main__":
    main()
