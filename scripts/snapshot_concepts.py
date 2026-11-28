"""Persist an observed iFinD concept multi-label snapshot as CSV."""
from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

import pandas as pd

_REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

from qlib_ifind_beta.data.concepts import (
    ConceptSpec,
    classify_stock_pool,
    parse_concept_arg,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="使用 iFinD data_pool/p03291 生成股票概念多标签观察快照",
    )
    parser.add_argument("--query-date", required=True, help="查询日期 YYYY-MM-DD")
    parser.add_argument("--observed-at", help="观察时间，ISO 8601；默认当前上海时间")
    parser.add_argument(
        "--concept",
        action="append",
        required=True,
        metavar="名称=板块ID",
        help="已通过 ifind-data-api 搜索并审核的概念；可重复",
    )
    parser.add_argument(
        "--stock-code",
        action="append",
        required=True,
        help="iFinD 或 Qlib 股票代码；可重复",
    )
    parser.add_argument("--output", required=True, type=Path, help="输出 CSV 路径")
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    classifier: Callable[..., pd.DataFrame] = classify_stock_pool,
) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        concepts: list[ConceptSpec] = [parse_concept_arg(item) for item in args.concept]
    except ValueError as exc:
        parser.error(str(exc))

    result = classifier(
        args.stock_code,
        concepts,
        args.query_date,
        observed_at=args.observed_at,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)

    stocks = result["code_ifind"].nunique()
    matched_mask = result["concept_id"].notna()
    matched = result.loc[matched_mask, "code_ifind"].nunique()
    labels = int(matched_mask.sum())
    print(
        f"stocks={stocks} matched={matched} unmatched={stocks - matched} "
        f"labels={labels} output={args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
