"""iFinD concept snapshots and stock-to-concept multi-label mapping.

``p03291`` is treated as an observed snapshot.  Its ``date`` argument does not
prove point-in-time historical membership, so callers must persist snapshots
prospectively for leakage-safe research.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from typing import Callable, Iterable
from zoneinfo import ZoneInfo

import pandas as pd

from . import ifind
from .universe import ifind_to_qlib

P03291_FIELDS = [
    "p03291_f001",
    "p03291_f002",
    "p03291_f003",
    "p03291_f004",
]
REQUIRED_P03291_FIELDS = {
    "p03291_f001",
    "p03291_f002",
    "p03291_f003",
}
OUTPUT_COLUMNS = [
    "query_date",
    "observed_at",
    "code_ifind",
    "code_qlib",
    "stock_name",
    "concept_id",
    "concept_name",
]

_IFIND_CODE = re.compile(r"^(\d{6})\.(SH|SZ|BJ)$", re.IGNORECASE)
_QLIB_CODE = re.compile(r"^(SH|SZ|BJ)(\d{6})$", re.IGNORECASE)


@dataclass(frozen=True)
class ConceptSpec:
    """A concept name and reviewed iFinD block ID."""

    name: str
    thscode: str

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("概念名称不能为空")
        if not self.thscode.strip():
            raise ValueError("概念 ID 不能为空")


def parse_concept_arg(value: str) -> ConceptSpec:
    """Parse a reviewed CLI value in ``名称=板块ID`` form."""

    if "=" not in value:
        raise ValueError("概念参数必须使用 名称=板块ID")
    name, thscode = (part.strip() for part in value.split("=", 1))
    if not name or not thscode:
        raise ValueError("概念参数必须使用 名称=板块ID")
    return ConceptSpec(name, thscode)


def _normalize_query_date(value: str) -> tuple[str, str]:
    for pattern in ("%Y-%m-%d", "%Y%m%d"):
        try:
            parsed = datetime.strptime(value, pattern)
        except ValueError:
            continue
        return parsed.strftime("%Y-%m-%d"), parsed.strftime("%Y%m%d")
    raise ValueError("查询日期必须是 YYYY-MM-DD 或 YYYYMMDD")


def _normalize_stock_code(value: str) -> str:
    code = value.strip().upper()
    matched = _IFIND_CODE.fullmatch(code)
    if matched:
        return f"{matched.group(1)}.{matched.group(2)}"
    matched = _QLIB_CODE.fullmatch(code)
    if matched:
        return f"{matched.group(2)}.{matched.group(1)}"
    raise ValueError(f"非法股票代码: {value!r}")


def _observed_at(value: str | None) -> str:
    if value is not None:
        try:
            datetime.fromisoformat(value)
        except ValueError as exc:
            raise ValueError("observed_at 必须是 ISO 8601 时间") from exc
        return value
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")


def _empty_result() -> pd.DataFrame:
    return pd.DataFrame(columns=OUTPUT_COLUMNS)


def fetch_concept_snapshot(
    concept: ConceptSpec,
    query_date: str,
    *,
    observed_at: str | None = None,
    fetcher: Callable[..., pd.DataFrame] = ifind.fetch_data_pool,
) -> pd.DataFrame:
    """Fetch one reviewed concept through iFinD ``data_pool/p03291``."""

    date_text, date_api = _normalize_query_date(query_date)
    observed = _observed_at(observed_at)
    raw = fetcher(
        "p03291",
        functionpara={
            "date": date_api,
            "blockname": concept.thscode,
            "iv_type": "allcontract",
        },
        outputpara=P03291_FIELDS,
    )
    if raw.empty:
        return _empty_result()
    missing = sorted(REQUIRED_P03291_FIELDS - set(raw.columns))
    if missing:
        raise ifind.IfindError(f"p03291 缺少字段: {', '.join(missing)}")

    result = pd.DataFrame(
        {
            "query_date": date_text,
            "observed_at": observed,
            "code_ifind": raw["p03291_f002"].map(_normalize_stock_code),
            "stock_name": raw["p03291_f003"].astype(str),
            "concept_id": concept.thscode,
            "concept_name": concept.name,
        }
    )
    result["code_qlib"] = result["code_ifind"].map(ifind_to_qlib)
    result = result.drop_duplicates(subset=["code_ifind"], keep="last")
    return result[OUTPUT_COLUMNS].sort_values("code_ifind").reset_index(drop=True)


def classify_stock_pool(
    stock_codes: Iterable[str],
    concepts: Iterable[ConceptSpec],
    query_date: str,
    *,
    observed_at: str | None = None,
    fetcher: Callable[..., pd.DataFrame] = ifind.fetch_data_pool,
) -> pd.DataFrame:
    """Map a stock pool to zero or more reviewed concepts.

    Stocks without a match remain in the output with null concept columns so
    coverage gaps cannot disappear silently.
    """

    date_text, _ = _normalize_query_date(query_date)
    observed = _observed_at(observed_at)
    pool = sorted({_normalize_stock_code(code) for code in stock_codes})
    specs = list(concepts)
    concept_ids = [spec.thscode for spec in specs]
    if len(concept_ids) != len(set(concept_ids)):
        raise ValueError("存在重复概念 ID")
    if not pool:
        return _empty_result()

    frames = [
        fetch_concept_snapshot(
            spec,
            date_text,
            observed_at=observed,
            fetcher=fetcher,
        )
        for spec in specs
    ]
    matched = pd.concat(frames, ignore_index=True) if frames else _empty_result()
    matched = matched[matched["code_ifind"].isin(pool)].copy()
    matched_codes = set(matched["code_ifind"])

    unmatched_codes = [code for code in pool if code not in matched_codes]
    if unmatched_codes:
        unmatched = pd.DataFrame(
            {
                "query_date": date_text,
                "observed_at": observed,
                "code_ifind": unmatched_codes,
                "code_qlib": [ifind_to_qlib(code) for code in unmatched_codes],
                "stock_name": pd.NA,
                "concept_id": pd.NA,
                "concept_name": pd.NA,
            }
        )
        matched = pd.concat([matched, unmatched], ignore_index=True)

    return matched[OUTPUT_COLUMNS].sort_values(
        ["code_ifind", "concept_name"], na_position="last"
    ).reset_index(drop=True)
