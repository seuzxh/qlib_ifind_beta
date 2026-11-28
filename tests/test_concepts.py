from __future__ import annotations

import pandas as pd
import pytest

from qlib_ifind_beta.data.concepts import (
    ConceptSpec,
    classify_stock_pool,
    fetch_concept_snapshot,
)
from qlib_ifind_beta.data.ifind import IfindError


def _pool(rows: list[tuple[str, str, str]]) -> pd.DataFrame:
    return pd.DataFrame(
        rows,
        columns=["p03291_f001", "p03291_f002", "p03291_f003"],
    )


def test_fetch_concept_snapshot_builds_p03291_request_and_normalizes_codes():
    calls = []

    def fetcher(*args, **kwargs):
        calls.append((args, kwargs))
        return _pool([("2026/11/27", "000032.SZ", "深桑达A")])

    result = fetch_concept_snapshot(
        ConceptSpec("人工智能", "001042_302035"),
        "2026-11-27",
        observed_at="2026-11-28T14:00:00+08:00",
        fetcher=fetcher,
    )

    assert calls == [
        (
            ("p03291",),
            {
                "functionpara": {
                    "date": "20261127",
                    "blockname": "001042_302035",
                    "iv_type": "allcontract",
                },
                "outputpara": [
                    "p03291_f001",
                    "p03291_f002",
                    "p03291_f003",
                    "p03291_f004",
                ],
            },
        )
    ]
    assert result.to_dict("records") == [
        {
            "query_date": "2026-11-27",
            "observed_at": "2026-11-28T14:00:00+08:00",
            "code_ifind": "000032.SZ",
            "code_qlib": "SZ000032",
            "stock_name": "深桑达A",
            "concept_id": "001042_302035",
            "concept_name": "人工智能",
        }
    ]


def test_classify_stock_pool_keeps_multilabel_and_unmatched():
    pools = {
        "A": _pool(
            [
                ("2026/11/27", "000001.SZ", "平安银行"),
                ("2026/11/27", "600000.SH", "浦发银行"),
            ]
        ),
        "B": _pool([("2026/11/27", "000001.SZ", "平安银行")]),
    }

    def fetcher(reportname, *, functionpara, outputpara):
        return pools[functionpara["blockname"]]

    result = classify_stock_pool(
        ["000001.SZ", "SH600000", "000003.SZ"],
        [ConceptSpec("概念A", "A"), ConceptSpec("概念B", "B")],
        "2026-11-27",
        observed_at="2026-11-28T14:00:00+08:00",
        fetcher=fetcher,
    )

    assert result[["code_ifind", "concept_name"]].astype(object).where(
        pd.notna(result[["code_ifind", "concept_name"]]), None
    ).to_dict("records") == [
        {"code_ifind": "000001.SZ", "concept_name": "概念A"},
        {"code_ifind": "000001.SZ", "concept_name": "概念B"},
        {"code_ifind": "000003.SZ", "concept_name": None},
        {"code_ifind": "600000.SH", "concept_name": "概念A"},
    ]


def test_classify_stock_pool_rejects_duplicate_concept_ids_before_fetch():
    fetched = False

    def fetcher(*args, **kwargs):
        nonlocal fetched
        fetched = True
        return pd.DataFrame()

    with pytest.raises(ValueError, match="重复概念 ID"):
        classify_stock_pool(
            ["000001.SZ"],
            [ConceptSpec("概念A", "A"), ConceptSpec("概念A别名", "A")],
            "2026-11-27",
            fetcher=fetcher,
        )

    assert fetched is False


def test_fetch_concept_snapshot_rejects_missing_required_fields():
    def fetcher(*args, **kwargs):
        return pd.DataFrame({"p03291_f002": ["000001.SZ"]})

    with pytest.raises(IfindError, match="缺少字段"):
        fetch_concept_snapshot(
            ConceptSpec("概念A", "A"),
            "2026-11-27",
            fetcher=fetcher,
        )


@pytest.mark.parametrize(
    ("stock_code", "query_date", "message"),
    [
        ("000001.SZ", "2026/11/27", "查询日期"),
        ("BAD", "2026-11-27", "股票代码"),
    ],
)
def test_classify_stock_pool_rejects_invalid_inputs(stock_code, query_date, message):
    with pytest.raises(ValueError, match=message):
        classify_stock_pool(
            [stock_code],
            [ConceptSpec("概念A", "A")],
            query_date,
            fetcher=lambda *args, **kwargs: pd.DataFrame(),
        )
