from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from qlib_ifind_beta.data.concepts import ConceptSpec, parse_concept_arg
from scripts.snapshot_concepts import main


def test_parse_concept_arg_splits_name_and_reviewed_id():
    assert parse_concept_arg("人工智能=001042_302035") == ConceptSpec(
        "人工智能", "001042_302035"
    )


@pytest.mark.parametrize("value", ["人工智能", "=001042_302035", "人工智能="])
def test_parse_concept_arg_rejects_incomplete_value(value):
    with pytest.raises(ValueError, match="名称=板块ID"):
        parse_concept_arg(value)


def test_main_writes_snapshot_and_prints_coverage(tmp_path, capsys):
    output = tmp_path / "concepts" / "snapshot.csv"
    calls = []

    def classifier(stock_codes, concepts, query_date, *, observed_at=None):
        calls.append((stock_codes, concepts, query_date, observed_at))
        return pd.DataFrame(
            [
                {
                    "query_date": "2026-11-27",
                    "observed_at": "2026-11-28T14:00:00+08:00",
                    "code_ifind": "000001.SZ",
                    "code_qlib": "SZ000001",
                    "stock_name": "平安银行",
                    "concept_id": "A",
                    "concept_name": "概念A",
                },
                {
                    "query_date": "2026-11-27",
                    "observed_at": "2026-11-28T14:00:00+08:00",
                    "code_ifind": "000001.SZ",
                    "code_qlib": "SZ000001",
                    "stock_name": "平安银行",
                    "concept_id": "B",
                    "concept_name": "概念B",
                },
                {
                    "query_date": "2026-11-27",
                    "observed_at": "2026-11-28T14:00:00+08:00",
                    "code_ifind": "000003.SZ",
                    "code_qlib": "SZ000003",
                    "stock_name": pd.NA,
                    "concept_id": pd.NA,
                    "concept_name": pd.NA,
                },
            ]
        )

    exit_code = main(
        [
            "--query-date",
            "2026-11-27",
            "--observed-at",
            "2026-11-28T14:00:00+08:00",
            "--concept",
            "概念A=A",
            "--concept",
            "概念B=B",
            "--stock-code",
            "000001.SZ",
            "--stock-code",
            "000003.SZ",
            "--output",
            str(output),
        ],
        classifier=classifier,
    )

    assert exit_code == 0
    assert calls == [
        (
            ["000001.SZ", "000003.SZ"],
            [ConceptSpec("概念A", "A"), ConceptSpec("概念B", "B")],
            "2026-11-27",
            "2026-11-28T14:00:00+08:00",
        )
    ]
    saved = pd.read_csv(output)
    assert saved.shape == (3, 7)
    assert capsys.readouterr().out.strip() == (
        f"stocks=2 matched=1 unmatched=1 labels=2 output={output}"
    )


def test_script_can_run_directly_from_repository_root():
    repository = Path(__file__).resolve().parents[1]

    completed = subprocess.run(
        [sys.executable, "scripts/snapshot_concepts.py", "--help"],
        cwd=repository,
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert "data_pool/p03291" in completed.stdout
