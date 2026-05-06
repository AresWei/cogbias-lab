"""Tests for the token accountant."""

import json
import time
from pathlib import Path

from cogbias_lab.utils.token_accountant import TokenAccountant, TokenLedgerEntry


def _make_entry(role="subject", in_tok=100, out_tok=200, condition="control") -> TokenLedgerEntry:
    return TokenLedgerEntry(
        timestamp=time.time(),
        experiment_id="exp-1",
        agent_role=role,
        persona_id="p-001",
        bias_condition=condition,
        model="claude-sonnet-4-6",
        input_tokens=in_tok,
        output_tokens=out_tok,
    )


def test_total_tokens_aggregates_correctly():
    acc = TokenAccountant()
    acc.record(_make_entry(in_tok=100, out_tok=200))
    acc.record(_make_entry(in_tok=50, out_tok=75))
    assert acc.total_tokens == 100 + 200 + 50 + 75


def test_total_cost_aggregates_correctly():
    acc = TokenAccountant()
    acc.record(_make_entry(in_tok=1_000_000, out_tok=0))
    # 1M input @ $3 = $3
    assert abs(acc.total_cost_usd - 3.0) < 1e-6


def test_summary_by_role():
    acc = TokenAccountant()
    acc.record(_make_entry(role="subject", in_tok=100, out_tok=100))
    acc.record(_make_entry(role="subject", in_tok=200, out_tok=100))
    acc.record(_make_entry(role="judge", in_tok=50, out_tok=20))
    summary = acc.summary_by("agent_role")
    assert summary["subject"]["calls"] == 2
    assert summary["subject"]["input_tokens"] == 300
    assert summary["judge"]["calls"] == 1


def test_log_file_is_written(tmp_path: Path):
    log = tmp_path / "ledger.jsonl"
    acc = TokenAccountant(log_path=log)
    acc.record(_make_entry())
    acc.record(_make_entry(role="judge"))
    lines = log.read_text().strip().split("\n")
    assert len(lines) == 2
    parsed = [json.loads(line) for line in lines]
    assert parsed[0]["agent_role"] == "subject"
    assert parsed[1]["agent_role"] == "judge"


def test_report_runs_without_error():
    acc = TokenAccountant()
    acc.record(_make_entry())
    report = acc.report()
    assert "TOKEN LEDGER" in report
    assert "subject" in report
