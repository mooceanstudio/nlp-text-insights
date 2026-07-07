import json

import pytest

from nlp_insights.cli import main


def test_cli_text_output(capsys, tmp_path):
    f = tmp_path / "doc.txt"
    f.write_text("I love this wonderful product. It works perfectly.")
    code = main(["analyze", str(f)])
    out = capsys.readouterr().out
    assert code == 0
    assert "TEXT ANALYSIS REPORT" in out
    assert "SENTIMENT" in out


def test_cli_json_output(capsys, tmp_path):
    f = tmp_path / "doc.txt"
    f.write_text("Solar and wind power are growing quickly worldwide.")
    code = main(["analyze", str(f), "--format", "json"])
    out = capsys.readouterr().out
    assert code == 0
    parsed = json.loads(out)
    assert "sentiment" in parsed
    assert "keywords" in parsed


def test_cli_stdin(monkeypatch, capsys):
    import io

    monkeypatch.setattr("sys.stdin", io.StringIO("A short but pleasant note."))
    code = main(["analyze", "-"])
    assert code == 0
    assert "REPORT" in capsys.readouterr().out


def test_cli_missing_file(capsys):
    code = main(["analyze", "/nonexistent/path.txt"])
    err = capsys.readouterr().err
    assert code == 2
    assert "file not found" in err


def test_cli_empty_input(capsys, tmp_path):
    f = tmp_path / "empty.txt"
    f.write_text("   \n  ")
    code = main(["analyze", str(f)])
    assert code == 1
    assert "no text" in capsys.readouterr().err


def test_cli_output_file(capsys, tmp_path):
    src = tmp_path / "doc.txt"
    src.write_text("A decent, readable sample sentence for testing.")
    dst = tmp_path / "report.txt"
    code = main(["analyze", str(src), "-o", str(dst)])
    assert code == 0
    assert dst.exists()
    assert "REPORT" in dst.read_text()


def test_cli_keyword_count(capsys, tmp_path):
    f = tmp_path / "doc.txt"
    f.write_text(
        "Solar power grows. Wind power grows. Energy costs fall. "
        "Clean energy expands rapidly across many countries worldwide."
    )
    code = main(["analyze", str(f), "--format", "json", "--keywords", "3"])
    parsed = json.loads(capsys.readouterr().out)
    assert code == 0
    assert len(parsed["keywords"]) <= 3


def test_cli_requires_subcommand():
    with pytest.raises(SystemExit):
        main([])
