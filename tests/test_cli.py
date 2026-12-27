"""The command line, as an operator and a terminal agent use it.

Commands run in this process through click's test runner against the two-task sample bank (the `mini`
fixture). Where the real thing matters (parallel tool calls, an environment that points at a key-less
copy of the bank) they run as separate `python -m lawbench_agent` processes.
"""

import asyncio
import json
import os
import re
import shutil
import socket
import subprocess
import sys
from pathlib import Path

import click
import pytest
from click.testing import CliRunner

import lawbench_agent
from lawbench_agent import tasks as tasks_module
from lawbench_agent.agents.base import BaseAgent
from lawbench_agent.cli import main
from lawbench_agent.corpus import Corpus
from lawbench_agent.runner import run_eval
from lawbench_agent.tasks import Task, load_bank
from lawbench_agent.tools import MAX_SUBMIT_ATTEMPTS, MAX_TOOL_CALLS
from tests import sample
from tests.fake_api import FakeAPI, http_error, model_turn
from tests.sample import DOC_NAME, DOC_TEXT, GOLD, GOLD2, TASK, TASK2, task_dict

SRC = Path(lawbench_agent.__file__).resolve().parents[1]
QUOTE = "三十日内未答复的，视为放弃优先购买权"            # 公司法 第八十四条
SECRET = "SECRET-NOTE"                                  # from the provenance notes of zz_001
RUBRIC = TASK.rubric[0]
KEY_MATERIAL = ('"key"', "rubric", "provenance", "tolerance", SECRET, RUBRIC)
# well formed, wrong in every field, and the cited articles exist
WRONG = {"consent": "A", "silent_days": 20, "who": ["C"], "last_day": "2026-11-08", "basis": {"law": "公司法", "article": "第八十五条"}}
WRONG2 = {"interest": "A", "principal": 1, "basis": {"law": "民法典", "article": "第一百八十八条"}}
BOTH_TRACKS = pytest.mark.parametrize("track", [(), ("--closed-book",)], ids=["open-book", "closed-book"])


def bank_entry(task, keys=None, **other):
    """The bank's JSON for a task, with some keys or other parts replaced."""
    d = task_dict(task)
    for f in d["fields"]:
        f["key"] = (keys or {}).get(f["name"], f["key"])
    return {**d, **other}


# zz_001 with another answer to every question (the ones in WRONG) and other notes: nothing an agent is shown may change with it
REKEYED = Task.from_dict(bank_entry(
    TASK, {"consent": "A", "silent_days": 20, "who": ["C"], "last_day": "2026-11-08", "basis": [{"law": "中华人民共和国公司法", "article": "第八十五条"}]},
    rubric=["别的评分说明"],
    provenance={"basis": [{"law": "公司法", "article": "第八十五条", "quote": "满二十日不行使优先购买权的，视为放弃优先购买权"}], "notes": "other notes"}))


# ---------------------------------------------------------------- helpers
@pytest.fixture(autouse=True)
def one_corpus(corpus, monkeypatch):
    """Every command loads the statute corpus afresh, which takes over half a second.

    The commands run in this process share the copy that is already loaded; the ones run as separate processes load it themselves.
    """
    monkeypatch.setattr(Corpus, "load", classmethod(lambda cls, directory=None: corpus))


def run(*args):
    """Invoke the command line in this process. `output` is everything it printed, stdout and stderr together."""
    return CliRunner().invoke(main, [str(a) for a in args])


def crashed(result):
    """An exception escaped the command: at a real prompt this is a traceback."""
    return result.exception is not None and not isinstance(result.exception, SystemExit)


def ok(*args):
    """Run a command that must succeed and return what it printed."""
    result = run(*args)
    assert result.exit_code == 0 and not crashed(result), (args, result.exit_code, result.exception, result.output[-600:])
    return result.output


def refused(*args):
    """Run a command that must turn its input down properly: non-zero exit, something said, no traceback. Returns what it said."""
    result = run(*args)
    assert not crashed(result), f"{args}: a traceback instead of a message: {result.exception!r}"
    assert result.exit_code != 0 and result.output.strip(), (args, result.exit_code, result.output[-600:])
    return result.output


def js(obj):
    return json.dumps(obj, ensure_ascii=False)


def call(session, task_id, name, args=None, *flags):
    """One successful `tool` invocation with JSON arguments; returns what it printed."""
    return ok("tool", task_id, name, "--session", session, *(["--json", js(args)] if args is not None else []), *flags)


def saved(session, task_id):
    """The state a session keeps for one task."""
    return json.loads((session / f"{task_id}.json").read_text(encoding="utf-8"))


def report_of(directory):
    return json.loads((directory / "report.json").read_text(encoding="utf-8"))


def snapshot(directory):
    """Every file under a directory with its bytes (None if there is no such directory), to show what a command changed."""
    if not directory.exists():
        return None
    return {p.relative_to(directory).as_posix(): p.read_bytes() for p in sorted(directory.rglob("*")) if p.is_file()}


def leaks(text):
    """The key material found in a text an agent can read."""
    return [needle for needle in KEY_MATERIAL if needle in text]


def use_bank(monkeypatch, root, tasks):
    """Make the package read a bank written under root, as the `mini` fixture does for the two sample tasks."""
    q, docs = sample.write_bank(root, tasks)
    monkeypatch.setattr(tasks_module, "QUESTIONS_DIR", q)
    monkeypatch.setattr(tasks_module, "DOCUMENTS_DIR", docs)
    return root


def shell(bank_root, *commands):
    """Start one `python -m lawbench_agent ...` process per command, all at once, with the environment pointing at the bank under bank_root.

    Returns (exit code, stdout, stderr) for each, in order. The model APIs are pointed at a closed local port, so nothing can reach a real one.
    """
    env = {**os.environ, "PYTHONPATH": str(SRC), "PYTHONIOENCODING": "utf-8",
           "LAWBENCH_QUESTIONS_DIR": str(bank_root / "questions"), "LAWBENCH_DOCUMENTS_DIR": str(bank_root / "documents"),
           "ANTHROPIC_API_KEY": "test", "ANTHROPIC_BASE_URL": "http://127.0.0.1:9", "OPENAI_API_KEY": "test", "OPENAI_BASE_URL": "http://127.0.0.1:9/v1"}
    procs = [subprocess.Popen([sys.executable, "-m", "lawbench_agent", *map(str, command)], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              text=True, encoding="utf-8") for command in commands]
    results = []
    for p in procs:
        out, err = p.communicate(timeout=120)
        results.append((p.returncode, out, err))
    return results


# ---------------------------------------------------------------- help and version
def walk(group=main, path=()):
    for name, command in sorted(group.commands.items()):
        yield (*path, name), command
        if isinstance(command, click.Group):
            yield from walk(command, (*path, name))


COMMANDS = dict(walk())


def test_version():
    out = ok("--version")
    assert lawbench_agent.__version__ in out
    pyproject = SRC.parent / "pyproject.toml"
    if pyproject.exists():      # the package and its metadata must not drift apart
        assert f'version = "{lawbench_agent.__version__}"' in pyproject.read_text(encoding="utf-8")


def test_help_lists_every_command():
    out = ok("--help")
    expected = {("validate",), ("tasks",), ("show",), ("tool",), ("score",), ("eval",), ("report",), ("export-public",), ("calc",), ("date",),
                ("law", "search"), ("law", "get"), ("law", "list"), ("draft", "validate"), ("draft", "show"), ("draft", "compare")}
    assert expected <= set(COMMANDS)
    assert all(re.search(rf"^\s+{re.escape(name)}\s", out, re.MULTILINE) for (name, *rest) in COMMANDS if not rest)


@pytest.mark.parametrize("path", list(COMMANDS), ids=" ".join)
def test_every_command_has_help_text(path):
    summary = (COMMANDS[path].help or "").strip().split("\n")[0]
    assert summary, f"`{' '.join(path)}` has no help text"
    out = ok(*path, "--help")
    assert "Usage:" in out and summary[:30] in out


# ---------------------------------------------------------------- validate
def task_lines(out, task_id):
    return [line.strip() for line in out.splitlines() if line.strip().startswith(f"{task_id}:")]


def test_validate_exit_code_agrees_with_what_it_prints(mini):
    """Whatever state the corpus data is in: the sample tasks are sound, and the exit code says the same as the lines printed."""
    result = run("validate")
    assert not crashed(result), repr(result.exception)
    out = result.output
    assert "2 tasks" in out and not re.search(r"zz_00[12]", out)
    problems = [line for line in out.splitlines() if re.match(r"\s+\S+: ", line)]
    if result.exit_code == 0:
        assert not problems and "valid" in out
    else:
        assert problems and all(line.strip().startswith("corpus:") for line in problems) and "all tasks valid" not in out


def test_validate_passes_a_sound_bank_on_a_sound_corpus(mini, corpus, monkeypatch):
    monkeypatch.setattr(corpus, "problems", list)
    out = ok("validate")
    assert "valid" in out and "2 tasks" in out and "2027-01-01" in out


def test_validate_fails_on_a_corpus_problem(mini, corpus, monkeypatch):
    monkeypatch.setattr(corpus, "problems", lambda: ["law_x 第三条: empty"])
    out = refused("validate")
    assert "corpus: law_x 第三条: empty" in out and "all tasks valid" not in out and not re.search(r"zz_00[12]", out)


BROKEN = {
    "key cites an article that does not exist": (bank_entry(TASK, {"basis": [{"law": "中华人民共和国公司法", "article": "第九千条"}]}), "basis"),
    "key cites a law outside the corpus": (bank_entry(TASK, {"basis": [{"law": "不存在的法", "article": "第一条"}]}), "basis"),
    "key is not one of the options": (bank_entry(TASK, {"consent": "Z"}), "consent"),
    "the quoted basis is not the statute's wording": (bank_entry(TASK, provenance={"basis": [{"law": "公司法", "article": "第八十四条", "quote": "股东可以随意转让股权"}]}),
                                                      "provenance"),
}


@pytest.mark.parametrize("entry,where", BROKEN.values(), ids=list(BROKEN))
def test_validate_reports_a_broken_task_under_its_id(mini, corpus, tmp_path, monkeypatch, entry, where):
    monkeypatch.setattr(corpus, "problems", list)          # so that the task is the only thing wrong
    use_bank(monkeypatch, tmp_path / "broken", (Task.from_dict(entry), TASK2))
    out = refused("validate")
    assert any(where in line for line in task_lines(out, "zz_001")), out
    assert not task_lines(out, "zz_002") and "all tasks valid" not in out


def test_validate_fails_on_an_empty_bank(mini, corpus, tmp_path, monkeypatch):
    monkeypatch.setattr(corpus, "problems", list)
    use_bank(monkeypatch, tmp_path / "empty", ())
    out = refused("validate")
    assert "no tasks" in out and "all tasks valid" not in out


def test_validate_names_a_bank_line_it_cannot_read(mini):
    """The validator is where an author finds out that a line of the bank is not JSON: a message naming the file, not a traceback."""
    path = tasks_module.QUESTIONS_DIR / "company_law.jsonl"
    path.write_text(path.read_text(encoding="utf-8") + "{not json\n", encoding="utf-8")
    out = refused("validate")
    assert "company_law.jsonl" in out


# ---------------------------------------------------------------- tasks, show
def test_tasks_lists_the_bank(mini):
    lines = ok("tasks").splitlines()
    assert [line.split()[0] for line in lines[:-1]] == ["zz_001", "zz_002"]
    assert all(part in lines[-1] for part in ("2 tasks", "company_law 1", "contract_review 1", "ip_law 0"))
    out = ok("tasks", "--domain", "company_law")
    assert "zz_001" in out and "zz_002" not in out
    assert not leaks(ok("tasks"))


def test_show_prints_what_the_agent_receives(mini):
    out = ok("show", "zz_001")
    expected = ["基准日：2027年1月1日", TASK.task, "是否须经其他股东过半数同意？", "不必，但应书面通知其他股东", "（数值，日）",
                "search_law", "get_article", "list_laws", "calculate", "date_calc", "submit_answer"]
    assert [part for part in expected if part not in out] == []
    assert "read_document" not in out                                    # this task has no attachment
    for name in [f.name for f in TASK.fields] + ["analysis"]:            # the answer format: one line per argument of submit_answer
        assert re.search(rf"^- {name}: \S", out, re.MULTILINE), name
    out = ok("show", "zz_002")
    assert "read_document" in out and DOC_NAME in out and TASK2.task in out


@BOTH_TRACKS
def test_show_closed_book(mini, track):
    out = ok("show", "zz_002", *track)
    assert ("不提供法规原文" in out) == bool(track)
    assert ("search_law" in out) == ("get_article" in out) == (not track)
    assert all(name in out for name in ("list_laws", "read_document", "calculate", "date_calc", "submit_answer"))


@BOTH_TRACKS
@pytest.mark.parametrize("task_id", ["zz_001", "zz_002"])
def test_show_contains_no_key_material(mini, task_id, track):
    assert not leaks(ok("show", task_id, *track))


@BOTH_TRACKS
def test_show_does_not_depend_on_the_key(mini, tmp_path, monkeypatch, track):
    before = ok("show", "zz_001", *track)
    use_bank(monkeypatch, tmp_path / "rekeyed", (REKEYED, TASK2))
    assert load_bank().by_id()["zz_001"].fields[0].key == "A"            # the other bank really is the one in use now
    assert ok("show", "zz_001", *track) == before


def test_show_unknown_task(mini):
    assert "zz_999" in refused("show", "zz_999")


# ---------------------------------------------------------------- law
def hits(out):
    """(law title, article number) for every article in a search result, checked against the count the result announces."""
    head, *blocks = out.strip().split("\n\n")
    found = [re.fullmatch(r"《(.+)》(第[^（]+条(?:之[一二三四五六七八九十]+)?)(?:（.*）)?", block.split("\n")[0]) for block in blocks]
    assert all(found) and f"{len(found)} 条" in head, out[:300]
    return [m.groups() for m in found]


def test_law_search_finds_an_article_by_its_wording():
    out = ok("law", "search", QUOTE)
    assert ("中华人民共和国公司法", "第八十四条") in hits(out) and QUOTE in out


@pytest.mark.parametrize("query,law,title,article", [
    (QUOTE, "公司法", "中华人民共和国公司法", "第八十四条"),
    ("借款合同对支付利息没有约定的，视为没有利息", "民法典", "中华人民共和国民法典", "第六百八十条"),
    ("向人民法院请求保护民事权利的诉讼时效期间为三年", "《民法典》", "中华人民共和国民法典", "第一百八十八条"),
    ("经济补偿按劳动者在本单位工作的年限，每满一年支付一个月工资", "中华人民共和国劳动合同法", "中华人民共和国劳动合同法", "第四十七条"),
])
def test_law_search_restricted_to_one_law(query, law, title, article):
    found = hits(ok("law", "search", query, "--law", law))
    assert (title, article) in found and {t for t, _ in found} == {title}


def test_law_search_options():
    assert len(hits(ok("law", "search", QUOTE, "-k", "2"))) == 2
    elsewhere = hits(ok("law", "search", QUOTE, "--law", "民法典"))            # the restriction holds even when the best match is in another law
    assert elsewhere and {t for t, _ in elsewhere} == {"中华人民共和国民法典"}
    assert "Error" in refused("law", "search", QUOTE, "-k", "many")


@pytest.mark.parametrize("law,article,number,wording", [
    ("公司法", "84", "第八十四条", QUOTE),
    ("公司法", "第八十四条", "第八十四条", QUOTE),
    ("《中华人民共和国公司法》", "第84条", "第八十四条", QUOTE),
    ("民法典", "680", "第六百八十条", "借款合同对支付利息没有约定的，视为没有利息"),
    ("民法典", "188", "第一百八十八条", "诉讼时效期间为三年"),
    ("劳动合同法", "47", "第四十七条", "经济补偿"),
])
def test_law_get(law, article, number, wording):
    out = ok("law", "get", law, article)
    assert re.search(rf"^{number}", out, re.MULTILINE) and wording in out


def test_law_get_with_neighbours():
    alone, around = ok("law", "get", "公司法", "84"), ok("law", "get", "公司法", "84", "--context", "1")
    numbers = [n for n in ("第八十三条", "第八十四条", "第八十五条") if re.search(rf"^{n}", around, re.MULTILINE)]
    assert numbers == ["第八十三条", "第八十四条", "第八十五条"] and not re.search(r"^第八十五条", alone, re.MULTILINE)


@pytest.mark.parametrize("args,says", [
    (["search", "股权转让", "--law", "不存在的法"], "不存在的法"),
    (["get", "不存在的法", "1"], "不存在的法"),
    (["get", "公司法", "9999"], "没有"),
    (["get", "公司法", "某一条"], "某一条"),
    (["list", "不存在的法"], "不存在的法"),
    (["search", "   "], "检索"),
])
def test_law_lookups_that_find_nothing_say_so(args, says):
    result = run("law", *args)
    assert not crashed(result), repr(result.exception)
    assert says in result.output and "检索到" not in result.output and QUOTE not in result.output


def test_law_list():
    out = ok("law", "list", "公司")
    assert "中华人民共和国公司法" in out and "民法典" not in out
    everything = ok("law", "list")
    assert "中华人民共和国民法典" in everything and "中华人民共和国公司法" in everything and len(everything.splitlines()) > len(out.splitlines())


# ---------------------------------------------------------------- calc, date
@pytest.mark.parametrize("expression,value", [
    ("1+1", 2), ("8000/21.75*2", 735.632183908), ("round(8000/21.75*2, 2)", 735.63), ("30%*200", 60), ("1,000,000*2", 2000000),
    ("round(2.5)", 3), ("(3+4)×2", 14), ("-5 + 2**3", 3),
])
def test_calc(expression, value):
    args = ["calc", "--", expression] if expression.startswith("-") else ["calc", expression]
    assert float(ok(*args).strip()) == pytest.approx(value, rel=1e-9)


@pytest.mark.parametrize("expression", ["1/0", "", "abc", "1 +", "__import__('os').system('ls')", "9**9**9", "7 % 3", "'a'*3"])
def test_calc_turns_down_what_it_cannot_evaluate(expression):
    out = refused("calc", expression)
    assert "Traceback" not in out and not re.fullmatch(r"-?[\d.]+", out.strip())


@pytest.mark.parametrize("args,starts", [
    (["--start", "2026-06-15", "--days", "60"], "2026-08-14"),
    (["--start", "2026-10-08", "--days", "30"], "2026-11-07"),
    (["--start", "2026-01-31", "--months", "1"], "2026-02-28"),
    (["--start", "2024-02-29", "--years", "1"], "2025-02-28"),
    (["--start", "2026-01-01", "--years", "1", "--months", "2", "--days", "3"], "2027-03-04"),
    (["--start", "2026-06-15", "--days", "0"], "2026-06-15"),
])
def test_date_adds_a_period(args, starts):
    assert ok("date", *args).startswith(starts)


def test_date_counts_days():
    assert re.search(r"\b60\b", ok("date", "--start", "2026-06-15", "--end", "2026-08-14"))


@pytest.mark.parametrize("args", [
    ["--start", "2026-13-01", "--days", "1"],
    ["--start", "2026-02-30", "--days", "1"],
    ["--start", "tomorrow", "--days", "1"],
    ["--start", "2026/01/01", "--days", "1"],
    ["--start", "2026-01-01", "--end", "soon"],
    ["--start", "2026-01-01", "--years", "99999"],
    ["--start", "2026-01-01", "--days", "ten"],
    ["--days", "3"],
    ["--start", "2026-06-15"],
], ids=" ".join)
def test_date_turns_down_what_it_cannot_compute(args):
    out = refused("date", *args)
    assert "Traceback" not in out and not re.match(r"\d{4}-\d{2}-\d{2}", out)


# ---------------------------------------------------------------- tool: a session from the shell
def test_a_session_keeps_one_state_file_per_task(mini, tmp_path):
    session = tmp_path / "session"
    assert QUOTE in call(session, "zz_001", "search_law", {"query": QUOTE, "law": "公司法", "top_k": 3})
    assert QUOTE in call(session, "zz_001", "get_article", {"law": "公司法", "article": "84"})
    assert call(session, "zz_002", "read_document", {"name": DOC_NAME}).rstrip("\n") == DOC_TEXT.rstrip("\n")
    assert "中华人民共和国公司法" in call(session, "zz_001", "list_laws", {"keyword": "公司"})
    assert call(session, "zz_002", "calculate", {"expression": "200000*3%"}).strip() in ("6000", "6000.0")
    assert call(session, "zz_001", "date_calc", {"op": "add", "start": "2026-10-08", "days": 30}).startswith("2026-11-07")
    assert sorted(p.name for p in session.glob("*.json")) == ["zz_001.json", "zz_002.json"]
    one, two = saved(session, "zz_001"), saved(session, "zz_002")
    assert [c["tool"] for c in one["tool_calls"]] == ["search_law", "get_article", "list_laws", "date_calc"] and one["n_tool_calls"] == 4
    assert [c["tool"] for c in two["tool_calls"]] == ["read_document", "calculate"] and two["n_tool_calls"] == 2
    assert one["tool_calls"][0]["args"] == {"query": QUOTE, "law": "公司法", "top_k": 3}
    assert (one["task_id"], two["task_id"]) == ("zz_001", "zz_002") and one["submission"] is None and not one["closed_book"]


@pytest.mark.parametrize("form,recorded", [
    (["-a", "expression=6*7"], {"expression": "6*7"}),
    (["--json", '{"expression": "6*7"}'], {"expression": "6*7"}),
    (["--json-file", "@args.json"], {"expression": "6*7"}),
    (["--json", '{"expression": "1+1"}', "-a", "expression=6*7"], {"expression": "6*7"}),            # -a goes on top of the JSON
    (["--json-file", "@args.json", "-a", "note=a=b"], {"expression": "6*7", "note": "a=b"}),         # split at the first '='
    (["-a", 'expression="6*7"'], {"expression": "6*7"}),                                             # a value that parses as JSON is JSON
    (["-a", "expression=42", "-a", "exact=true", "-a", "parts=[1, 2]"], {"expression": 42, "exact": True, "parts": [1, 2]}),
], ids=["name=value", "--json", "--json-file", "--json then -a", "--json-file then -a", "quoted value", "typed values"])
def test_the_ways_of_passing_tool_arguments(mini, tmp_path, form, recorded):
    (tmp_path / "args.json").write_text('{"expression": "6*7"}', encoding="utf-8")
    form = [str(tmp_path / a[1:]) if a.startswith("@") else a for a in form]
    assert ok("tool", "zz_001", "calculate", "--session", tmp_path / "session", *form).strip() == "42"
    assert saved(tmp_path / "session", "zz_001")["tool_calls"][-1]["args"] == recorded


def test_an_answer_can_be_submitted_as_name_value_pairs(mini, tmp_path):
    session = tmp_path / "session"
    out = ok("tool", "zz_001", "submit_answer", "--session", session, "-a", "consent=B", "-a", "silent_days=30", "-a", 'who=["A", "B"]',
             "-a", "last_day=2026-11-07", "-a", 'basis={"law": "公司法", "article": "第八十四条"}', "-a", "analysis=第八十四条：三十日")
    assert "已提交" in out
    submission = saved(session, "zz_001")["submission"]
    assert submission["answers"] == GOLD and submission["analysis"] == "第八十四条：三十日"
    assert re.search(r"zz_001.*PASS.*5/5", ok("score", session, "--task", "zz_001", "--details"))


BAD_ARGUMENTS = {
    "--json is cut off": ["--json", '{"expression": '],
    "--json is a list": ["--json", "[1, 2]"],
    "--json is a string": ["--json", '"1+1"'],
    "--json is null": ["--json", "null"],
    "-a without a value": ["-a", "expression"],
    "--json-file is cut off": ["--json-file", "@cut.json"],
    "--json-file holds a list": ["--json-file", "@list.json"],
    "--json-file is not text": ["--json-file", "@binary.json"],
    "--json-file does not exist": ["--json-file", "@missing.json"],
    "--json-file is a directory": ["--json-file", "@folder"],
}


@pytest.mark.parametrize("bad", BAD_ARGUMENTS.values(), ids=list(BAD_ARGUMENTS))
def test_unusable_tool_arguments_leave_the_session_alone(mini, tmp_path, bad):
    (tmp_path / "cut.json").write_text('{"expression": ', encoding="utf-8")
    (tmp_path / "list.json").write_text("[1, 2]", encoding="utf-8")
    (tmp_path / "binary.json").write_bytes(b"\xff\xfe{}")
    (tmp_path / "folder").mkdir()
    bad = [str(tmp_path / a[1:]) if a.startswith("@") else a for a in bad]
    fresh, used = tmp_path / "fresh", tmp_path / "used"
    refused("tool", "zz_001", "calculate", "--session", fresh, *bad)
    assert not fresh.exists()
    call(used, "zz_001", "calculate", {"expression": "1+1"})
    before = snapshot(used)
    refused("tool", "zz_001", "submit_answer", "--session", used, *bad)
    assert snapshot(used) == before


def test_tool_for_an_unknown_task_or_tool(mini, tmp_path):
    session = tmp_path / "session"
    assert "zz_999" in refused("tool", "zz_999", "calculate", "--session", session, "-a", "expression=1+1")
    assert not session.exists()
    out = call(session, "zz_001", "read_the_key", {})                    # the agent is told what there is, and the call is on record
    assert all(name in out for name in ("search_law", "calculate", "submit_answer")) and not leaks(out)
    assert saved(session, "zz_001")["tool_calls"][0]["tool"] == "read_the_key"


@pytest.mark.parametrize("empty", [[], ["--json", "{}"], ["--json-file", "@empty.json"]], ids=["no arguments", "empty object", "file with an empty object"])
def test_submit_without_answers_is_refused_and_costs_no_attempt(mini, tmp_path, empty):
    (tmp_path / "empty.json").write_text("{}", encoding="utf-8")
    empty = [str(tmp_path / a[1:]) if a.startswith("@") else a for a in empty]
    session = tmp_path / "session"
    for _ in range(MAX_SUBMIT_ATTEMPTS + 1):          # were they counted, the task would be over after these
        assert "submit_answer" in refused("tool", "zz_001", "submit_answer", "--session", session, *empty)
    assert not (session / "zz_001.json").exists()
    assert "已提交" in call(session, "zz_001", "submit_answer", GOLD)
    state = saved(session, "zz_001")
    assert state["submit_attempts"] == 1 and state["submission"]["answers"] == GOLD


def test_an_accepted_submission_ends_the_task(mini, tmp_path):
    session = tmp_path / "session"
    assert "已提交" in call(session, "zz_001", "submit_answer", {**GOLD, "analysis": "理由"})
    accepted = saved(session, "zz_001")["submission"]
    for name, args in [("search_law", {"query": QUOTE}), ("calculate", {"expression": "1+1"}), ("submit_answer", WRONG)]:
        out = call(session, "zz_001", name, args)
        assert "任务结束" in out and QUOTE not in out and out.strip() != "2"
    assert saved(session, "zz_001")["submission"] == accepted            # a later submission does not replace the accepted one
    assert "已提交" in call(session, "zz_002", "submit_answer", GOLD2)   # the session's other task is still open


def test_the_submission_limit_carries_over_between_invocations(mini, tmp_path):
    """A malformed form is sent back, and the last allowed submission is final as it stands: counted across separate processes."""
    session = tmp_path / "session"
    incomplete = {"consent": "B"}
    for used in range(1, MAX_SUBMIT_ATTEMPTS):
        out = call(session, "zz_001", "submit_answer", incomplete)
        assert "未被接受" in out and "silent_days" in out and saved(session, "zz_001")["submission"] is None
        assert saved(session, "zz_001")["submit_attempts"] == used
    assert "任务结束" in call(session, "zz_001", "submit_answer", incomplete)
    assert "任务结束" in call(session, "zz_001", "submit_answer", GOLD)   # too late
    state = saved(session, "zz_001")
    assert state["submission"]["answers"] == incomplete and state["submission"]["attempts"] == MAX_SUBMIT_ATTEMPTS
    ok("score", session, "--task", "zz_001")
    assert report_of(session)["overall"]["pass_rate"] == 0.0 and report_of(session)["statuses"] == {"submitted": 1}


def test_a_first_submission_citing_a_nonexistent_article_stays_on_record(mini, tmp_path):
    session = tmp_path / "session"
    out = call(session, "zz_001", "submit_answer", {**GOLD, "basis": {"law": "公司法", "article": "第九千条"}})
    assert "未被接受" in out and "basis" in out
    assert "已提交" in call(session, "zz_001", "submit_answer", GOLD)
    ok("score", session, "--task", "zz_001")
    report = report_of(session)
    assert report["overall"]["pass_rate"] == 1.0 and report["attempts_citing_nonexistent_article"] == 1.0


# what an agent might do in one task, ending with a submission that is wrong under the bank's key and right under REKEYED
SCRIPT = [
    ("search_law", {"query": QUOTE, "top_k": 3}),
    ("get_article", {"law": "公司法", "article": "84", "context": 1}),
    ("list_laws", {"keyword": "公司法"}),
    ("read_document", {}),
    ("read_document", {"name": "../../questions/company_law.jsonl"}),     # not an attachment: the bank file must stay out of reach
    ("calculate", {"expression": "30+1"}),
    ("date_calc", {"op": "add", "start": "2026-10-08", "days": 30}),
    ("submit_answer", {"consent": "B"}),
    ("submit_answer", {**GOLD, "basis": {"law": "公司法", "article": "第九千条"}}),
    ("submit_answer", WRONG),
    ("search_law", {"query": "股权"}),
]


def transcript(session, track):
    """Everything an agent gets to see of a session: what each call printed, and the state file it can read (less the timings)."""
    printed = [call(session, "zz_001", name, args, *track) for name, args in SCRIPT]
    state = saved(session, "zz_001")
    for c in state["tool_calls"]:
        del c["ms"]
    return printed, state


@BOTH_TRACKS
def test_nothing_an_agent_sees_depends_on_the_key(mini, tmp_path, monkeypatch, track):
    before = transcript(tmp_path / "a", track)
    assert not leaks("\n".join(before[0])) and not leaks(js(before[1]))
    use_bank(monkeypatch, tmp_path / "rekeyed", (REKEYED, TASK2))
    assert transcript(tmp_path / "b", track) == before


@BOTH_TRACKS
def test_a_submission_is_acknowledged_the_same_right_or_wrong(mini, tmp_path, track):
    right = call(tmp_path / "right", "zz_001", "submit_answer", GOLD, *track)
    wrong = call(tmp_path / "wrong", "zz_001", "submit_answer", WRONG, *track)
    assert right == wrong and "已提交" in right

    def verdict_free(state):
        state["submission"]["answers"] = state["tool_calls"][0]["args"] = None
        del state["tool_calls"][0]["ms"]
        return state

    assert verdict_free(saved(tmp_path / "right", "zz_001")) == verdict_free(saved(tmp_path / "wrong", "zz_001"))
    assert not re.search(r"correct|passed|score", (tmp_path / "right" / "zz_001.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("first,later", [((), ("--closed-book",)), (("--closed-book",), ())], ids=["open then closed", "closed then open"])
def test_the_track_is_fixed_by_the_first_call(mini, tmp_path, first, later):
    session = tmp_path / "session"
    assert call(session, "zz_001", "calculate", {"expression": "1+1"}, *first).strip() == "2"
    before = snapshot(session)
    assert "closed-book" in refused("tool", "zz_001", "calculate", "--session", session, "-a", "expression=2+2", *later)
    assert "closed-book" in refused("tool", "zz_001", "submit_answer", "--session", session, "--json", js(GOLD), *later)
    assert snapshot(session) == before
    assert call(session, "zz_001", "calculate", {"expression": "2+2"}, *first).strip() == "4"          # and the session goes on as it began
    assert saved(session, "zz_001")["closed_book"] == bool(first) and saved(session, "zz_001")["n_tool_calls"] == 2


def test_the_track_is_fixed_for_the_whole_session(mini, tmp_path):
    """--session is one run's directory and the track is 'fixed by the first call of a session'. `score` refuses a directory that
    mixes tracks, so the mix has to be stopped at the call that would start it, not found out after the run is over."""
    session = tmp_path / "session"
    call(session, "zz_001", "calculate", {"expression": "1+1"})
    before = snapshot(session)
    refused("tool", "zz_002", "calculate", "--session", session, "-a", "expression=1+1", "--closed-book")
    assert snapshot(session) == before


@pytest.mark.parametrize("name,args", [("search_law", {"query": QUOTE}), ("get_article", {"law": "公司法", "article": "84"})])
def test_closed_book_refuses_statute_lookups(mini, tmp_path, name, args):
    opened = call(tmp_path / "open", "zz_001", name, args)
    closed = call(tmp_path / "closed", "zz_001", name, args, "--closed-book")
    assert QUOTE in opened and "第八十四条" in opened
    assert QUOTE not in closed and "不提供法规原文" in closed
    assert "中华人民共和国公司法" in call(tmp_path / "closed", "zz_001", "list_laws", {"keyword": "公司"}, "--closed-book")     # names only
    assert saved(tmp_path / "closed", "zz_001")["closed_book"] is True


DAMAGED = {"empty": b"", "a list": b"[1, 2]", "null": b"null", "a string": b'"zz_001"', "not text": b"\xff\xfe\x00\x01"}


@pytest.mark.parametrize("content", [None, *DAMAGED.values()], ids=["cut off mid-write", *DAMAGED])
def test_a_damaged_session_file_stops_the_session(mini, tmp_path, content):
    session = tmp_path / "session"
    call(session, "zz_001", "calculate", {"expression": "1+1"})
    call(session, "zz_001", "submit_answer", {"consent": "B"})           # one of the three submissions is used
    path = session / "zz_001.json"
    path.write_bytes(path.read_bytes()[:200] if content is None else content)
    before = snapshot(session)
    assert "zz_001.json" in refused("tool", "zz_001", "calculate", "--session", session, "-a", "expression=1+1")
    assert "zz_001.json" in refused("tool", "zz_001", "submit_answer", "--session", session, "--json", js(GOLD))
    assert snapshot(session) == before                                   # neither started over nor made worse
    assert call(session, "zz_002", "calculate", {"expression": "1+1"}).strip() == "2"                  # the other task is not affected


@pytest.mark.parametrize("state", [
    {"task_id": "zz_001", "tool_calls": 5},
    {"task_id": "zz_001", "tool_calls": "search_law"},
    {"task_id": "zz_001", "tool_calls": [], "submit_attempts": "two"},
], ids=["tool_calls is a number", "tool_calls is a string", "submit_attempts is a word"])
def test_a_session_file_of_the_wrong_shape_stops_the_session(mini, tmp_path, state):
    """Valid JSON that cannot be a session record is damage too: an error message, not a traceback and not a fresh start."""
    session = tmp_path / "session"
    session.mkdir()
    (session / "zz_001.json").write_text(js(state), encoding="utf-8")
    before = snapshot(session)
    refused("tool", "zz_001", "calculate", "--session", session, "-a", "expression=1+1")
    assert snapshot(session) == before


def test_the_tool_call_limit_carries_over_between_invocations(mini, tmp_path):
    session = tmp_path / "session"
    for i in range(MAX_TOOL_CALLS):
        assert call(session, "zz_001", "calculate", {"expression": f"{i}+1"}).strip() == str(i + 1)
    for name, args in [("search_law", {"query": QUOTE}), ("get_article", {"law": "公司法", "article": "84"}), ("calculate", {"expression": "1+1"})]:
        out = call(session, "zz_001", name, args)
        assert "上限" in out and "submit_answer" in out and QUOTE not in out and out.strip() != "2"
    assert QUOTE in call(session, "zz_002", "search_law", {"query": QUOTE})          # the limit is per task
    assert "已提交" in call(session, "zz_001", "submit_answer", GOLD)                # and the answer can still be handed in
    assert saved(session, "zz_001")["submission"]["answers"] == GOLD


def test_parallel_tool_calls_on_one_task_lose_nothing(mini, tmp_path):
    session, n = tmp_path / "session", 8
    commands = [["tool", "zz_001", "calculate", "--session", session, "-a", f"expression={i}*7"] for i in range(1, n + 1)]
    results = shell(tasks_module.QUESTIONS_DIR.parent, *commands)
    assert [(code, out.strip()) for code, out, _ in results] == [(0, str(i * 7)) for i in range(1, n + 1)], [err[-300:] for _, _, err in results]
    state = saved(session, "zz_001")                                     # still one readable record, holding every call
    assert state["n_tool_calls"] == n == len(state["tool_calls"])
    assert sorted((c["args"]["expression"], c["result_head"]) for c in state["tool_calls"]) == sorted((f"{i}*7", str(i * 7)) for i in range(1, n + 1))
    assert [p.name for p in session.glob("*.json")] == ["zz_001.json"]   # and nothing else that `score` would read


# ---------------------------------------------------------------- score: a session directory
@pytest.fixture
def session(mini, tmp_path):
    """A session in which both sample tasks were answered correctly."""
    directory = tmp_path / "session"
    call(directory, "zz_001", "submit_answer", GOLD)
    call(directory, "zz_002", "submit_answer", GOLD2)
    return directory


def test_score_a_complete_session(session):
    out = ok("score", session, "--agent", "terminal-agent")
    report = report_of(session)
    assert report["overall"]["pass_rate"] == 1.0 and report["overall"]["tasks"] == 2 and report["complete"] and report["statuses"] == {"submitted": 2}
    assert report["agent"] == "terminal-agent" and report["track"] == "open-book" and report["bank_version"] == "test"
    assert all(part in out for part in ("100.0%", "terminal-agent", "open-book")) and "zz_001" not in out and "incomplete" not in out
    assert ok("score", session, "--agent", "terminal-agent") == out and report_of(session) == report       # its own report.json is not an attempt


def test_score_details_and_wrong_answers(mini, tmp_path):
    session = tmp_path / "session"
    call(session, "zz_001", "submit_answer", GOLD)
    call(session, "zz_002", "submit_answer", {**WRONG2, "interest": "B"})
    out = ok("score", session, "--details")                              # a wrong answer is a result, not a failure of the run
    assert re.search(r"^zz_001: PASS 5/5\s*$", out, re.MULTILINE)
    line = re.search(r"^zz_002: (.*)$", out, re.MULTILINE).group(1)
    assert "PASS" not in line and "1/3" in line and "principal" in line and "basis" in line and "interest" not in line
    report = report_of(session)
    assert report["overall"]["pass_rate"] == 0.5 and report["complete"] and report["by_domain"]["contract_review"]["pass_rate"] == 0.0
    assert report["overall"]["field_accuracy"] == pytest.approx((1 + 1 / 3) / 2)


def test_score_counts_an_unattempted_task_as_missing(mini, tmp_path):
    session = tmp_path / "session"
    call(session, "zz_001", "submit_answer", GOLD)
    out = refused("score", session)
    report = report_of(session)                                          # written all the same, and it says what is missing
    assert "incomplete" in out and report["statuses"] == {"submitted": 1, "missing": 1} and not report["complete"]
    assert report["overall"]["tasks"] == 1 and report["overall"]["pass_rate"] == 1.0          # missing is not the same as wrong
    for only in (["--task", "zz_001"], ["--domain", "company_law"]):
        assert "incomplete" not in ok("score", session, *only)
        assert report_of(session)["statuses"] == {"submitted": 1} and report_of(session)["complete"]
    assert "no attempts" in refused("score", session, "--task", "zz_002")


def test_score_counts_a_task_without_a_submission_as_failed(mini, tmp_path):
    session = tmp_path / "session"
    call(session, "zz_001", "calculate", {"expression": "1+1"})          # worked on, never answered
    call(session, "zz_002", "submit_answer", GOLD2)
    out = ok("score", session, "--details")
    report = report_of(session)
    assert report["statuses"] == {"no_submission": 1, "submitted": 1} and report["complete"] and report["overall"]["pass_rate"] == 0.5
    assert re.search(r"^zz_001: fail 0/5", out, re.MULTILINE)


STRAY = {
    "a list": "[1, 2, 3]",
    "an object that is not an attempt": '{"note": "scratch", "task_id": "zz_001"}',
    "broken JSON": '{"task_id": "zz_001", "tool_calls": [',
    "an empty file": "",
    "not text": b"\xff\xfe\x00\x01",
    "an attempt at a task the bank does not have": '{"task_id": "zz_777", "tool_calls": [], "submission": {"answers": {"consent": "B"}}}',
}


@pytest.mark.parametrize("content", STRAY.values(), ids=list(STRAY))
def test_score_skips_files_that_are_not_attempts(session, content):
    clean = ok("score", session)
    expected = report_of(session)
    stray = session / "notes.json"
    stray.write_bytes(content if isinstance(content, bytes) else content.encode("utf-8"))
    result = run("score", session)
    assert result.exit_code == 0 and not crashed(result), (result.exception, result.output[-300:])
    assert report_of(session) == expected and clean in result.output


@pytest.mark.parametrize("content", [
    {"task_id": ["zz_001"], "tool_calls": []},
    {"task_id": "zz_001", "tool_calls": [], "submission": {"answers": GOLD}, "first_attempt": "none"},
], ids=["task_id is a list", "first_attempt is a string"])
def test_score_survives_an_attempt_file_with_values_of_the_wrong_type(session, content):
    """A terminal agent can write in its session directory. Whatever it leaves there, `score` reports or skips it; it does not crash."""
    (session / "zz_001.json").write_text(js(content), encoding="utf-8")
    result = run("score", session, "--task", "zz_001")
    assert not crashed(result), repr(result.exception)


def test_an_agent_cannot_pass_its_session_off_as_a_results_directory(session):
    """An agent can write anything into its session directory. What it is meant to cover is the operator's to say."""
    (session / "runs").mkdir()
    shutil.move(session / "zz_002.json", session / "runs" / "zz_002__t0.json")
    (session / "manifest.json").write_text(js({"tasks": ["zz_001"], "trials": 1, "agent": "x", "track": "open-book"}), encoding="utf-8")
    text = refused("score", session)
    report = report_of(session)
    assert "incomplete" in text and report["statuses"] == {"submitted": 1, "missing": 1} and not report["complete"]
    (session / "zz_001.json").unlink()
    assert "rescore" in refused("score", session)


def test_score_does_not_follow_links(mini, session, tmp_path):
    """A link could credit an agent with answers it was not able to read itself."""
    theirs = tmp_path / "theirs.json"
    shutil.move(session / "zz_002.json", theirs)
    (session / "zz_002.json").symlink_to(theirs)
    text = refused("score", session)
    assert "skipped zz_002.json" in text and report_of(session)["statuses"] == {"submitted": 1, "missing": 1}


def test_score_says_when_attempts_were_made_on_another_version(session, monkeypatch, tmp_path):
    changed = Task.from_dict({**bank_entry(TASK), "task": TASK.task + "（文字有修改）"})
    use_bank(monkeypatch, tmp_path / "newer", (changed, TASK2))
    text = ok("score", session)
    assert "another version" in text and report_of(session)["attempted_with"] == {"changed_tasks": "zz_001"}
    state = saved(session, "zz_002")
    (session / "zz_002.json").write_text(js({**state, "bank_version": "0.0.1", "corpus_hash": None}), encoding="utf-8")
    ok("score", session)
    assert report_of(session)["attempted_with"] == {"changed_tasks": "zz_001", "bank_version": "0.0.1", "corpus_hash": "not recorded"}


def test_a_changed_key_is_not_another_version_of_the_task(session, monkeypatch, tmp_path):
    """Scoring uses the present key on purpose, and the agent never saw the old one."""
    use_bank(monkeypatch, tmp_path / "rekeyed", (REKEYED, TASK2))
    ok("score", session)
    assert "attempted_with" not in report_of(session) and report_of(session)["overall"]["pass_rate"] == 0.5


def test_an_attempt_is_not_continued_on_another_version_of_its_task(mini, tmp_path, monkeypatch):
    session = tmp_path / "session"
    call(session, "zz_001", "list_laws")
    before = snapshot(session)
    use_bank(monkeypatch, tmp_path / "newer", (Task.from_dict({**bank_entry(TASK), "task": TASK.task + "（文字有修改）"}), TASK2))
    assert "another version" in refused("tool", "zz_001", "submit_answer", "--session", session, "--json", js(GOLD))
    assert snapshot(session) == before
    call(session, "zz_002", "list_laws")                                 # the other task is unchanged


def test_score_prints_the_result_even_if_it_cannot_be_saved(session):
    (session / "report.json").mkdir()                                    # nothing can be written over a directory
    text = refused("score", session)
    assert "Overall" in text and "could not be saved" in text


def test_score_counts_one_attempt_per_task(mini, tmp_path):
    """A session is one attempt per task. A second file for the same task (a backup copy, say) must not turn a failed task into half a pass."""
    session = tmp_path / "session"
    call(session, "zz_001", "submit_answer", WRONG)
    call(tmp_path / "other", "zz_001", "submit_answer", GOLD)
    shutil.copy(tmp_path / "other" / "zz_001.json", session / "zz_001 copy.json")
    result = run("score", session, "--task", "zz_001")
    assert not crashed(result), repr(result.exception)
    if result.exit_code == 0:                                            # refusing the directory would be fine too
        report = report_of(session)
        assert report["statuses"] == {"submitted": 1} and report["overall"]["pass_rate"] == 0.0


def test_score_does_not_ignore_a_task_id_the_bank_does_not_have(session):
    """--task says what the run was meant to cover. With a mistyped id among them, the run must not be reported as complete."""
    assert "zz_999" in refused("score", session, "--task", "zz_001", "--task", "zz_999")


@pytest.mark.parametrize("label", ["model [v2]", "model [/v2]"])
def test_score_prints_an_agent_label_with_brackets(session, label):
    """The label is the operator's text, not markup for the terminal."""
    assert label in ok("score", session, "--agent", label)


def test_score_refuses_a_directory_that_mixes_tracks(mini, tmp_path):
    session = tmp_path / "session"
    call(session, "zz_001", "submit_answer", GOLD)
    (tmp_path / "other").mkdir()
    call(tmp_path / "other", "zz_002", "submit_answer", GOLD2, "--closed-book")
    shutil.copy(tmp_path / "other" / "zz_002.json", session / "zz_002.json")
    out = refused("score", session)
    assert "open-book" in out and "closed-book" in out and not (session / "report.json").exists()


def test_score_a_closed_book_session(mini, tmp_path):
    session = tmp_path / "session"
    call(session, "zz_001", "submit_answer", GOLD, "--closed-book")
    call(session, "zz_002", "submit_answer", WRONG2, "--closed-book")
    assert "closed-book" in ok("score", session)
    assert report_of(session)["track"] == "closed-book" and report_of(session)["overall"]["pass_rate"] == 0.5


@pytest.mark.parametrize("files", [{}, {"notes.json": "[1, 2]", "readme.txt": "nothing here"}], ids=["empty", "no attempts"])
def test_score_a_directory_without_attempts(mini, tmp_path, files):
    directory = tmp_path / "nothing"
    directory.mkdir()
    for name, text in files.items():
        (directory / name).write_text(text, encoding="utf-8")
    assert "no attempts" in refused("score", directory)
    assert not (directory / "report.json").exists()
    assert "Error" in refused("score", tmp_path / "no-such-directory")


def test_report_prints_the_saved_report(session, tmp_path):
    scored = ok("score", session, "--agent", "terminal-agent")
    assert ok("report", session) == scored
    assert "report.json" in refused("report", tmp_path)


# ---------------------------------------------------------------- rescore: a results directory made by run_eval
class Scripted(BaseAgent):
    """Submits the answers it was given for each task. An exception in their place is raised instead, like an API failure."""

    def __init__(self, answers):
        self.answers = answers

    async def run(self, system, user, env):
        answers = self.answers[env.task.id]
        if isinstance(answers, Exception):
            raise answers
        env.call("submit_answer", answers)
        return {"input_tokens": 100, "output_tokens": 10}


def evaluate(out_dir, corpus, answers, **options):
    bank = load_bank()
    return asyncio.run(run_eval(Scripted(answers), bank.tasks, bank, corpus, out_dir, **options))


HEADLINE = ("agent", "track", "settings", "max_tool_calls", "timeout", "bank_version", "as_of", "bank_hash", "statuses", "complete", "trials_per_task",
            "overall", "by_domain", "by_difficulty", "by_field_type", "tokens")


def test_rescoring_a_results_directory_reproduces_its_report(mini, corpus, tmp_path):
    out_dir = tmp_path / "results"
    first = evaluate(out_dir, corpus, {"zz_001": GOLD, "zz_002": WRONG2}, trials=2, agent_label="scripted:half", closed_book=True,
                     settings={"effort": "high", "request_extra": {"thinking": {"type": "adaptive"}}}, max_tool_calls=7, timeout=30)
    assert first["overall"]["pass_rate"] == 0.5 and first["statuses"] == {"submitted": 4}
    (out_dir / "report.json").unlink()
    text = ok("rescore", out_dir, "--details")
    again = report_of(out_dir)
    assert {k: again[k] for k in HEADLINE} == {k: first[k] for k in HEADLINE}
    assert (again["agent"], again["track"]) == ("scripted:half", "closed-book") and again["settings"]["effort"] == "high"
    assert all(part in text for part in ("scripted:half", "closed-book", "50.0%")) and "attempted_with" not in again
    assert all(re.search(rf"^{line}", text, re.MULTILINE)
               for line in ("zz_001 t0: PASS 5/5", "zz_001 t1: PASS 5/5", "zz_002 t0: fail 0/3", "zz_002 t1: fail 0/3"))


@pytest.mark.parametrize("lose,statuses", [(False, {"submitted": 1, "error": 1}), (True, {"submitted": 1, "missing": 1})],
                         ids=["an attempt that failed", "an attempt file that is gone"])
def test_rescoring_keeps_failed_and_missing_attempts_apart_from_wrong_answers(mini, corpus, tmp_path, lose, statuses):
    out_dir = tmp_path / "results"
    evaluate(out_dir, corpus, {"zz_001": GOLD, "zz_002": RuntimeError("the API is down")}, agent_label="scripted:flaky")
    if lose:
        (out_dir / "runs" / "zz_002__t0.json").unlink()
    text = refused("rescore", out_dir)
    report = report_of(out_dir)
    assert report["statuses"] == statuses and not report["complete"] and "incomplete" in text
    assert report["overall"]["tasks"] == 1 and report["overall"]["pass_rate"] == 1.0          # neither is booked as a wrong answer
    assert lose or "the API is down" in text


def test_an_api_error_message_with_brackets_is_printed_as_it_is(mini, corpus, tmp_path):
    """Error texts come from servers and quote anything, chat-template tokens included. Printing the report must survive them."""
    out_dir = tmp_path / "results"
    evaluate(out_dir, corpus, {"zz_001": GOLD, "zz_002": RuntimeError("bad token [/INST]")}, agent_label="scripted:flaky")
    assert "[/INST]" in refused("rescore", out_dir)


def test_rescoring_uses_the_current_keys_and_says_so(mini, corpus, tmp_path, monkeypatch):
    out_dir = tmp_path / "results"
    first = evaluate(out_dir, corpus, {"zz_001": GOLD, "zz_002": GOLD2}, agent_label="scripted:gold")
    assert first["overall"]["pass_rate"] == 1.0
    use_bank(monkeypatch, tmp_path / "rekeyed", (REKEYED, TASK2))
    text = ok("rescore", out_dir, "--details")
    assert "another version" in text and re.search(r"^zz_001 t0: fail 0/5", text, re.MULTILINE)
    report = report_of(out_dir)
    assert report["overall"]["pass_rate"] == 0.5 and report["bank_hash"] != first["bank_hash"]
    assert report["attempted_with"] == {"bank_hash": first["bank_hash"]}                  # the saved report says it too, not only the terminal
    assert first["bank_hash"] in ok("report", out_dir)


def test_rescoring_notices_a_changed_corpus_and_harness(mini, corpus, tmp_path):
    out_dir = tmp_path / "results"
    evaluate(out_dir, corpus, {"zz_001": GOLD, "zz_002": GOLD2}, agent_label="scripted:gold")
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    (out_dir / "manifest.json").write_text(js({**manifest, "corpus_hash": "0" * 16, "harness_version": "0.3.9"}), encoding="utf-8")
    ok("rescore", out_dir)
    report = report_of(out_dir)
    assert report["attempted_with"] == {"corpus_hash": "0" * 16, "harness_version": "0.3.9"} and report["harness_version"] == lawbench_agent.__version__


def test_rescoring_lists_tasks_the_bank_no_longer_has(mini, corpus, tmp_path, monkeypatch):
    """A withdrawn task is not a missing attempt: nothing could ever complete such a run."""
    out_dir = tmp_path / "results"
    evaluate(out_dir, corpus, {"zz_001": GOLD, "zz_002": GOLD2}, agent_label="scripted:gold")
    use_bank(monkeypatch, tmp_path / "smaller", (TASK,))
    text = ok("rescore", out_dir)
    report = report_of(out_dir)
    assert report["complete"] and report["statuses"] == {"submitted": 1} and report["withdrawn_tasks"] == ["zz_002"] and "zz_002" in text
    use_bank(monkeypatch, tmp_path / "other", (Task.from_dict(bank_entry(TASK, id="zz_009")),))
    assert "no attempts" in refused("rescore", out_dir)


def test_rescore_needs_a_manifest(mini, corpus, tmp_path, session):
    assert "manifest.json" in refused("rescore", session)


# ---------------------------------------------------------------- export-public
def test_export_public_writes_the_bank_without_keys(mini, tmp_path):
    public = tmp_path / "public"
    out = ok("export-public", public)
    written = {name: data.decode("utf-8") for name, data in snapshot(public).items() if not name.endswith(".py")}
    assert {"questions/company_law.jsonl", "questions/contract_review.jsonl", "questions/meta.json", f"documents/zz_002/{DOC_NAME}"} <= set(written)
    assert written[f"documents/zz_002/{DOC_NAME}"] == DOC_TEXT
    assert {name: leaks(text) for name, text in written.items() if leaks(text)} == {}
    copy = load_bank(public / "questions")                               # a bank that knows it has no keys, with the same tasks
    assert copy.public and not copy.has_keys and all(f.key is None for t in copy.tasks for f in t.fields)
    assert [t.public_dict() for t in copy.tasks] == [t.public_dict() for t in mini.tasks]
    assert str(public.resolve() / "lawbench-agent") in out and "nothing else of this project" in out and "network" in out      # what else the operator has to see to


def test_export_public_replaces_an_earlier_export(mini, tmp_path):
    public = tmp_path / "public"
    (public / "questions").mkdir(parents=True)
    (public / "documents" / "zz_009").mkdir(parents=True)
    (public / "questions" / "ip_law.jsonl").write_text(js(task_dict(TASK)) + "\n", encoding="utf-8")      # left from another time, with keys
    (public / "questions" / "meta.json").write_text(js({"version": "old", "public": True}), encoding="utf-8")
    (public / "documents" / "zz_009" / "old.md").write_text(SECRET, encoding="utf-8")
    ok("export-public", public)
    written = {name: data.decode("utf-8") for name, data in snapshot(public).items() if not name.endswith(".py")}
    assert not [name for name, text in written.items() if leaks(text)] and "questions/ip_law.jsonl" not in written
    assert [t.id for t in load_bank(public / "questions").tasks] == ["zz_001", "zz_002"]


def test_export_public_carries_a_program_without_the_question_bank(mini, tmp_path):
    """The installed package holds the keys, so the agent gets a copy of the program that does not."""
    ok("export-public", tmp_path / "public")
    ok("export-public", tmp_path / "public")                             # over an earlier copy
    app = tmp_path / "public" / "app" / "lawbench_agent"
    assert (app / "cli.py").exists() and (app / "data" / "corpus" / "index.json").exists()
    assert sorted(p.name for p in (app / "data").iterdir()) == ["corpus"] and not list(app.rglob("__pycache__"))
    assert not [p for p in (tmp_path / "public").rglob("*.json*") if '"key"' in p.read_text(encoding="utf-8")]


@pytest.mark.parametrize("theirs", ["documents/thesis.md", "questions/company_law.jsonl", "app/main.py", "lawbench-agent"])
def test_export_public_does_not_touch_someone_elses_directory(mini, tmp_path, theirs):
    """Only an earlier copy may be replaced. A folder that happens to have a documents/ or questions/ of its own is left alone."""
    (tmp_path / "home" / theirs).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / "home" / theirs).write_text("mine", encoding="utf-8")
    before = snapshot(tmp_path / "home")
    refused("export-public", tmp_path / "home")
    assert snapshot(tmp_path / "home") == before


def test_export_public_copies_only_the_attachments_tasks_declare(mini, tmp_path):
    """Whatever else sits in the documents directory (an author's notes, an editor's backup file) is not a task attachment and must stay behind."""
    (tasks_module.DOCUMENTS_DIR / "zz_002" / "出题说明.md").write_text(f"{SECRET}：interest 的答案是 B", encoding="utf-8")
    ok("export-public", tmp_path / "public")
    written = {name: data.decode("utf-8") for name, data in snapshot(tmp_path / "public").items()}
    assert [name for name, text in written.items() if SECRET in text] == []
    assert written[f"documents/zz_002/{DOC_NAME}"] == DOC_TEXT


def test_export_public_does_not_overwrite_the_bank_it_reads(mini):
    """The argument is where the copy goes. Given the bank's own directory, the command must not strip the keys and delete the attachments."""
    root = tasks_module.QUESTIONS_DIR.parent
    before = snapshot(root)
    result = run("export-public", root)
    after = snapshot(root)
    assert after == before, f"lost: {sorted(set(before) - set(after))}, changed: {sorted(k for k in before if k in after and before[k] != after[k])}"
    assert result.exit_code != 0 and not crashed(result)


@pytest.mark.parametrize("corpus_problems", [[], ["law_x 第三条: empty"]], ids=["sound corpus", "corpus with a problem"])
def test_validate_on_a_public_copy_says_the_tasks_were_not_checked(mini, corpus, tmp_path, monkeypatch, corpus_problems):
    ok("export-public", tmp_path / "public")
    monkeypatch.setattr(tasks_module, "QUESTIONS_DIR", tmp_path / "public" / "questions")
    monkeypatch.setattr(tasks_module, "DOCUMENTS_DIR", tmp_path / "public" / "documents")
    monkeypatch.setattr(corpus, "problems", lambda: corpus_problems)
    result = run("validate")
    assert not crashed(result) and (result.exit_code != 0) == bool(corpus_problems)
    assert re.search(r"(without|no) answer keys", result.output) and "all tasks valid" not in result.output, result.output[-300:]


@pytest.fixture(scope="module")
def sandbox(tmp_path_factory):
    """An agent's side of a sandbox, set up the documented way: the directory export-public writes, and its launcher as the only program.
    Returns the directory and {name: (exit code, stdout, stderr)} for the commands run there."""
    root = tmp_path_factory.mktemp("sandbox")
    sample.write_bank(root / "full")
    [(code, _, err)] = shell(root / "full", ["export-public", root / "public"])
    assert code == 0, err
    session = root / "session"
    first = {"show": ["show", "zz_002"], "read": ["tool", "zz_002", "read_document", "--session", session, "-a", f"name={DOC_NAME}"],
             "submit zz_001": ["tool", "zz_001", "submit_answer", "--session", session, "--json", js(GOLD)],
             "eval": ["eval", "--agent", "anthropic:test-model", "--out", root / "eval-out"], "validate": ["validate"]}
    then = {"submit zz_002": ["tool", "zz_002", "submit_answer", "--session", session, "--json", js(GOLD2)], "score": ["score", session]}
    def launch(*commands):
        env = {"PATH": os.environ["PATH"], "HOME": str(root), "PYTHON": sys.executable, "PYTHONIOENCODING": "utf-8", "ANTHROPIC_API_KEY": "test"}
        return [subprocess.run([root / "public" / "lawbench-agent", *map(str, c)], env=env, capture_output=True, text=True, encoding="utf-8", timeout=120, cwd=root, check=False) for c in commands]

    done = {name: (p.returncode, p.stdout, p.stderr) for part in (first, then) for name, p in zip(part, launch(*part.values()))}
    return root, done


def test_an_agent_can_work_from_the_public_copy(sandbox):
    root, done = sandbox
    assert {name: (code, err[-300:]) for name, (code, _, err) in done.items() if name.split()[0] in ("show", "read", "submit") and code != 0} == {}
    assert TASK2.task in done["show"][1] and "submit_answer" in done["show"][1] and not leaks(done["show"][1])
    assert done["read"][1].rstrip("\n") == DOC_TEXT.rstrip("\n")
    assert "已提交" in done["submit zz_001"][1] and "已提交" in done["submit zz_002"][1]
    assert not [name for name, data in snapshot(root / "public").items() if not name.endswith((".py", ".pyc")) and leaks(data.decode("utf-8"))]
    assert not [name for name, data in snapshot(root / "session").items() if leaks(data.decode("utf-8"))]


@pytest.mark.parametrize("command", ["score", "eval"])
def test_the_public_copy_cannot_score(sandbox, command):
    root, done = sandbox
    code, out, err = done[command]
    assert code != 0 and "Traceback" not in err and "no answer keys" in out + err, (code, out[-300:], err[-300:])
    assert not (root / "eval-out").exists() and not (root / "session" / "report.json").exists()


def test_validate_on_the_public_copy_says_it_has_no_keys(sandbox):
    code, out, err = sandbox[1]["validate"]
    assert "Traceback" not in err and "2 tasks" in out
    assert re.search(r"(without|no) answer keys", out + err), (code, out[-300:], err[-300:])


def test_a_session_from_the_public_copy_is_scored_with_the_full_bank(sandbox, tmp_path, monkeypatch):
    root, _ = sandbox
    monkeypatch.setattr(tasks_module, "QUESTIONS_DIR", root / "full" / "questions")
    monkeypatch.setattr(tasks_module, "DOCUMENTS_DIR", root / "full" / "documents")
    session = shutil.copytree(root / "session", tmp_path / "session")
    out = ok("score", session, "--details")
    assert re.search(r"^zz_001: PASS 5/5", out, re.MULTILINE) and re.search(r"^zz_002: PASS 3/3", out, re.MULTILINE)
    report = report_of(session)
    assert report["overall"]["pass_rate"] == 1.0 and "attempted_with" not in report        # the key-less copy is the same version as the full bank


# ---------------------------------------------------------------- eval
@pytest.fixture
def no_network(monkeypatch):
    """Refuses every attempt to open a connection and keeps a list of them."""
    attempts = []

    def refuse(*args, **kwargs):
        attempts.append(args)
        raise OSError("this test allows no network access")

    for target, name in [(socket.socket, "connect"), (socket.socket, "connect_ex"), (socket, "create_connection"), (socket, "getaddrinfo")]:
        monkeypatch.setattr(target, name, refuse)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    return attempts


EVAL_ERRORS = {
    "unknown provider": (["--agent", "nosuch:model"], "provider"),
    "no provider": (["--agent", ":model"], "provider"),
    "no model": (["--agent", "anthropic"], "provider:model"),
    "empty model": (["--agent", "openai:"], "provider:model"),
    "no --agent": ([], "--agent"),
    "--request-extra is not JSON": (["--agent", "anthropic:m", "--request-extra", "{thinking: on}"], "--request-extra"),
    "--request-extra is not an object": (["--agent", "anthropic:m", "--request-extra", "[1, 2]"], "--request-extra"),
    "no such task": (["--agent", "anthropic:m", "--task", "zz_999"], "no tasks"),
    "no task in the domain": (["--agent", "openai:m", "--domain", "ip_law"], "no tasks"),
    "--trials is not a number": (["--agent", "anthropic:m", "--trials", "many"], "--trials"),
}


@pytest.mark.parametrize("args,says", EVAL_ERRORS.values(), ids=list(EVAL_ERRORS))
def test_eval_argument_errors(mini, tmp_path, no_network, args, says):
    out = refused("eval", "--out", tmp_path / "results", *args)
    assert says in out and "Traceback" not in out
    assert no_network == [] and not (tmp_path / "results").exists()


@pytest.mark.parametrize("provider", ["openai", "openai-chat"])
def test_eval_without_an_api_key_says_so(mini, tmp_path, no_network, monkeypatch, provider):
    monkeypatch.delenv("OPENAI_API_KEY")
    out = refused("eval", "--out", tmp_path / "results", "--agent", f"{provider}:m")
    assert "OPENAI_API_KEY" in out and "Traceback" not in out and no_network == []


@pytest.mark.parametrize("trials", ["0", "-1"])
def test_eval_needs_at_least_one_trial(mini, tmp_path, no_network, trials):
    """Zero attempts per task is not a run. It must not end as exit code 0 and a report that calls itself complete."""
    result = run("eval", "--agent", "anthropic:test-model", "--out", tmp_path / "results", "--trials", trials)
    assert not crashed(result) and no_network == []
    assert result.exit_code != 0, result.output[-300:]
    assert not (tmp_path / "results" / "report.json").exists()


def model_submitting(answers):
    """A script for the local Messages API: whichever task a request carries, the model submits the answers given for it."""
    def script(path, body, n):
        asked = js(body)
        task = next(t for t in (TASK, TASK2) if t.task in asked)
        return model_turn("anthropic", calls=[("submit_answer", answers[task.id])])
    return script


def test_eval_runs_an_agent_and_scores_it(mini, tmp_path, monkeypatch):
    out_dir = tmp_path / "results"
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    with FakeAPI(model_submitting({"zz_001": GOLD, "zz_002": WRONG2})) as api:
        monkeypatch.setenv("ANTHROPIC_BASE_URL", api.url)
        text = ok("eval", "--agent", "anthropic:test-model", "--out", out_dir, "--closed-book", "--max-tokens", "2000",
                  "--request-extra", '{"metadata": {"user_id": "run-1"}}')
    assert api.errors == [] and len(api.requests) == 2
    assert all(b["model"] == "test-model" and b["max_tokens"] == 2000 and b["metadata"] == {"user_id": "run-1"} for b in api.bodies)
    assert all({"search_law", "get_article"}.isdisjoint(t["name"] for t in b["tools"]) for b in api.bodies)       # closed-book
    report = report_of(out_dir)
    assert (report["agent"], report["track"]) == ("anthropic:test-model", "closed-book")
    assert report["settings"]["max_tokens"] == 2000 and report["settings"]["request_extra"] == {"metadata": {"user_id": "run-1"}}
    assert report["overall"]["pass_rate"] == 0.5 and report["statuses"] == {"submitted": 2} and report["complete"]
    assert all(part in text for part in ("anthropic:test-model", "closed-book", "50.0%"))
    assert sorted(p.name for p in (out_dir / "runs").iterdir()) == ["zz_001__t0.json", "zz_002__t0.json"]
    assert not leaks(js(api.bodies))                                     # nothing sent to the model carries key material


def test_eval_keeps_api_failures_apart_and_resumes(mini, tmp_path, monkeypatch):
    out_dir = tmp_path / "results"
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    answer = model_submitting({"zz_001": GOLD, "zz_002": GOLD2})
    with FakeAPI(lambda path, body, n: http_error("anthropic", 401, "invalid x-api-key") if n <= 2 else answer(path, body, n)) as api:
        monkeypatch.setenv("ANTHROPIC_BASE_URL", api.url)
        text = refused("eval", "--agent", "anthropic:test-model", "--out", out_dir)
        report = report_of(out_dir)
        assert report["statuses"] == {"error": 2} and not report["complete"] and report["overall"]["tasks"] == 0      # no wrong answers were booked
        assert "not counted as wrong answers" in text and "invalid x-api-key" in text
        ok("eval", "--agent", "anthropic:test-model", "--out", out_dir)                      # the same --out: the failed attempts are run again
        assert report_of(out_dir)["statuses"] == {"submitted": 2} and report_of(out_dir)["overall"]["pass_rate"] == 1.0
        ok("eval", "--agent", "anthropic:test-model", "--out", out_dir)                      # finished attempts are kept, not paid for twice
        assert "different settings" in refused("eval", "--agent", "anthropic:test-model", "--out", out_dir, "--closed-book")
        assert api.errors == [] and len(api.requests) == 4
        monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://127.0.0.1:9")
        assert "different settings (settings)" in refused("eval", "--agent", "anthropic:test-model", "--out", out_dir)           # another server is another agent
    assert report_of(out_dir)["track"] == "open-book"


def test_eval_records_what_was_really_asked_for(mini, tmp_path, monkeypatch):
    out_dir = tmp_path / "results"
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    with FakeAPI(model_submitting({"zz_001": GOLD, "zz_002": GOLD2})) as api:
        monkeypatch.setenv("ANTHROPIC_BASE_URL", api.url)
        text = ok("eval", "--agent", "anthropic:test-model", "--out", out_dir, "--task", "zz_001", "--request-extra", '{"extra_headers": {"X-Secret": "hush"}}')
    settings = report_of(out_dir)["settings"]
    assert settings["max_tokens"] == 32000 and settings["endpoint"] == api.url and settings["request_extra"] == {"extra_headers": ["X-Secret"]}
    assert not [name for name, data in snapshot(out_dir).items() if b"hush" in data]                 # headers can carry credentials
    assert "covers 1 of the bank's 2 tasks" in text


# ---------------------------------------------------------------- draft
@pytest.fixture
def draft(tmp_path):
    """Writes a task file as an author would have it: from a Task, a bank entry, or any text."""
    def write(task, name="my_task.json"):
        path = tmp_path / name
        path.write_text(task if isinstance(task, str) else js(task_dict(task) if isinstance(task, Task) else task), encoding="utf-8")
        return path
    return write


@pytest.fixture
def answers(tmp_path):
    def write(content):
        path = tmp_path / "answers.json"
        path.write_text(content if isinstance(content, str) else js(content), encoding="utf-8")
        return path
    return write


@pytest.mark.parametrize("task", [TASK, TASK2], ids=["zz_001", "zz_002"])
def test_draft_validate_accepts_a_sound_task(mini, draft, task):
    assert ok("draft", "validate", draft(task)).strip() == "valid"


def test_draft_validate_lists_every_problem(mini, draft):
    path = draft(bank_entry(TASK, {"consent": "Z", "basis": [{"law": "中华人民共和国公司法", "article": "第九千条"}]}, documents=["没有这个附件.md"]))
    out = refused("draft", "validate", path)
    assert all(part in out for part in ("consent", "basis", "没有这个附件.md")) and "valid" not in out.splitlines()


def test_draft_show_prints_the_task_as_the_agent_gets_it(mini, draft):
    out = ok("draft", "show", draft(TASK))
    assert out == ok("show", "zz_001") and not leaks(out)
    assert ok("draft", "show", draft(REKEYED, "rekeyed.json")) == out
    assert ok("draft", "show", draft(TASK), "--closed-book") == ok("show", "zz_001", "--closed-book")


def test_draft_show_with_documents(mini, draft):
    out = ok("draft", "show", draft(TASK2), "--with-documents")
    assert DOC_NAME in out and DOC_TEXT.strip() in out and not leaks(out)
    assert DOC_TEXT.strip() not in ok("draft", "show", draft(TASK2))


def test_draft_show_says_when_an_attachment_is_not_there_yet(mini, draft):
    result = run("draft", "show", draft(bank_entry(TASK2, documents=["还没写的附件.md"])), "--with-documents")
    assert not crashed(result), repr(result.exception)
    assert "还没写的附件.md" in result.output and "missing" in result.output


def verdicts(out):
    return dict(re.findall(r"^(\w+) \[\w+\] (same|DIFFERENT):", out, re.MULTILINE))


def test_draft_compare_goes_field_by_field(mini, draft, answers):
    out = ok("draft", "compare", draft(TASK), answers(GOLD))
    assert verdicts(out) == {f.name: "same" for f in TASK.fields} and "5/5" in out
    mixed = {**GOLD, "consent": "A", "basis": {"law": "公司法", "article": "85"}}
    for content in (mixed, {"answers": mixed, "analysis": "理由"}):      # bare answers, or the form a saved submission has
        out = ok("draft", "compare", draft(TASK), answers(content))
        assert verdicts(out) == {"consent": "DIFFERENT", "silent_days": "same", "who": "same", "last_day": "same", "basis": "DIFFERENT"} and "3/5" in out
    assert '"B"' in out and '"A"' in out                                 # this command is for the author: it shows key and answer side by side
    assert set(verdicts(ok("draft", "compare", draft(TASK), answers({}))).values()) == {"DIFFERENT"}


@pytest.mark.parametrize("content", ["consent: B", "[1, 2]", '"B"', ""], ids=["not JSON", "a list", "a string", "empty"])
def test_draft_compare_turns_down_an_answers_file_it_cannot_read(mini, draft, answers, content):
    assert "answers.json" in refused("draft", "compare", draft(TASK), answers(content))


def test_draft_compare_needs_a_task_with_a_key(mini, draft, answers):
    """A task file without keys (a line of the public copy, say) has nothing to compare with: a message saying so, not a traceback."""
    assert "key" in refused("draft", "compare", draft(TASK.public_dict()), answers(GOLD))


NOT_A_TASK = {
    "not JSON": "id: zz_001",
    "empty": "",
    "a list": "[1, 2]",
    "a string": '"zz_001"',
    "null": "null",
    "an empty object": "{}",
    "answers, not a task": js(GOLD),
    "no fields": js({"id": "zz_001", "domain": "company_law", "task": TASK.task}),
    "fields are numbers": js({**task_dict(TASK), "fields": [1, 2]}),
    "fields is a string": js({**task_dict(TASK), "fields": "consent"}),
    "a field without a type": js({**task_dict(TASK), "fields": [{"name": "consent", "question": "是否须经其他股东过半数同意？"}]}),
}


@pytest.mark.parametrize("command", ["validate", "show", "compare"])
@pytest.mark.parametrize("content", NOT_A_TASK.values(), ids=list(NOT_A_TASK))
def test_draft_commands_turn_down_a_file_that_is_not_a_task(mini, draft, answers, command, content):
    path = draft(content)
    out = refused("draft", command, path, *([answers(GOLD)] if command == "compare" else []))
    assert path.name in out


@pytest.mark.parametrize("change", [{"id": 5}, {"task": 5}, {"domain": ["company_law"]}], ids=["id is a number", "task text is a number", "domain is a list"])
def test_draft_validate_reports_values_of_the_wrong_type(mini, draft, change):
    """The bank-wide `validate` survives such a task and reports it; the single-file command must not answer with a traceback either."""
    refused("draft", "validate", draft({**task_dict(TASK), **change}))
