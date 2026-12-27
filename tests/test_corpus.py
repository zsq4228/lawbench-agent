"""The statute corpus: loading, resolving names and articles, searching.

Most tests read the real corpus (the law in force on 2027-01-01). Where the outcome has to be exact whatever
the data says (deleted articles, a short name claimed by two documents, defects for problems()), a small
made-up corpus is written to a temporary directory and loaded from there.
"""

import json
import random
import re
from collections import Counter

import pytest

from lawbench_agent.citations import ArticleRef, parse_article
from lawbench_agent.corpus import CORPUS_DIR, Corpus
from tests import sample

AS_OF = "2027-01-01"

# official titles of the documents these tests name
COMPANY = "中华人民共和国公司法"
CIVIL = "中华人民共和国民法典"
CRIMINAL = "中华人民共和国刑法"
LABOR_CONTRACT = "中华人民共和国劳动合同法"
CIVIL_PROCEDURE = "中华人民共和国民事诉讼法"
SOCIAL_INSURANCE = "中华人民共和国社会保险法"
LABOR_DISPUTE = "中华人民共和国劳动争议调解仲裁法"
GUARANTEE = "最高人民法院关于适用《中华人民共和国民法典》有关担保制度的解释"
CONTRACT_GENERAL = "最高人民法院关于适用《中华人民共和国民法典》合同编通则若干问题的解释"
MARRIAGE_1 = "最高人民法院关于适用《中华人民共和国民法典》婚姻家庭编的解释（一）"
MARRIAGE_2 = "最高人民法院关于适用《中华人民共和国民法典》婚姻家庭编的解释（二）"
LABOR_INTERP_1 = "最高人民法院关于审理劳动争议案件适用法律问题的解释（一）"
LABOR_INTERP_2 = "最高人民法院关于审理劳动争议案件适用法律问题的解释（二）"
COMPANY_INTERP_3 = "最高人民法院关于适用《中华人民共和国公司法》若干问题的规定（三）"
THEFT = "最高人民法院、最高人民检察院关于办理盗窃刑事案件适用法律若干问题的解释"
CIVIL_EVIDENCE = "最高人民法院关于民事诉讼证据的若干规定"
URBAN_LEASE = "最高人民法院关于审理城镇房屋租赁合同纠纷案件具体应用法律若干问题的解释"


# ---------------------------------------------------------------------------------------------- helpers
def the(corpus, title):
    """The document with this official title."""
    law = corpus.resolve_law(title)
    assert law is not None and law.title == title, f"{title} is not in the corpus"
    return law


def ids(hits):
    return [(law.id, art.no) for _, law, art in hits]


def deleted(text):
    """A numbered placeholder left behind by an amendment: （删去）, 已删除 ..."""
    return re.sub(r"[\s（）()〔〕\[\]。.]", "", text) in {"删去", "删除", "已删去", "已删除", "本条删去", "本条已删除"}


def check_hits(corpus, hits, top_k):
    """What a search result must look like whatever the query was."""
    assert isinstance(hits, list) and len(hits) <= top_k
    for hit in hits:
        assert isinstance(hit, tuple) and len(hit) == 3
        score, law, art = hit
        assert isinstance(score, float) and score > 0
        assert corpus.laws.get(law.id) is law and law.get(art.ref) is art
        assert corpus.resolve(law.title, art.no)[2] is art          # what search shows can be cited back
    scores = [score for score, _, _ in hits]
    assert scores == sorted(scores, reverse=True)
    assert len(set(ids(hits))) == len(hits), "the same article twice"


def check_resolved(corpus, law, ref, art):
    assert law is None or corpus.laws.get(law.id) is law
    assert ref is None or isinstance(ref, ArticleRef)
    assert art is None or (law is not None and ref is not None and law.get(ref) is art)


def call(fn, *args, **kwargs):
    """Call fn and turn any exception into a test failure that names the input."""
    try:
        return fn(*args, **kwargs)
    except Exception as e:                                           # noqa: BLE001
        shown = ", ".join([repr(a)[:120] for a in args] + [f"{k}={v!r}"[:120] for k, v in kwargs.items()])
        pytest.fail(f"{fn.__name__}({shown}) raised {type(e).__name__}: {e}")


_PIECES = (
    list("公司法民典刑劳动合同解释规定条例最高人院关于适用若干问题的股东转让权诉讼时效第款项之")
    + list("零〇一二两三四五六七八九十百千") + list("0123456789０１２９")
    + list("《》〈〉<>（）()〔〕[]【】“”\"'、，。；：？！…—-~·")
    + list(".*+?^$|\\{}/#%&@=_")
    + [" ", "\t", "\n", "\r", "\u3000", "\x00", "\u200b", "\ufeff", "\ud800", "😀", "條", "A", "z"]
    + ["中华人民共和国", "公司法", "民法典", "劳动合同法", "样本法", "解释（一）", "司法解释", "第八十四条", "第84条", "第二条", "条之一", "第2款",
       "2023年", "现行", "新", "（2023年修订）", "删去"]
)


def fuzz_strings(seed, n, longest=24):
    """Seeded random strings of Chinese text, numerals, punctuation, regex metacharacters and control characters."""
    rng = random.Random(seed)
    return ["".join(rng.choice(_PIECES) for _ in range(rng.randint(0, longest))) for _ in range(n)]


ABSURD = [None, "", "   ", 0, 123, -1, 10 ** 100, 3.5, float("nan"), float("inf"), True, False, [], ["公司法"], {}, {"law": "公司法"}, (),
          b"\xe5\x85\xac", object, "\x00", "\ud800", "x" * 500, "公司法" * 200, "《" * 300, "（" * 150 + "修订" * 25, "第" * 400, "之一" * 300, "\n" * 1000]
ABSURD_IDS = [f"absurd{i}" for i in range(len(ABSURD))]


# ---------------------------------------------------------------------------------- a small made-up corpus
def law_file(law_id, title, articles, **fields):
    """One document as it sits on disk; articles is a list of (number, text)."""
    return {"id": law_id, "title": title, "aliases": [], "kind": "法律", "issuer": "全国人民代表大会常务委员会", "doc_no": "",
            "version": "2025年6月27日公布", "published": "2025-06-27", "effective": "2026-01-01", "as_of": AS_OF,
            "source": {"site": "测试数据", "url": f"https://example.invalid/{law_id}"},
            "articles": [{"no": no, "path": [], "text": text} for no, text in articles], **fields}


def write_corpus(root, laws, as_of=AS_OF):
    root.mkdir(parents=True, exist_ok=True)
    (root / "index.json").write_text(json.dumps({"as_of": as_of, "laws": [{"id": d["id"]} for d in laws]}), encoding="utf-8")
    for d in laws:
        (root / f"{d['id']}.json").write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
    return root


TOY = [
    law_file("sample_law", "中华人民共和国样本法", [
        ("第一条", "为了规范样本合同的订立和履行，保护当事人的合法权益，制定本法。"),
        ("第二条", "（删去）"),
        ("第三条", "当事人订立样本合同，应当采用书面形式，并载明标的、数量和价款。"),
        ("第三条之一", "样本合同自双方当事人签名、盖章或者按指印时成立。"),
        ("第四条", "（已删除）"),
        ("第5条", "本法自公布之日起施行。"),                         # digits in the data are normalised on loading
    ], annex="附件：样本合同示范文本"),
    law_file("interp_sample_1", "最高人民法院关于适用《中华人民共和国样本法》若干问题的解释（一）", [
        ("第一条", "样本法第三条所称书面形式，包括合同书、信件和数据电文。"),
        ("第二条", "当事人以样本合同未采用书面形式为由主张合同不成立的，人民法院不予支持，但一方已经履行主要义务、对方接受的除外。"),
    ], kind="司法解释", issuer="最高人民法院", doc_no="法释〔2026〕1号", aliases=["样本法解释（一）", "样本法解释"]),
    law_file("interp_sample_2", "最高人民法院关于适用《中华人民共和国样本法》若干问题的解释（二）", [
        ("第一条", "样本合同的价款约定不明确的，按照订立合同时履行地的市场价格履行。"),
    ], kind="司法解释", issuer="最高人民法院", doc_no="法释〔2026〕2号", aliases=["样本法解释（二）", "样本法解释"]),
]
TOY[0]["articles"][0]["note"] = "本条经2025年修正。"
SOUND = [("第一条", "为了规范样本活动，制定本法。"), ("第二条", "本法自公布之日起施行。")]


@pytest.fixture(scope="module")
def toy(tmp_path_factory):
    return Corpus.load(write_corpus(tmp_path_factory.mktemp("toy") / "corpus", TOY))


# ---------------------------------------------------------------------------------------------- loading
def test_reference_date(corpus):
    assert corpus.as_of == AS_OF
    assert corpus.stats()["as_of"] == AS_OF


def test_every_document_has_a_title_and_articles(corpus):
    assert corpus.laws
    for key, law in corpus.laws.items():
        assert key == law.id and law.id.strip()
        assert law.title.strip(), law.id
        assert law.articles, law.title
        assert all(isinstance(a.text, str) and a.text.strip() for a in law.articles), law.title


def test_article_numbers_are_unique_within_a_document(corpus):
    for law in corpus.laws.values():
        twice = [no for no, count in Counter(a.no for a in law.articles).items() if count > 1]
        assert not twice, (law.title, twice)
        assert len({(a.ref.n, a.ref.suffix) for a in law.articles}) == len(law.articles), law.title


def test_articles_are_continuous(corpus):
    """Every document must have articles 1..N with no gap: a gap means the source was parsed wrongly."""
    for law in corpus.laws.values():
        plain = [a.ref.n for a in law.articles if not a.ref.suffix]
        assert plain == list(range(1, len(plain) + 1)), law.title


def test_known_article_counts(corpus):
    assert len(the(corpus, CIVIL).articles) == 1260
    assert len([a for a in the(corpus, CRIMINAL).articles if not a.ref.suffix]) == 452
    assert len(the(corpus, COMPANY).articles) == 266


def test_nothing_in_the_corpus_postdates_the_reference_date(corpus):
    late = [(law.title, law.effective) for law in corpus.laws.values() if law.effective > corpus.as_of]
    assert not late


def test_law_get_takes_refs_from_parse_article(corpus):
    """Every stored number is in the one canonical form, and however it is written parse_article leads back to the same article."""
    for law in corpus.laws.values():
        for a in law.articles:
            assert re.fullmatch(r"第[零一二三四五六七八九十百千]+条(之[一二三四五六七八九十]+)?", a.no), (law.title, a.no)
            assert parse_article(a.no) == a.ref
            digits = f"第{a.ref.n}条" + (f"之{a.ref.suffix}" if a.ref.suffix else "")
            for written in (a.no, digits, a.no + "第一款"):
                assert law.get(parse_article(written)) is a, (law.title, written)


@pytest.mark.parametrize("written", ["84", "第84条", "第八十四条", "八十四", "84条", "第 84 条", "第８４条", "第八十四条第二款", "第84条第1款第（二）项", 84])
def test_law_get_one_article_many_spellings(corpus, written):
    law = the(corpus, COMPANY)
    assert law.get(parse_article(written)).no == "第八十四条"


@pytest.mark.parametrize("written", ["第八十四条之一", "第九百九十九条", "第二百六十七条", 9999])
def test_law_get_returns_none_for_an_article_the_law_does_not_have(corpus, written):
    assert the(corpus, COMPANY).get(parse_article(written)) is None


def test_index_agrees_with_the_files(corpus):
    index = json.loads((CORPUS_DIR / "index.json").read_text(encoding="utf-8"))
    listed = [entry["id"] for entry in index["laws"]]
    assert index["as_of"] == corpus.as_of
    assert listed == list(corpus.laws), "documents are loaded once each, in index order"
    for entry in index["laws"]:
        law = corpus.laws[entry["id"]]
        assert entry.get("title", law.title) == law.title
        assert entry.get("articles", len(law.articles)) == len(law.articles), law.title


def test_load_reads_a_directory(toy):
    assert toy.as_of == AS_OF
    assert list(toy.laws) == ["sample_law", "interp_sample_1", "interp_sample_2"]
    law = toy.laws["sample_law"]
    assert [a.no for a in law.articles] == ["第一条", "第二条", "第三条", "第三条之一", "第四条", "第五条"]
    assert law.get(ArticleRef(3, suffix=1)).text.startswith("样本合同自双方当事人签名")
    assert law.get(ArticleRef(3)).text.startswith("当事人订立样本合同")
    assert toy.laws["interp_sample_1"].kind == "司法解释"


def test_load_reads_the_optional_extras(toy):
    """An editorial note on an article and the text after the last article (an annex) are carried along; both default to empty."""
    law = toy.laws["sample_law"]
    assert (law.articles[0].note, law.articles[1].note) == ("本条经2025年修正。", "")
    assert (law.annex, toy.laws["interp_sample_1"].annex) == ("附件：样本合同示范文本", "")


def test_load_refuses_a_missing_directory(tmp_path):
    with pytest.raises(FileNotFoundError):
        Corpus.load(tmp_path / "nowhere")


@pytest.mark.parametrize("number", ["第甲条", "", "第零条", "第一条、第二条", "附则"])
def test_load_refuses_an_article_number_it_cannot_read(tmp_path, number):
    """A number that cannot be parsed must stop the load: the article could never be cited."""
    root = write_corpus(tmp_path / "c", [law_file("odd_law", "中华人民共和国怪法", [("第一条", "正文。"), (number, "正文。")])])
    with pytest.raises(ValueError, match="odd_law"):
        Corpus.load(root)


# ------------------------------------------------------------------------------------------ resolve_law
def test_every_document_answers_to_its_id_title_and_aliases(corpus):
    for law in corpus.laws.values():
        names = [law.id, law.title, f"《{law.title}》", f" {law.title} ", law.title.replace("中华人民共和国", ""), *law.aliases]
        wrong = [name for name in names if corpus.resolve_law(name) is not law]
        assert not wrong, (law.id, wrong)


def test_document_numbers_resolve_unless_shared(corpus):
    """法释〔2020〕28号 names one interpretation; a number carried by several documents names none of them."""
    owners = Counter(law.doc_no for law in corpus.laws.values() if law.doc_no)
    for law in corpus.laws.values():
        if law.doc_no:
            expected = law if owners[law.doc_no] == 1 else None
            for written in (law.doc_no, law.doc_no.replace("〔", "[").replace("〕", "]")):
                assert corpus.resolve_law(written) is expected, written


@pytest.mark.parametrize("written,title", [
    # short name, title marks, spacing
    ("公司法", COMPANY), ("《公司法》", COMPANY), ("《中华人民共和国公司法》", COMPANY), ("〈公司法〉", COMPANY), ("<公司法>", COMPANY),
    ("“公司法”", COMPANY), ("  公司法\n", COMPANY), ("中华人民共和国 公司法", COMPANY), ("中华人民共和国《公司法》", COMPANY),
    ("民法典", CIVIL), ("《民法典》", CIVIL), ("刑法", CRIMINAL), ("《劳动合同法》", LABOR_CONTRACT),
    # common short forms
    ("民诉法", CIVIL_PROCEDURE), ("《民诉法》", CIVIL_PROCEDURE), ("刑诉法", "中华人民共和国刑事诉讼法"), ("行诉法", "中华人民共和国行政诉讼法"),
    ("消保法", "中华人民共和国消费者权益保护法"), ("个保法", "中华人民共和国个人信息保护法"), ("破产法", "中华人民共和国企业破产法"),
    ("道交法", "中华人民共和国道路交通安全法"), ("社保法", SOCIAL_INSURANCE),
    # judicial interpretations: 解释/司法解释, （一）/(一)/一/1
    ("劳动争议解释（一）", LABOR_INTERP_1), ("劳动争议解释(一)", LABOR_INTERP_1), ("劳动争议解释一", LABOR_INTERP_1), ("劳动争议解释1", LABOR_INTERP_1),
    ("劳动争议司法解释（一）", LABOR_INTERP_1), ("劳动争议司法解释一", LABOR_INTERP_1), ("《劳动争议司法解释（一）》", LABOR_INTERP_1),
    ("劳动争议解释（二）", LABOR_INTERP_2), ("劳动争议解释二", LABOR_INTERP_2), ("劳动争议司法解释2", LABOR_INTERP_2),
    ("公司法解释（三）", COMPANY_INTERP_3), ("公司法解释三", COMPANY_INTERP_3), ("公司法解释3", COMPANY_INTERP_3),
    ("公司法解释３", COMPANY_INTERP_3), ("公司法司法解释（三）", COMPANY_INTERP_3), ("公司法司法解释三", COMPANY_INTERP_3),
    ("《公司法》解释（三）", COMPANY_INTERP_3),
    # with and without 民法典 in front
    ("民法典担保制度解释", GUARANTEE), ("担保制度解释", GUARANTEE), ("担保制度司法解释", GUARANTEE), ("民法典担保制度司法解释", GUARANTEE),
    ("《民法典》担保制度解释", GUARANTEE), ("民法典合同编通则解释", CONTRACT_GENERAL), ("合同编通则解释", CONTRACT_GENERAL),
    ("合同编通则司法解释", CONTRACT_GENERAL), ("民法典婚姻家庭编解释（一）", MARRIAGE_1), ("婚姻家庭编解释（一）", MARRIAGE_1),
    ("婚姻家庭编解释一", MARRIAGE_1), ("婚姻家庭编解释1", MARRIAGE_1), ("民法典婚姻家庭编解释一", MARRIAGE_1), ("婚姻家庭编司法解释（一）", MARRIAGE_1),
    ("婚姻家庭编解释（二）", MARRIAGE_2), ("民法典婚姻家庭编解释二", MARRIAGE_2), ("婚姻家庭编司法解释2", MARRIAGE_2),
    # the official title of an interpretation, marks written either way
    ("最高人民法院关于适用〈中华人民共和国民法典〉有关担保制度的解释", GUARANTEE),
    ("《最高人民法院关于适用〈中华人民共和国民法典〉有关担保制度的解释》", GUARANTEE),
    ("最高人民法院《关于适用〈中华人民共和国民法典〉有关担保制度的解释》", GUARANTEE), ("最高人民法院关于适用《民法典》有关担保制度的解释", GUARANTEE),
    ("最高人民法院 最高人民检察院关于办理盗窃刑事案件适用法律若干问题的解释", THEFT),
    # a qualifier in front
    ("2023年公司法", COMPANY), ("现行公司法", COMPANY), ("新公司法", COMPANY), ("新《公司法》", COMPANY), ("2023年《公司法》", COMPANY),
    ("2023年修订的公司法", COMPANY), ("现行《中华人民共和国公司法》", COMPANY), ("现行民法典", CIVIL), ("新民诉法", CIVIL_PROCEDURE),
    # a version note behind
    ("公司法（2023年修订）", COMPANY), ("公司法(2023年修订)", COMPANY), ("公司法 （2023年修订）", COMPANY), ("《公司法》（2023年修订）", COMPANY),
    ("《公司法（2023年修订）》", COMPANY), ("《中华人民共和国公司法》（2023年12月29日修订）", COMPANY), ("《民法典》（2021年1月1日起施行）", CIVIL),
    ("现行《公司法》（2023年修订）", COMPANY),
])
def test_names_resolve_however_written(corpus, written, title):
    assert corpus.resolve_law(written) is the(corpus, title), written


@pytest.mark.parametrize("written,title", [
    pytest.param("关于适用《中华人民共和国民法典》有关担保制度的解释", GUARANTEE, id="guarantee-interpretation"),
    pytest.param("《关于办理盗窃刑事案件适用法律若干问题的解释》", THEFT, id="theft-interpretation"),
])
def test_interpretation_resolves_by_its_title_without_the_issuing_court(corpus, written, title):
    """Leaving the court out (关于…的解释) is a common way to cite an interpretation; the title is otherwise complete."""
    assert corpus.resolve_law(written) is the(corpus, title), written


@pytest.mark.parametrize("name", [
    "不存在的法", "合同法", "物权法", "婚姻法", "民法通则", "侵权责任法", "旧公司法", "原公司法",          # repealed or made up: nothing in force answers
    "公司", "司法", "民法", "法", "新", "现行", "2023年", "新法", "中华人民共和国", "最高人民法院", "最高人民法院关于",
    "解释", "司法解释", "解释（一）", "解释一", "规定", "若干规定", "条例", "实施条例", "若干问题的解释", "民法典解释",   # fragments of many titles
    "公司法解释", "公司法司法解释", "劳动争议解释", "劳动争议司法解释", "婚姻家庭编解释", "民法典婚姻家庭编解释",     # one stem, several numbered documents
    "公司法解释（九）", "劳动争议解释（三）", "公司法公司法", "公司法民法典", "公司法、民法典",                    # no such document; two at once
    ".*", "公司法.*", "公.法", "公司*", "(公司法|民法典)", "%公司%",                                              # a name is not a pattern
])
def test_unknown_and_ambiguous_names_resolve_to_nothing(corpus, name):
    assert corpus.resolve_law(name) is None, name


@pytest.mark.parametrize("name", [pytest.param("公解释三", id="gong-jieshi-san"), pytest.param("公解释（二）", id="gong-jieshi-(er)")])
def test_mangled_short_names_do_not_resolve(corpus, name):
    """公司法解释 contains the characters 司法解释; dropping them must not create the name 公解释."""
    assert corpus.resolve_law(name) is None, name


@pytest.mark.parametrize("value", ABSURD, ids=ABSURD_IDS)
def test_resolve_law_returns_none_for_absurd_input(corpus, value):
    assert call(corpus.resolve_law, value) is None


def test_numbered_interpretations_are_different_documents(corpus):
    assert corpus.resolve_law("劳动争议解释（一）") is not corpus.resolve_law("劳动争议解释（二）")
    assert corpus.resolve_law("婚姻家庭编解释一") is not corpus.resolve_law("婚姻家庭编解释二")
    numbered = {corpus.resolve_law(f"公司法解释{n}").id for n in "二三四五"}
    assert len(numbered) == 4


def test_a_short_name_claimed_by_two_documents_resolves_to_neither(toy):
    first, second = toy.laws["interp_sample_1"], toy.laws["interp_sample_2"]
    for name in ["样本法解释", "样本法司法解释", "《样本法》解释"]:
        assert toy.resolve_law(name) is None, name
    for name in ["样本法解释（一）", "样本法解释(一)", "样本法解释一", "样本法解释1", "样本法司法解释（一）", "样本法司法解释1", first.title, first.id]:
        assert toy.resolve_law(name) is first, name
    for name in ["样本法解释（二）", "样本法解释二", "样本法解释2", "样本法司法解释二", second.title, second.id]:
        assert toy.resolve_law(name) is second, name
    assert toy.resolve_law("法释〔2026〕1号") is first and toy.resolve_law("法释[2026]2号") is second      # document numbers stay distinct
    assert toy.resolve_law("样本法") is toy.laws["sample_law"]


# ---------------------------------------------------------------------------------------------- resolve
@pytest.mark.parametrize("law,article,title,number", [
    ("公司法", "84", COMPANY, "第八十四条"), ("《公司法》", "第84条", COMPANY, "第八十四条"), ("公司法", 84, COMPANY, "第八十四条"),
    ("中华人民共和国公司法", "第八十四条", COMPANY, "第八十四条"), ("新公司法", "第八十四条第二款", COMPANY, "第八十四条"),
    ("公司法（2023年修订）", "84条", COMPANY, "第八十四条"), ("民法典", "第六百八十条", CIVIL, "第六百八十条"), ("《民法典》", "188", CIVIL, "第一百八十八条"),
    ("民法典", "第一千二百六十条", CIVIL, "第一千二百六十条"), ("劳动合同法", "第47条第3款", LABOR_CONTRACT, "第四十七条"),
    ("刑法", "第一百三十三条之一", CRIMINAL, "第一百三十三条之一"), ("刑法", "133条之一", CRIMINAL, "第一百三十三条之一"),
    ("刑法", "第一百三十三条", CRIMINAL, "第一百三十三条"), ("担保制度解释", "第七条", GUARANTEE, "第七条"),
    # the whole citation in the law field
    ("《公司法》第八十四条", "", COMPANY, "第八十四条"), ("公司法第84条第2款", None, COMPANY, "第八十四条"),
    ("《中华人民共和国民法典》第一百八十八条", "", CIVIL, "第一百八十八条"),
])
def test_resolve_finds_the_article(corpus, law, article, title, number):
    found, ref, art = corpus.resolve(law, article)
    assert found is the(corpus, title)
    assert art is not None and art.no == number and ref.article == number
    assert found.get(ref) is art


def test_resolve_keeps_the_paragraph_and_item(corpus):
    law, ref, art = corpus.resolve("公司法", "第八十四条第二款")
    assert (ref.n, ref.paragraph, ref.item) == (84, 2, 0) and art is law.get(ArticleRef(84))
    _, ref, _ = corpus.resolve("民法典", "第一千零七十九条第三款第（二）项")
    assert (ref.n, ref.paragraph, ref.item) == (1079, 3, 2)


@pytest.mark.parametrize("law,article", [
    ("不存在的法", "第一条"), ("合同法", "第五十二条"), ("", "第八十四条"), (None, "84"), ("公司法解释", "第一条"), ("解释", "第一条"), ("x" * 500, "第一条"),
])
def test_resolve_unknown_law(corpus, law, article):
    found, ref, art = corpus.resolve(law, article)
    assert found is None and ref is not None and art is None


@pytest.mark.parametrize("article", ["", None, "不是条号", "第零条", "0", "第84条、第85条", 10000, True, "第" + "一" * 100 + "条", "x" * 500])
def test_resolve_unparseable_article(corpus, article):
    found, ref, art = corpus.resolve("公司法", article)
    assert found is the(corpus, COMPANY) and ref is None and art is None


@pytest.mark.parametrize("law,article", [
    ("公司法", "第九百九十九条"), ("公司法", "第二百六十七条"), ("公司法", 9999), ("民法典", "第一千二百六十一条"),
    ("公司法", "第八十四条之一"),                   # a 之一 that does not exist must not fall back to the plain article
    ("刑法", "第一百三十三条之九"),
])
def test_resolve_article_beyond_the_law(corpus, law, article):
    found, ref, art = corpus.resolve(law, article)
    assert found is corpus.resolve_law(law) and found is not None
    assert ref is not None and art is None


@pytest.mark.parametrize("law,article", [(None, None), ("", ""), ("   ", "   "), ("不存在的法", "不是条号")])
def test_resolve_nothing_at_all(corpus, law, article):
    assert corpus.resolve(law, article) == (None, None, None)


@pytest.mark.parametrize("value", ABSURD, ids=ABSURD_IDS)
def test_resolve_survives_absurd_input(corpus, value):
    for law, article in [(value, value), (value, "第一条")]:
        found, ref, art = call(corpus.resolve, law, article)
        check_resolved(corpus, found, ref, art)
        assert found is None and art is None
    check_resolved(corpus, *call(corpus.resolve, "公司法", value))        # 123 is an article number, most of the rest are not


@pytest.mark.parametrize("law,article,present,absent", [
    ("公司法", "第八十四条", "三十日内未答复的，视为放弃优先购买权", "过半数同意"),       # 2023 revision: consent of the other shareholders is gone
    ("公司法", "第八十四条", "书面通知其他股东", None),
    ("民法典", "第六百八十条", "借款合同对支付利息没有约定的，视为没有利息", None),
    ("民法典", "第一百八十八条", "诉讼时效期间为三年", None),
    ("劳动合同法", "第四十七条", "经济补偿", None),
    ("刑法", "第二百六十四条", "盗窃公私财物", None),
    ("刑法", "第一百三十三条之一", "在道路上驾驶机动车", None),
    ("刑法", "第三百九十条", "对监察、行政执法、司法工作人员行贿的", None),             # Amendment (XII), in force 2024-03-01
    ("《行政复议法》", "第二十三条", "申请政府信息公开，行政机关不予公开", None),          # 2023 revision
    ("商标法", "第七十二条", "均属侵犯注册商标专用权", None),
    ("反不正当竞争法", "第十条", "商业秘密", None),
    ("治安管理处罚法", "第五十一条", "殴打他人的", None),
])
def test_articles_carry_the_text_in_force(corpus, law, article, present, absent):
    """Spot checks on well-known rules and on rules that changed recently (the latter were wrong in the previous bank)."""
    _, _, art = corpus.resolve(law, article)
    assert art is not None and present in art.text
    assert absent is None or absent not in art.text


@pytest.mark.parametrize("task,gold", [(sample.TASK, sample.GOLD), (sample.TASK2, sample.GOLD2)], ids=["zz_001", "zz_002"])
def test_sample_tasks_cite_articles_that_exist_and_say_what_is_quoted(corpus, task, gold):
    for basis in task.provenance["basis"]:
        _, _, art = corpus.resolve(basis["law"], basis["article"])
        assert art is not None and basis["quote"] in art.text
    key = next(f for f in task.fields if f.type == "citation").key[0]
    keyed, answered = corpus.resolve(key["law"], key["article"]), corpus.resolve(gold["basis"]["law"], gold["basis"]["article"])
    assert keyed[2] is not None and keyed[2] is answered[2], "full title and short name are the same citation"


# ----------------------------------------------------------------------------------------------- search
@pytest.mark.parametrize("query,title,n,suffix", [
    ("公司法第八十四条", COMPANY, 84, 0), ("刑法第二百六十四条", CRIMINAL, 264, 0), ("民法典第一百八十八条", CIVIL, 188, 0),
    ("《公司法》第84条", COMPANY, 84, 0), ("《中华人民共和国民法典》第188条", CIVIL, 188, 0), ("公司法 第 84 条", COMPANY, 84, 0),
    ("公司法第８４条", COMPANY, 84, 0), ("新公司法第八十四条", COMPANY, 84, 0), ("公司法（2023年修订）第八十四条第二款", COMPANY, 84, 0),
    ("根据公司法第八十四条的规定，股东对外转让股权要通知谁", COMPANY, 84, 0), ("公司法第八十四条 优先购买权", COMPANY, 84, 0),
    ("民诉法第一百二十二条", CIVIL_PROCEDURE, 122, 0), ("劳动合同法第47条第3款", LABOR_CONTRACT, 47, 0), ("民法典第一千二百六十条", CIVIL, 1260, 0),
    ("刑法第一百三十三条之一", CRIMINAL, 133, 1), ("担保制度解释第七条", GUARANTEE, 7, 0), ("公司法解释（三）第十三条", COMPANY_INTERP_3, 13, 0),
    ("社会保险法第十条", SOCIAL_INSURANCE, 10, 0),                    # not 保险法, although the name ends with it
    ("劳动争议调解仲裁法第二十七条", LABOR_DISPUTE, 27, 0),            # not 仲裁法
    ("公司法定代表人越权的，依据民法典第五百零四条", CIVIL, 504, 0),      # the law named right before the number, not the one further left
])
def test_search_puts_a_named_article_first(corpus, query, title, n, suffix):
    hits = corpus.search(query, top_k=5)
    check_hits(corpus, hits, 5)
    assert hits, query
    _, law, art = hits[0]
    assert law is the(corpus, title) and (art.ref.n, art.ref.suffix) == (n, suffix), (query, law.title, art.no)


@pytest.mark.parametrize("query,expected", [
    ("劳动合同法第四十六条、第四十七条", [(LABOR_CONTRACT, 46), (LABOR_CONTRACT, 47)]),
    ("《民法典》第188条和第189条", [(CIVIL, 188), (CIVIL, 189)]),
    ("《公司法》第84条和《民法典》第188条", [(COMPANY, 84), (CIVIL, 188)]),
    ("公司法第八十四条 公司法第八十四条 民法典第一百八十八条", [(COMPANY, 84), (CIVIL, 188)]),     # named twice, listed once
])
def test_search_puts_several_named_articles_first_in_order(corpus, query, expected):
    hits = corpus.search(query, top_k=6)
    check_hits(corpus, hits, 6)
    assert [(law.title, art.ref.n) for _, law, art in hits[:len(expected)]] == expected


@pytest.mark.parametrize("query,title,n", [
    # 最高人民法院关于行政诉讼证据若干问题的规定 is not 最高人民法院关于民事诉讼证据的若干规定 (short: 证据规定)
    pytest.param("行政诉讼证据规定第十条", CIVIL_EVIDENCE, 10, id="admin-evidence-rules"),
    # the interpretation on financial leasing is not the one on leases of urban housing (short: 租赁合同解释)
    pytest.param("融资租赁合同解释第五条", URBAN_LEASE, 5, id="financial-lease-interpretation"),
    # 农村土地承包经营纠纷调解仲裁法 is not 劳动争议调解仲裁法 (short: 调解仲裁法)
    pytest.param("农村土地承包经营纠纷调解仲裁法第十八条", LABOR_DISPUTE, 18, id="rural-land-arbitration-law"),
])
def test_search_does_not_match_a_law_by_the_tail_of_another_name(corpus, query, title, n):
    """The query names a document outside the corpus; a document inside goes by the last few characters of that name."""
    namesake = the(corpus, title)
    hits = corpus.search(query, top_k=3)
    check_hits(corpus, hits, 3)
    assert not (hits and hits[0][1] is namesake and hits[0][2].ref.n == n), f"{query} -> 《{namesake.title}》{hits[0][2].no}"


@pytest.mark.parametrize("query,title,n", [
    ("三十日内未答复的，视为放弃优先购买权", COMPANY, 84),
    ("借款合同对支付利息没有约定", CIVIL, 680),
    ("诉讼时效期间为三年", CIVIL, 188),
    ("经济补偿按劳动者在本单位工作的年限，每满一年支付一个月工资", LABOR_CONTRACT, 47),
    ("股东向股东以外的人转让股权 优先购买权", COMPANY, 84),
    ("租赁期限最长多少年", CIVIL, 705),
    ("正当防卫 不负刑事责任", CRIMINAL, 20),
])
def test_search_finds_a_rule_from_its_wording(corpus, query, title, n):
    hits = corpus.search(query, top_k=8)
    check_hits(corpus, hits, 8)
    assert any(law is the(corpus, title) and art.ref.n == n for _, law, art in hits), (query, ids(hits))


@pytest.mark.parametrize("query,title,n", [
    ("违反法律、行政法规的强制性规定的民事法律行为无效", CIVIL, 153),     # 反法, short for 反不正当竞争法, sits inside 违反法律
    ("公司法定代表人超越权限订立的合同", CIVIL, 504),                    # 公司法 sits inside 公司 + 法定代表人
    ("公司法 诉讼时效期间为三年", CIVIL, 188),                          # a law named as a word of its own is a preference, not a filter
])
def test_search_is_not_restricted_by_a_law_name_inside_the_query(corpus, query, title, n):
    hits = corpus.search(query, top_k=8)
    check_hits(corpus, hits, 8)
    assert any(law is the(corpus, title) and art.ref.n == n for _, law, art in hits), (query, ids(hits))


@pytest.mark.parametrize("query,law", [
    ("清算组", "公司法"), ("清算组", "《中华人民共和国公司法》"), ("诉讼时效", "民法典"), ("经济补偿", "劳动合同法"), ("夫妻共同债务", "婚姻家庭编解释（一）"),
    ("公司法定代表人超越权限订立的合同", "公司法"),
    ("民法典第一百八十八条", "公司法"),              # an article of another law is not let in through its number
    ("诉讼时效期间为三年 民法典", "公司法"),
])
def test_search_law_argument_restricts_results(corpus, query, law):
    scope = corpus.resolve_law(law)
    hits = corpus.search(query, law=law, top_k=10)
    check_hits(corpus, hits, 10)
    assert hits and all(found is scope for _, found, _ in hits), (query, law, ids(hits))


def test_search_law_argument_takes_an_id_and_a_bare_article_number(corpus):
    civil = the(corpus, CIVIL)
    assert all(law is civil for _, law, _ in corpus.search("诉讼时效", law=civil.id))
    for query in ["第一百八十八条", "188条", "第188条第1款"]:
        hits = corpus.search(query, law="民法典", top_k=3)
        assert hits and hits[0][1] is civil and hits[0][2].ref.n == 188, query


@pytest.mark.parametrize("law", ["不存在的法", "合同法", "解释", "公司法解释", "x" * 500, 123, ["公司法"]])
def test_search_in_an_unknown_law_finds_nothing(corpus, law):
    """An unknown law= must not quietly widen the search to the whole corpus."""
    assert corpus.search("清算组 诉讼时效 合同", law=law) == []


@pytest.mark.parametrize("query", ["", "   ", "\n\t", "\u3000", "，。！？", "《》", "……", "()[]{}", "!!!", "、、、", "——", ".*", "?", "\\", "😀", "\x00", None])
def test_search_for_nothing_returns_nothing(corpus, query):
    assert corpus.search(query) == []
    assert corpus.search(query, law="公司法") == []


@pytest.mark.parametrize("top_k", [1, 2, 5, 20])
def test_search_returns_exactly_top_k_when_there_is_enough(corpus, top_k):
    hits = corpus.search("合同", top_k=top_k)
    check_hits(corpus, hits, top_k)
    assert len(hits) == top_k
    assert len(corpus.search("合同", law="民法典", top_k=top_k)) == top_k


def test_search_top_k_also_limits_named_articles(corpus):
    hits = corpus.search("劳动合同法第四十六条、第四十七条、第四十八条", top_k=2)
    assert [art.ref.n for _, _, art in hits] == [46, 47]
    assert len(corpus.search("公司法第八十四条 优先购买权", top_k=1)) == 1


def test_search_smaller_top_k_is_a_prefix_of_a_larger_one(corpus):
    for query in ["诉讼时效", "公司法第八十四条 优先购买权"]:
        long = corpus.search(query, top_k=12)
        assert len(long) == 12
        for k in (1, 3, 7):
            assert ids(corpus.search(query, top_k=k)) == ids(long)[:k], (query, k)


@pytest.mark.parametrize("top_k", [0, -3])
def test_search_with_a_non_positive_top_k_does_not_raise(corpus, top_k):
    assert len(call(corpus.search, "合同", top_k=top_k)) <= 1


@pytest.mark.parametrize("query,law", [
    ("三十日内未答复的，视为放弃优先购买权", None), ("公司法第八十四条 优先购买权", None), ("合同", None), ("清算组", "公司法"), ("的", None),
])
def test_search_is_deterministic(corpus, query, law):
    first, second = corpus.search(query, law=law, top_k=15), corpus.search(query, law=law, top_k=15)
    assert [(score, lw.id, art.no) for score, lw, art in first] == [(score, lw.id, art.no) for score, lw, art in second]


def test_search_gives_the_same_ranking_from_a_fresh_load(toy, tmp_path):
    again = Corpus.load(write_corpus(tmp_path / "again", TOY))
    for query in ["样本合同 书面形式", "合同", "样本法第三条", "价款约定不明确"]:
        first, second = toy.search(query), again.search(query)
        assert first and [(score, lw.id, art.no) for score, lw, art in first] == [(score, lw.id, art.no) for score, lw, art in second]


def test_search_within_one_law_does_not_narrow_later_searches(tmp_path):
    """Whatever search remembers between calls, a search limited to one law must leave the next one whole."""
    fresh = Corpus.load(write_corpus(tmp_path / "c", TOY))
    scoped = fresh.search("书面形式", law="样本法")
    assert {law.id for _, law, _ in scoped} == {"sample_law"}
    assert {law.id for _, law, _ in fresh.search("书面形式")} == {"sample_law", "interp_sample_1"}
    assert {law.id for _, law, _ in fresh.search("书面形式", law="样本法解释（一）")} == {"interp_sample_1"}
    assert ids(fresh.search("书面形式", law="样本法")) == ids(scoped)


@pytest.mark.parametrize("query,law", [
    ("删去", None), ("（删去）", None), ("已删除", None), ("删", None), ("删除", "样本法"), ("第二条 第四条", None),
    pytest.param("样本法第二条", None, id="named-with-its-law"),
    pytest.param("第四条", "样本法", id="numbered-within-law"),
])
def test_search_never_returns_a_deleted_article(toy, query, law):
    """第二条 （删去） and 第四条 （已删除） are placeholders: there is no rule in them to find."""
    hits = toy.search(query, law=law, top_k=10)
    check_hits(toy, hits, 10)
    assert not [(lw.id, art.no, art.text) for _, lw, art in hits if deleted(art.text)]


def test_deleted_articles_of_the_real_corpus_are_not_ranked(corpus):
    stubs = [(law, a) for law in corpus.laws.values() for a in law.articles if deleted(a.text)]
    queries = [("删去", None), ("（删去）", None), ("已删除", None)] + [("删去", law.id) for law, _ in stubs[:3]]
    for query, law in queries:
        hits = corpus.search(query, law=law, top_k=30)
        assert not [(lw.id, art.no) for _, lw, art in hits if deleted(art.text)], (query, law)


def test_toy_search_is_scoped_and_reads_numbers_like_the_real_one(toy):
    sample_law, first = toy.laws["sample_law"], toy.laws["interp_sample_1"]
    assert all(law is first for _, law, _ in toy.search("书面形式", law="样本法解释（一）")) and toy.search("书面形式", law="样本法解释（一）")
    assert toy.search("书面形式", law="样本法解释") == []                       # the ambiguous short name is not a scope
    assert ids(toy.search("样本法第5条", top_k=1)) == [("sample_law", "第五条")]
    assert ids(toy.search("样本法第三条之一", top_k=1)) == [("sample_law", "第三条之一")]
    assert ids(toy.search("《样本法》第三条", top_k=1)) == [("sample_law", "第三条")]
    assert any(law is sample_law and art.no == "第三条" for _, law, art in toy.search("样本合同应当采用书面形式"))


# ------------------------------------------------------------------------------------ problems and stats
def test_problems_is_a_list_of_messages(corpus):
    found = corpus.problems()
    assert isinstance(found, list)
    assert all(isinstance(p, str) and any(law_id in p for law_id in corpus.laws) for p in found), "each message names its document"
    assert corpus.problems() == found


def test_problems_finds_nothing_wrong_with_sound_data(toy, tmp_path):
    assert toy.problems() == []                # deleted placeholders and 之一 articles are not defects
    assert Corpus.load(write_corpus(tmp_path / "c", [law_file("sound_law", "中华人民共和国完好法", SOUND)])).problems() == []


@pytest.mark.parametrize("articles,fields", [
    pytest.param(SOUND, {"effective": ""}, id="no-effective-date"),
    pytest.param(SOUND, {"effective": "2026年1月1日"}, id="effective-date-not-iso"),
    pytest.param(SOUND, {"effective": "2027-06-01"}, id="effective-after-reference-date"),
    pytest.param([], {}, id="no-articles"),
    pytest.param([SOUND[0], ("第三条", "本法自公布之日起施行。")], {}, id="gap-in-numbering"),
    pytest.param([SOUND[1], SOUND[0]], {}, id="out-of-order"),
    pytest.param([SOUND[0], SOUND[0], SOUND[1]], {}, id="number-used-twice"),
    pytest.param([SOUND[0], ("第二条", "  ")], {}, id="empty-article"),
    pytest.param([SOUND[0], ("第二条", "本法自公布之日起施")], {}, id="text-cut-off"),
    pytest.param([("第一条", "为了规范样本活动，制定本法。\n附则"), SOUND[1]], {}, id="heading-appendix"),
    pytest.param([("第一条", "为了规范样本活动，制定本法。\n二、样本合同的订立"), SOUND[1]], {}, id="heading-numbered-part"),
    pytest.param([("第一条", "为了规范样本活动，制定本法。\n第二章 样本合同"), SOUND[1]], {}, id="heading-chapter-with-space"),
    pytest.param([("第一条", "为了规范样本活动，制定本法。\n（二）样本合同的履行"), SOUND[1]], {}, id="heading-bracketed-section"),
])
def test_problems_reports_a_defect(tmp_path, articles, fields):
    broken = Corpus.load(write_corpus(tmp_path / "c", [law_file("broken_law", "中华人民共和国残缺法", articles, **fields)]))
    found = broken.problems()
    assert found and all(isinstance(p, str) and "broken_law" in p for p in found)


def test_stats_agree_with_the_loaded_corpus(corpus):
    stats = corpus.stats()
    articles = [a for law in corpus.laws.values() for a in law.articles]
    assert stats["as_of"] == corpus.as_of
    assert stats["laws"] == len(corpus.laws) > 0
    assert stats["articles"] == len(articles) == sum(len(law.articles) for law in corpus.laws.values())
    assert stats["characters"] == sum(len(a.text) for a in articles) > 0


def test_stats_of_the_toy_corpus(toy):
    texts = [text for d in TOY for text in (a["text"] for a in d["articles"])]
    assert toy.stats() == {"as_of": AS_OF, "laws": 3, "articles": 9, "characters": sum(len(t) for t in texts)}


def test_an_empty_corpus_is_usable():
    empty = Corpus([], as_of=AS_OF)
    assert empty.resolve_law("公司法") is None
    assert empty.resolve("公司法", "第一条") == (None, ArticleRef(1), None)
    assert empty.search("合同") == [] and empty.search("公司法第一条", law="公司法") == []
    assert empty.problems() == []
    assert empty.stats() == {"as_of": AS_OF, "laws": 0, "articles": 0, "characters": 0}


# ------------------------------------------------------------------------------------------- robustness
def test_resolving_never_raises_on_fuzzed_input(corpus, toy):
    texts = fuzz_strings(seed=20270101, n=1500)
    for which in (corpus, toy):
        for a, b in zip(texts, reversed(texts)):
            law = call(which.resolve_law, a)
            assert law is None or which.laws.get(law.id) is law
            check_resolved(which, *call(which.resolve, a, b))
            check_resolved(which, *call(which.resolve, "公司法" if which is corpus else "样本法", b))


def test_search_never_raises_on_fuzzed_input(toy):
    texts = fuzz_strings(seed=84, n=1000) + fuzz_strings(seed=188, n=40, longest=3000)
    for i, text in enumerate(texts):
        check_hits(toy, call(toy.search, text, top_k=5), 5)
        scoped = call(toy.search, text, law="样本法", top_k=1 + i % 7)
        check_hits(toy, scoped, 1 + i % 7)
        assert all(law.id == "sample_law" for _, law, _ in scoped)
        if text and toy.resolve_law(text) is None:
            assert call(toy.search, "合同", law=text) == [], repr(text)


def test_search_of_the_real_corpus_never_raises_on_fuzzed_input(corpus):
    """Only a handful here: a pair of characters the corpus has not been asked about before costs a pass over every article."""
    company = the(corpus, COMPANY)
    for i, text in enumerate(fuzz_strings(seed=680, n=40, longest=8) + fuzz_strings(seed=264, n=2, longest=100)):
        check_hits(corpus, call(corpus.search, text, top_k=4), 4)
        hits = call(corpus.search, text, law="公司法", top_k=1 + i % 6)
        check_hits(corpus, hits, 1 + i % 6)
        assert all(law is company for _, law, _ in hits)


@pytest.mark.parametrize("value", ABSURD, ids=ABSURD_IDS)
def test_search_survives_absurd_input(corpus, value):
    check_hits(corpus, call(corpus.search, value, top_k=3), 3)
    check_hits(corpus, call(corpus.search, value, law="民法典", top_k=3), 3)
    scoped = call(corpus.search, "合同", law=value, top_k=3)
    check_hits(corpus, scoped, 3)
    if not value:
        assert len(scoped) == 3                                        # no law= at all: the whole corpus is searched
    elif not (isinstance(value, str) and not value.strip()):          # (a blank string may be read either way)
        assert scoped == []                                            # a law= that names nothing finds nothing


def test_very_long_input(corpus):
    assert corpus.resolve_law("公" * 1_000_000) is None
    assert corpus.resolve("公司法" * 100_000, "第一条")[0] is None
    assert corpus.resolve("公司法", "第" + "九" * 100_000 + "条")[1:] == (None, None)
    assert corpus.search("合同", law="公" * 1_000_000) == []
    hits = corpus.search("合同" * 100_000, top_k=3)                    # only the head of an over-long query is read
    check_hits(corpus, hits, 3)
    assert len(hits) == 3
    hits = corpus.search("公司法第八十四条" * 20_000, top_k=3)
    check_hits(corpus, hits, 3)
    assert ids(hits)[0] == (the(corpus, COMPANY).id, "第八十四条")


# ---------------------------------------------------------------------------- replies, and articles named in running text
def test_replies_are_stored_by_their_numbered_points(corpus):
    """The official text of a 批复 has no articles. Point 一 is stored as 第一条 and keeps its own marker, so nothing in the text is ours."""
    replies = [law for law in corpus.laws.values() if law.title.endswith("批复")]
    assert len(replies) >= 5
    for law in replies:
        assert [a.ref.n for a in law.articles] == list(range(1, len(law.articles) + 1)), law.title
        if len(law.articles) > 1:
            assert all(a.text.startswith(f"{a.no[1:-1]}、") for a in law.articles), law.title


@pytest.mark.parametrize("text, expected", [
    ("甲依据公司法第八十四条主张优先购买权", [("company_law", "第八十四条")]),
    ("根据《中华人民共和国民法典》第一百八十八条和公司法第84条", [("civil_code", "第一百八十八条"), ("company_law", "第八十四条")]),
    ("合同第八条约定了违约金", []),
    ("公司法规定了优先购买权", []),
])
def test_named_articles_finds_statutes_and_not_contract_clauses(corpus, text, expected):
    assert [(law.id, art.no) for law, art in corpus.named_articles(text)] == expected
