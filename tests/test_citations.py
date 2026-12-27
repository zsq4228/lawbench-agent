"""lawbench_agent.citations: numerals, article references, law-name keys and free-form citations.

What the scorer needs from this module: one article is the same article however it is written, several articles
in one field are never read as one, two different laws never share a key, and nothing raises on model output.
"""

import random
import time

import pytest

from lawbench_agent.citations import MAX_ARTICLE, ArticleRef, clean_text, cn2int, find_articles, int2cn, law_key, law_key_loose, parse_article, split_citation
from tests import sample

FULLWIDTH = str.maketrans("0123456789", "０１２３４５６７８９")


def fields(ref):
    return (ref.n, ref.suffix, ref.paragraph, ref.item)


# ---------------------------------------------------------------------------------------------------------- numerals
NUMERALS = [
    (1, "一"), (2, "二"), (9, "九"), (10, "十"), (11, "十一"), (12, "十二"), (19, "十九"), (20, "二十"), (21, "二十一"), (47, "四十七"), (84, "八十四"),
    (99, "九十九"), (100, "一百"), (101, "一百零一"), (105, "一百零五"), (110, "一百一十"), (111, "一百一十一"), (120, "一百二十"), (188, "一百八十八"),
    (200, "二百"), (506, "五百零六"), (577, "五百七十七"), (680, "六百八十"), (999, "九百九十九"), (1000, "一千"), (1001, "一千零一"), (1005, "一千零五"),
    (1010, "一千零一十"), (1077, "一千零七十七"), (1100, "一千一百"), (1101, "一千一百零一"), (1260, "一千二百六十"), (2002, "二千零二"), (9009, "九千零九"),
    (9090, "九千零九十"), (9900, "九千九百"), (9999, "九千九百九十九"),
]


@pytest.mark.parametrize("n,cn", NUMERALS)
def test_numerals_as_statutes_write_them(n, cn):
    assert int2cn(n) == cn
    assert cn2int(cn) == n


def test_numerals_round_trip_over_the_whole_range():
    seen = set()
    for n in range(1, MAX_ARTICLE + 1):
        cn = int2cn(n)
        assert cn2int(cn) == n, (n, cn)
        assert set(cn) <= set("零一二三四五六七八九十百千") and not cn.startswith("一十") and not cn.endswith("零"), (n, cn)
        seen.add(cn)
    assert len(seen) == MAX_ARTICLE


@pytest.mark.parametrize("cn,n", [("五〇六", 506), ("五零六", 506), ("一〇八四", 1084), ("一二六〇", 1260), ("八四", 84), ("二〇", 20), ("一〇〇", 100), ("九九九九", 9999)])
def test_digits_written_one_by_one(cn, n):
    assert cn2int(cn) == n


@pytest.mark.parametrize("cn,n", [("两百", 200), ("两千零二", 2002)])
def test_liang_is_read_as_two(cn, n):
    assert cn2int(cn) == n


@pytest.mark.parametrize("bad", [
    "", "一百零八十四", "一百五", "一千五", "一千五十", "一千二百五", "一千零零五", "一千零二百", "十十", "十一十", "二二十", "一百一百", "九千九百九十九十",
    "百", "千", "十百", "百十", "千百十", "一百零", "二十零", "零十", "一万", "一万零一", "一二三四五", "84", "８４", "八十4", "8十四", "abc", "八十四条", "第八十四",
    "八.四", "负八", "-八", "一百 零五", "壹佰", "廿", "十，二",
])
def test_malformed_numerals_are_rejected(bad):
    """A slip such as 一百零八十四 or 一百五 must not be read as some other article."""
    with pytest.raises(ValueError):
        cn2int(bad)


@pytest.mark.parametrize("bad", [" 十二", "十二 ", "\t十二", "十 二", "十二\r\n", "十二\n", "十二\u3000"])
def test_cn2int_does_not_ignore_white_space(bad):
    with pytest.raises(ValueError):
        cn2int(bad)


@pytest.mark.parametrize("n", [0, -1, -84, MAX_ARTICLE + 1, 10 ** 9])
def test_int2cn_only_writes_article_numbers(n):
    with pytest.raises(ValueError):
        int2cn(n)


# ----------------------------------------------------------------------------------------------- one article, many ways
@pytest.mark.parametrize("text", [
    "第八十四条", "第84条", "84", "八十四", "84条", "八十四条", "第 84 条", " 第 八十四 条 ", "第\u300084\u3000条", "第\xa084\xa0条", "\t第84条\n", "第８４条", "８４",
    "第八十四條", "第84條", "第８４條", "第八四条", "第084条", "第八十四条。", "第八十四条之规定", "第八十四条的规定",
])
def test_one_article_many_spellings(text):
    assert parse_article(text) == ArticleRef(84)


@pytest.mark.parametrize("text,paragraph,item", [
    ("第八十四条第二款", 2, 0), ("第84条第2款", 2, 0), ("84条2款", 2, 0), ("第八十四条 第二款", 2, 0), ("第八十四条第（一）项", 0, 1), ("第84条第(1)项", 0, 1),
    ("第八十四条第一项", 0, 1), ("第八十四条第二款第（一）项", 2, 1), ("第84条第2款第1项", 2, 1), ("第８４條第２款第（１）项", 2, 1),
    ("第八十四条第二款、第三款", 2, 0), ("第八十四条第一款和第二款", 1, 0), ("第八十四条第一、二款", 0, 0),
])
def test_paragraph_and_item_do_not_change_the_article(text, paragraph, item):
    ref = parse_article(text)
    assert ref is not None and ref.article == "第八十四条" and (ref.n, ref.suffix) == (84, 0)
    assert (ref.paragraph, ref.item) == (paragraph, item)


@pytest.mark.parametrize("text", ["第一百二十条之一", "第120条之一", "第一百二十条之1", "第120条之1", "一百二十条之一", "120条之一", "第 120 條 之 一", "第一百二十条之一第二款"])
def test_sub_article_is_an_article_of_its_own(text):
    ref = parse_article(text)
    assert ref is not None and (ref.n, ref.suffix) == (120, 1) and ref.article == "第一百二十条之一"
    assert ref != parse_article("第一百二十条") and parse_article("第一百二十条").suffix == 0
    assert (ref.n, ref.suffix) != fields(parse_article("第一百二十条之二"))[:2]


def test_canonical_form():
    ref = parse_article("第133条之一第1款第(2)项")
    assert fields(ref) == (133, 1, 1, 2)
    assert ref.article == "第一百三十三条之一" and str(ref) == "第一百三十三条之一第一款第（二）项"
    assert str(parse_article("84条2款")) == "第八十四条第二款" and str(parse_article("84")) == "第八十四条"
    assert parse_article("第四百九十七条第一项").item == 1


@pytest.mark.parametrize("text,n", [("《公司法》第八十四条", 84), ("公司法第84条第2款", 84), ("公司法 84 条", 84), ("《中华人民共和国民法典》第六百八十条", 680), ("民法典第一千零七十七条", 1077)])
def test_law_name_in_front_of_the_article(text, n):
    ref = parse_article(text)
    assert ref is not None and (ref.n, ref.suffix) == (n, 0)


@pytest.mark.parametrize("text,n", [("《公司法解释（三）》第十三条", 13), ("《劳动争议司法解释（一）》第三十二条", 32), ("公司法解释三第13条", 13)])
def test_law_name_with_an_ordinal_in_front_of_the_article(text, n):
    """A judicial interpretation numbered （一）/（三） is a law name like any other: 《公司法》第八十四条 parses, so must these."""
    ref = parse_article(text)
    assert ref is not None and (ref.n, ref.suffix) == (n, 0)


@pytest.mark.parametrize("value,n", [(84, 84), (1, 1), (MAX_ARTICLE, MAX_ARTICLE), ("1", 1), ("9999", 9999), ("第九千九百九十九条", 9999)])
def test_integers_and_bounds(value, n):
    assert parse_article(value) == ArticleRef(n)


def test_real_article_numbers_parse_in_both_scripts(corpus):
    for law in corpus.laws.values():
        for art in law.articles:
            arabic = f"第{art.ref.n}条" + (f"之{art.ref.suffix}" if art.ref.suffix else "")
            assert parse_article(art.no) == art.ref, (law.id, art.no)
            assert parse_article(arabic) == art.ref, (law.id, arabic)


# -------------------------------------------------------------------------------------------------- not one article
@pytest.mark.parametrize("text", [
    "第84条、第85条", "第84、85条", "原第七十一条，现第八十四条", "第84条和第85条", "第84条及第85条", "第84条或者第85条", "第84条以及第85条", "第84条，第85条",
    "第84条；第85条", "第84条 第85条", "第84条\n第85条", "第84条第85条", "第84条/第85条", "第84/85条", "第84条或85条", "84条和85条", "第84条、85", "第84条和第85",
    "84、85", "84,85", "84，85", "84/85", "84和85", "84或85", "第八十四、八十五条", "第八十四条、第八十五条第二款", "第八十四条第一款、第八十五条",
    "第84条（原第71条）", "《公司法》第84条、《民法典》第188条", "第一百二十条之一、第一百二十条之二",
])
def test_several_articles_are_not_one_citation(text):
    assert parse_article(text) is None


@pytest.mark.parametrize("text", ["第八十四条/八十五", "第84条/85", "第84条；85", "第84条或者85", "第84条以及85"])
def test_second_article_without_the_word_tiao_is_still_a_second_article(text):
    """第84条、85 is refused; the same hedge written with another separator must be refused too."""
    assert parse_article(text) is None


@pytest.mark.parametrize("text", ["84 85", "84\n85", "第84 85条"])
def test_two_numbers_are_not_glued_into_one(text):
    """Removing white space must not turn articles 84 and 85 into article 8485."""
    assert parse_article(text) is None


@pytest.mark.parametrize("text", ["第一百二十条之一、之二", "第一百二十条之一和之二", "第120条之一至之六"])
def test_several_sub_articles_are_not_one_citation(text):
    assert parse_article(text) is None


@pytest.mark.parametrize("text", [
    "第84条至第86条", "第84-86条", "第84条-第86条", "84-86", "第八十四条至第八十六条", "第八十四至八十六条", "第84~86条", "84～86", "84—86", "第84条到第86条", "第84条至86",
])
def test_ranges_are_not_one_citation(text):
    assert parse_article(text) is None


@pytest.mark.parametrize("text", [
    "10000", "第10000条", "第10084条", "99999", "第12345条", "第一万条", "第一万零八十四条", 10000, 10 ** 30,     # above MAX_ARTICLE
    "0", "00", "0000", "第0条", "第零条", "零", "〇", 0,                                                    # zero
    "-84", "－84", "−84", "-1", -1, -84,                                                                  # negative
])
def test_out_of_range_numbers(text):
    assert parse_article(text) is None


@pytest.mark.parametrize("text", [
    "", " ", "\n", "条", "第条", "第第", "没有条号", "abc", "公司法", "第一百零八十四条", "第一百五条", "第十十条", "一百五", "十十", "第84条之零", "第84条之一百",
    "第三人", "第二款", "第一项", "第84款", "84项", "第84章", "第84节", "84元", "200000元", "30日", "三十日", "3年", "84%", "84.5", "3.85%", "50,000",
    "2026-10-08", "2026年10月8日",
])
def test_not_an_article(text):
    assert parse_article(text) is None


@pytest.mark.parametrize("text", ["第84条" + "x" * 100, "x" * 1000 + "第84条", "第84条" * 30, "9" * 100, "一" * 100, "第" + "9" * 5000 + "条", "第84条" + "x" * 100000])
def test_very_long_strings_are_not_articles(text):
    assert parse_article(text) is None


@pytest.mark.parametrize("value", [None, True, False, [], {}, (), [84], [84, 85], {"n": 84}, 84.5, float("nan"), float("inf"), b"84", object()])
def test_non_strings_are_not_articles(value):
    assert parse_article(value) is None


@pytest.mark.parametrize("value", [["第84条"], ("第84条",), {"article": "第84条"}])
def test_a_container_holding_an_article_is_not_an_article(value):
    """The field is a string or an int. [84] is refused, so ['第84条'] must be refused as well."""
    assert parse_article(value) is None


# ------------------------------------------------------------------------------------------------------ running text
def test_find_articles_in_running_text():
    text = "根据《公司法》第八十四条和《民法典》第188条第一款，以及刑法第一百二十条之一。"
    found = find_articles(text)
    assert [fields(ref) for _, _, ref in found] == [(84, 0, 0, 0), (188, 0, 1, 0), (120, 1, 0, 0)]
    assert [text[s:e] for s, e, _ in found] == ["第八十四条", "第188条第一款", "第一百二十条之一"]      # this text has nothing to clean


def test_find_articles_positions_are_on_the_cleaned_text():
    text = "依 《民法典》 第 １８８ 條 第 一 款 、 第一百八十九条\n办理"
    cleaned = clean_text(text)
    assert cleaned == "依《民法典》第188条第一款、第一百八十九条办理"
    found = find_articles(text)
    assert [(cleaned[s:e], fields(ref)) for s, e, ref in found] == [("第188条第一款", (188, 0, 1, 0)), ("第一百八十九条", (189, 0, 0, 0))]


@pytest.mark.parametrize("text,expected", [
    ("第84条、第85条", [84, 85]), ("第八十四条至第八十六条", [84, 86]), ("公司法84条", [84]), ("合同第三条约定", [3]), ("第一章 总则 第一条 为了规范", [1]),
    ("第二条第三人", [2]), ("第八十四条之日起", [84]), ("《民法典》第一千零七十七条", [1077]),
])
def test_find_articles_numbers(text, expected):
    assert [(ref.n, ref.suffix) for _, _, ref in find_articles(text)] == [(n, 0) for n in expected]


@pytest.mark.parametrize("text", [
    "善意第三人不受影响", "第三人", "第三方", "第一款", "第二项", "依照前条第一款、第二项的规定", "本条第三款第（二）项", "同条第二款", "第三章 第二节", "第四编 人格权",
    "2026年10月8日支付人民币200000元", "借款金额 200000 元，期限自 2026 年 1 月 1 日起一年", "2026-10-08", "2023年12月29日修订", "¥1,000,000.00",
    "年利率3.85%，期限12个月，违约金50000.00元", "三十日内未答复的，视为放弃优先购买权", "诉讼时效期间为三年", "附条件的民事法律行为", "符合下列条件之一",
    "本条例自公布之日起施行", "第一顺序继承人", "第十四届全国人民代表大会常务委员会第七次会议", "第一百零八十四条", "第0条", "第零条", "", "条条条条", "第第第",
])
def test_find_articles_no_false_positives(text):
    assert find_articles(text) == []


@pytest.mark.parametrize("text", ["第10001条", "第12345条", "《公司法》第10084条", "第一万二千条"])
def test_a_number_above_the_limit_is_not_cut_down_to_an_article(text):
    """第10001条 is not article 1 and 第一万二千条 is not article 2000."""
    assert find_articles(text) == []
    assert split_citation(text)[1] is None
    assert parse_article(text) is None


def test_clean_text():
    assert clean_text(" 第 ８４ 條\t第（１）项\n") == "第84条第(1)项"
    assert clean_text("Ａｂｃ\u3000１２３") == "Abc123"
    assert clean_text("") == ""


# --------------------------------------------------------------------------------------------------------- law names
SAME_LAW = [
    ["公司法", "《公司法》", "《中华人民共和国公司法》", "中华人民共和国公司法", " 公司法 ", "公 司 法", "公司法\u3000", "\t公司法\n", "<公司法>", "〈公司法〉", "“公司法”",
     "中华人民共和国 公司法", "《中华人民共和国公司法》（2023年12月29日修订）", "公司法（2023年修订）", "公司法(2023年修订)", "公司法 (2023 年修订)", "公司法（2023年修订)",
     "公司法（2023修正）", "公司法（2023）", "公司法(2023年版)", "公司法（2024年7月1日起施行）", "《公司法》（2023年修正）"],
    ["最高人民法院、最高人民检察院关于办理盗窃刑事案件适用法律若干问题的解释", "最高人民法院最高人民检察院关于办理盗窃刑事案件适用法律若干问题的解释",
     "最高人民法院 最高人民检察院关于办理盗窃刑事案件适用法律若干问题的解释", "最高人民法院、 最高人民检察院关于办理盗窃刑事案件适用法律若干问题的解释",
     "最高人民法院 、 最高人民检察院关于办理盗窃刑事案件适用法律若干问题的解释", "《最高人民法院、最高人民检察院关于办理盗窃刑事案件适用法律若干问题的解释》"],
    ["最高人民法院关于适用《中华人民共和国民法典》有关担保制度的解释", "最高人民法院关于适用〈中华人民共和国民法典〉有关担保制度的解释",
     "最高人民法院关于适用<中华人民共和国民法典>有关担保制度的解释", "最高人民法院关于适用《民法典》有关担保制度的解释", "最高人民法院关于适用民法典有关担保制度的解释",
     "《最高人民法院关于适用〈中华人民共和国民法典〉有关担保制度的解释》", "最高人民法院关于适用《中华人民共和国民法典》有关担保制度的解释（2020年12月25日通过）"],
    ["民法典婚姻家庭编解释（一）", "民法典婚姻家庭编解释(一)", "《民法典婚姻家庭编解释（一）》", "民法典婚姻家庭编解释 （一）", "民法典婚姻家庭编解释（一）（2020年通过）",
     "民法典婚姻家庭编解释（一）(2021年1月1日起施行)"],
    ["法释〔2020〕26号", "法释[2020]26号", "法释【2020】26号", "法释﹝2020﹞26号", "法释〔2020〕 26 号", "法释〔２０２０〕２６号"],
]


@pytest.mark.parametrize("names", SAME_LAW, ids=[g[0][:12] for g in SAME_LAW])
def test_law_names_compare_without_decoration(names):
    keys = {name: law_key(name) for name in names}
    assert len(set(keys.values())) == 1, keys
    assert law_key(names[0]) != ""


DIFFERENT_LAWS = [
    ("公司法", "合伙企业法"), ("民法典", "民法典婚姻家庭编解释（一）"), ("民法典婚姻家庭编解释（一）", "民法典婚姻家庭编解释（二）"), ("公司法", "公司法解释（三）"),
    ("公司法解释（三）", "公司法解释"), ("公司法解释（二）", "公司法解释（三）"), ("劳动法", "劳动合同法"), ("劳动合同法", "劳动合同法实施条例"), ("刑法", "刑事诉讼法"),
    ("行政诉讼法", "行政复议法"), ("民法典", "民法典总则编解释"), ("法释〔2020〕26号", "法释〔2020〕28号"), ("法释〔2020〕26号", "法释〔2025〕26号"),
    ("最高人民法院关于适用《中华人民共和国民法典》婚姻家庭编的解释（一）", "最高人民法院关于适用《中华人民共和国民法典》婚姻家庭编的解释（二）"),
    ("最高人民法院关于适用《中华人民共和国民法典》婚姻家庭编的解释（一）", "中华人民共和国民法典"),
    ("最高人民法院关于适用《中华人民共和国公司法》若干问题的规定（三）", "中华人民共和国公司法"),
]


@pytest.mark.parametrize("a,b", DIFFERENT_LAWS)
@pytest.mark.parametrize("decorate", ["{}", "《{}》", "《{}》（2023年修订）", "中华人民共和国{}", "现行{}", "新{}", "2023年{}"])
def test_different_laws_never_share_a_key(a, b, decorate):
    a, b = decorate.format(a), decorate.format(b)
    assert law_key(a) != law_key(b)
    assert law_key_loose(a) != law_key_loose(b)


@pytest.mark.parametrize("name", [
    "现行公司法", "现行的公司法", "新公司法", "2023年公司法", "2023公司法", "2023年修订的公司法", "2023年修正的《中华人民共和国公司法》", "2023年版公司法",
    "现行《公司法》", "新《公司法》", "《新公司法》", "新 公司法", "公司法", "《中华人民共和国公司法》（2023年修订）",
])
def test_loose_key_drops_a_leading_qualifier(name):
    assert law_key_loose(name) == law_key("公司法")


@pytest.mark.parametrize("name", ["现行公司法", "新公司法", "2023年公司法"])
def test_plain_key_keeps_the_qualifier(name):
    """The qualifier is only dropped on the second try, so a name that really starts with 新 is looked up as written first."""
    assert law_key(name) != law_key("公司法")


@pytest.mark.parametrize("name", ["新", "新法", "现行", "2023年", "2023", "2023年修订的"])
def test_loose_key_never_strips_a_name_down_to_nothing(name):
    assert law_key_loose(name) != ""


@pytest.mark.parametrize("value", [None, "", " ", "《》", "\n\t"])
def test_empty_law_name_has_an_empty_key(value):
    assert law_key(value) == "" and law_key_loose(value) == ""


def test_real_law_names_keep_distinct_keys_under_decoration(corpus):
    laws = list(corpus.laws.values())
    for key in (law_key, law_key_loose):
        assert len({key(law.title) for law in laws}) == len(laws)
    for law in laws:
        assert law_key(law.title) and law_key(law.title.replace("中华人民共和国", "")) == law_key(law.title)
        for name in [law.title, *law.aliases, law.doc_no]:
            if name:
                assert law_key(f"《{name}》（2023年修订）") == law_key(f" {name} ") == law_key(name), name
                for decorated in (f"现行《{name}》", f"新修订的{name}", f"《{name}》（2023年修订）"):
                    assert law_key_loose(decorated) == law_key_loose(name) != "", name


# ----------------------------------------------------------------------------------------------- free-form citations
@pytest.mark.parametrize("text,law,expected", [
    ("《公司法》第八十四条", "公司法", (84, 0, 0, 0)),
    ("《民法典》第577条", "民法典", (577, 0, 0, 0)),
    ("公司法第84条第2款", "公司法", (84, 0, 2, 0)),
    ("中华人民共和国公司法 第八十四条", "公司法", (84, 0, 0, 0)),
    ("《中华人民共和国公司法》（2023年修订）第八十四条第二款", "公司法", (84, 0, 2, 0)),
    ("公司法：第84条", "公司法", (84, 0, 0, 0)),
    ("公司法，第84条", "公司法", (84, 0, 0, 0)),
    ("公司法 84 条", "公司法", (84, 0, 0, 0)),
    ("公司法\n第84条", "公司法", (84, 0, 0, 0)),
    ("《民法典》第一千零七十七条", "民法典", (1077, 0, 0, 0)),
    ("《民法典》第六百八十条第二款、第三款", "民法典", (680, 0, 2, 0)),
    ("《劳动合同法》第４７條", "劳动合同法", (47, 0, 0, 0)),
    ("《刑法》第120条之一第2款", "刑法", (120, 1, 2, 0)),
    ("《劳动争议司法解释（一）》第三十二条", "劳动争议司法解释（一）", (32, 0, 0, 0)),
    ("公司法解释（三）第13条", "公司法解释（三）", (13, 0, 0, 0)),
    ("最高人民法院关于适用《中华人民共和国民法典》婚姻家庭编的解释（一）第二十六条", "最高人民法院关于适用《中华人民共和国民法典》婚姻家庭编的解释（一）", (26, 0, 0, 0)),
    ("法释〔2020〕26号第三十二条", "法释〔2020〕26号", (32, 0, 0, 0)),
    ("《公司法》第八十四条：三十日内未答复的，视为放弃优先购买权", "公司法", (84, 0, 0, 0)),
    ("第八十四条", "", (84, 0, 0, 0)),
])
def test_split_free_form_citation(text, law, expected):
    name, ref = split_citation(text)
    assert law_key(name) == law_key(law)
    assert ref is not None and fields(ref) == expected


@pytest.mark.parametrize("text", ["", " ", None, "garbage", "!!!", "条", "第条", "没有条号的文字", "公司法", "《公司法》", "《公司法》第一百零八十四条", "《公司法》第0条", "x" * 201,
                                  "《公司法》第84条" + "。" * 200])
def test_split_garbage_gives_no_article(text):
    name, ref = split_citation(text)
    assert isinstance(name, str) and ref is None


@pytest.mark.parametrize("text", ["公司法", "《公司法》", "《公司法》第一百零八十四条", "《公司法》第0条"])
def test_split_keeps_the_law_name_when_the_article_is_unusable(text):
    assert law_key(split_citation(text)[0]) == law_key("公司法")


@pytest.mark.parametrize("text", [
    "《公司法》第84条、第85条", "《公司法》第84条和《民法典》第188条", "《公司法》第84条至第86条", "《公司法》第84条、85", "公司法第84条或第85条", "原第七十一条，现第八十四条",
    "《公司法》第八十四条（原第七十一条）",
])
def test_split_several_articles_gives_no_article(text):
    assert split_citation(text)[1] is None


@pytest.mark.parametrize("text", [
    "《公司法》第八十八条、《关于公司法第八十八条的批复》第一条", "《公司法》第八十八条和《关于管辖的批复》第一条",
    "《公司法》第八十八条《关于管辖的批复》第一条", "公司法第八十八条，管辖批复第一条、第二条",
])
def test_an_article_and_a_reply_are_two_citations(text):
    """The title of a reply may contain an article number, but an article followed by a reply is still two citations."""
    assert split_citation(text)[1] is None


@pytest.mark.parametrize("text", ["《公司法》第84、85条", "《公司法》第八十四、八十五条", "《公司法》第84-86条"])
def test_split_shorthand_for_several_articles_gives_no_article(text):
    """第84、85条 names articles 84 and 85; it is not a citation of article 85 of a law called 《公司法》第84、."""
    assert split_citation(text)[1] is None


def test_split_real_citations(corpus):
    for law in corpus.laws.values():
        for name in [law.title, *law.aliases, law.doc_no]:
            if not name:
                continue
            for art in (law.articles[0], law.articles[-1]):
                arabic = f"第{art.ref.n}条" + (f"之{art.ref.suffix}" if art.ref.suffix else "")
                for text in (f"《{name}》{art.no}", f"{name}{art.no}", f"{name} {arabic}"):
                    got_name, ref = split_citation(text)
                    assert ref == art.ref and law_key(got_name) == law_key(name), text


@pytest.mark.parametrize("task,gold", [(sample.TASK, sample.GOLD), (sample.TASK2, sample.GOLD2)], ids=["zz_001", "zz_002"])
def test_sample_answer_and_key_are_the_same_citation(task, gold):
    """The key gives the full title, the answer the everyday name."""
    key = next(f for f in task.fields if f.type == "citation").key[0]
    assert key["law"] != gold["basis"]["law"] and law_key(key["law"]) == law_key(gold["basis"]["law"])
    ref = parse_article(key["article"])
    assert ref is not None and ref == parse_article(gold["basis"]["article"])


@pytest.mark.parametrize("law,article,quote", [
    ("《中华人民共和国公司法》", "第八十四条", "三十日内未答复的，视为放弃优先购买权"),
    ("公司法", 84, "三十日内未答复的，视为放弃优先购买权"),
    ("公司法（2023年修订）", "第84条第2款", "三十日内未答复的，视为放弃优先购买权"),
    ("新公司法", "８４", "三十日内未答复的，视为放弃优先购买权"),
    (" 公 司 法 ", "八十四", "三十日内未答复的，视为放弃优先购买权"),
    ("《公司法》第八十四条", "", "三十日内未答复的，视为放弃优先购买权"),
    ("民法典", "第680條", "借款合同对支付利息没有约定的，视为没有利息"),
    ("《民法典》第六百八十条第二款", "", "借款合同对支付利息没有约定的，视为没有利息"),
    ("现行《中华人民共和国民法典》", "188", "诉讼时效期间为三年"),
    ("中华人民共和国民法典（2020年5月28日通过）", "第一百八十八条第一款", "诉讼时效期间为三年"),
    ("劳动合同法", "第四十七条", "经济补偿"),
    ("<劳动合同法>", "47条", "经济补偿"),
])
def test_every_spelling_reaches_the_same_real_article(corpus, law, article, quote):
    """End to end through the corpus: the spellings above are one citation each, whatever the style."""
    _, ref, art = corpus.resolve(law, article)
    assert ref is not None and art is not None
    assert quote in art.text


# -------------------------------------------------------------------------------------------------------- properties
def _number(rng, k):
    return rng.choice([str(k), str(k).translate(FULLWIDTH), int2cn(k)])


def _spelling(rng, n, suffix, paragraph, item):
    """One of the many ways of writing the same reference (always with 条, so that it also works after a law name)."""
    parts = [rng.choice(["第", "第", ""]), _number(rng, n), rng.choice(["条", "條"])]
    if suffix:
        parts += ["之", _number(rng, suffix)]
    if paragraph:
        parts += ["第", _number(rng, paragraph), "款"]
    if item:
        parts += ["第", rng.choice(["（{}）", "({})", "{}"]).format(_number(rng, item)), "项"]
    gap = rng.choice(["", "", " ", "\u3000"])
    return gap.join(parts)


def test_writing_style_never_matters():
    rng = random.Random(20270101)
    for _ in range(400):
        n = rng.choice([rng.randint(1, 30), rng.randint(1, 1300), rng.randint(1, MAX_ARTICLE)])
        want = ArticleRef(n, rng.choice([0, 0, 0, rng.randint(1, 12)]), rng.choice([0, 0, rng.randint(1, 15)]), rng.choice([0, 0, rng.randint(1, 15)]))
        text = _spelling(rng, *fields(want))
        assert parse_article(text) == want, text
        assert parse_article(str(want)) == want and parse_article(want.article) == ArticleRef(want.n, want.suffix), str(want)
        name, ref = split_citation("《公司法》" + text)
        assert (law_key(name), ref) == (law_key("公司法"), want), text
        sentence = "根据《公司法》" + text + "的规定，应当书面通知。"
        cleaned = clean_text(sentence)
        assert [(cleaned[s:e], ref) for s, e, ref in find_articles(sentence)] == [(clean_text(text), want)], sentence


ALPHABET = list("零〇一二两三四五六七八九十百千万第条條款项之0123456789０１２３４５６７８９（）()《》〈〉<>〔〕[]【】、，,。；;：:和及与或至到-—~～/ \t\n\u3000年月日元%.'\"") + [
    "中华人民共和国", "最高人民法院", "最高人民检察院", "公司法", "民法典", "解释", "修订", "现行", "新", "2023年", "abc", "\x00", "\ud800", "\U0001f600", "①", "㈠", "𝟠", "٣", "é", "\u200b",
]


def _junk(rng):
    length = rng.choice((0, 1, 1, 2, 2, 3, 3, 5, 5, 8, 8, 13, 13, 30, 59, 60, 61, 199, 200, 201, 400))
    return "".join(rng.choice(ALPHABET) for _ in range(length))


def _check_everything(value):
    """Call every function on one value and check what comes back. Only cn2int may raise, and only ValueError."""
    ref = parse_article(value)
    assert ref is None or isinstance(ref, ArticleRef)
    if ref is not None:
        assert 1 <= ref.n <= MAX_ARTICLE and 0 <= ref.suffix <= 99 and 0 <= ref.paragraph <= 99 and 0 <= ref.item <= 99
        assert parse_article(str(ref)) == ref

    cleaned = clean_text(value)
    assert isinstance(cleaned, str) and not any(ch.isspace() for ch in cleaned) and "條" not in cleaned
    last_end = 0
    for start, end, found in find_articles(value):
        assert last_end <= start < end <= len(cleaned)
        assert parse_article(cleaned[start:end]) == found            # every span is itself one well-formed reference
        last_end = end

    key, loose = law_key(value), law_key_loose(value)
    assert isinstance(key, str) and isinstance(loose, str)
    assert key.endswith(loose) and bool(loose) == bool(key)         # the loose key only ever drops a prefix, never the whole name

    name, ref2 = split_citation(value)
    assert isinstance(name, str) and (ref2 is None or isinstance(ref2, ArticleRef))
    if ref2 is not None:
        assert 1 <= ref2.n <= MAX_ARTICLE and str(ref2)

    try:
        n = cn2int(value)
    except ValueError:
        pass
    else:
        assert isinstance(n, int) and 0 <= n <= MAX_ARTICLE


def test_nothing_raises_on_arbitrary_text():
    rng = random.Random(4228)
    for _ in range(1200):
        value = _junk(rng)
        try:
            _check_everything(value)
        except Exception as exc:                                    # name the input: the seed alone is no help when reading a report
            raise AssertionError(f"failed on {value.encode('unicode_escape').decode()!r}: {exc!r}") from exc


def test_title_marks_spaces_and_state_prefix_never_matter_on_arbitrary_text():
    rng = random.Random(84)
    for _ in range(600):
        value = _junk(rng)
        key = law_key(value)
        assert law_key(f"《{value}》") == key == law_key(f" {value}\n") == law_key("中华人民共和国" + value), value.encode("unicode_escape").decode()


@pytest.mark.parametrize("value", [
    None, True, False, 0, 84, -1, 10 ** 30, 3.5, float("nan"), float("inf"), [], ["第84条"], [84, 85], {}, {"law": "公司法", "article": "第84条"}, (84,), b"84",
    object(), {84}, 2 + 3j, "\ud800", "\x00",
], ids=lambda value: type(value).__name__)
def test_nothing_raises_on_values_that_are_not_text(value):
    _check_everything(value)


def test_nothing_raises_on_an_integer_too_long_to_print():
    """Python refuses to turn an int of more than 4300 digits into text; such an answer is simply not an article."""
    huge = 10 ** 5000
    assert parse_article(huge) is None
    assert find_articles(huge) == []
    assert split_citation(huge)[1] is None
    assert isinstance(law_key(huge), str) and isinstance(law_key_loose(huge), str)


@pytest.mark.parametrize("text", [
    "一" * 5000, "9" * 5000, "第八十四条" * 1000, "第84条、" * 1000, "第84条之" * 1000, "第84条第2" * 800, "公司法（" + "修订" * 2500, "（修订" * 1600, "（" * 5000,
    "2023年" * 1200, " " * 5000 + "第84条", "《" * 2500 + "》" * 2500,
], ids=lambda s: s[:6])
def test_long_input_is_handled_promptly(text):
    """No pattern may blow up on a long answer (the bound is loose: each call takes milliseconds today)."""
    started = time.perf_counter()
    for function in (parse_article, find_articles, clean_text, law_key, law_key_loose, split_citation):
        function(text)
    assert time.perf_counter() - started < 2.0


@pytest.mark.parametrize("name", ["民法典合同编", "《民法典》合同编", "中华人民共和国民法典（合同编）", "《中华人民共和国民法典·合同编》", "民法典第三编合同", "民法典第三编", "新民法典总则编"])
def test_a_book_of_the_civil_code_is_the_civil_code(corpus, name):
    assert corpus.resolve_law(name) is corpus.resolve_law("民法典")


@pytest.mark.parametrize("name", ["民法典合同编通则", "民法典合同编解释（九）", "合同编", "合同法", "民法典合同", "刑法修正案（十二）", "若干", "的"])
def test_what_is_not_a_book_of_a_code_is_not_reduced_to_the_code(corpus, name):
    assert corpus.resolve_law(name) is None


@pytest.mark.parametrize("name,law", [
    ("刑法分则", "刑法"), ("新修订的公司法", "公司法"), ("最新的《公司法》", "公司法"), ("修订后的公司法", "公司法"),
    ("最高人民法院关于审理劳动争议案件适用法律若干问题的解释（一）", "最高人民法院关于审理劳动争议案件适用法律问题的解释（一）"),
    ("最高人民法院关于审理民间借贷案件适用法律若干问题的规定 法释〔2020〕17号", "最高人民法院关于审理民间借贷案件适用法律若干问题的规定"),
    ("两高关于办理诈骗刑事案件具体应用法律若干问题的解释", "最高人民法院、最高人民检察院关于办理诈骗刑事案件具体应用法律若干问题的解释"),
])
def test_common_variants_of_a_name_are_recognised(corpus, name, law):
    assert corpus.resolve_law(name) is corpus.resolve_law(law) is not None


def test_every_name_a_document_answers_to_leads_to_it(corpus):
    for law in corpus.laws.values():
        for name in (law.title, *law.aliases):
            assert corpus.resolve_law(name) is law, name


# ----------------------------------------------------------------------------------------------- numbers that must not be read as another article
@pytest.mark.parametrize("text", ["第一百三十三条（之一）", "第133条之(一)", "第一百三十三条第之一", "第一百三十三条“之一”", "第一百三十三條之壹", "第133条 之 （一）"])
def test_an_oddly_written_suffix_is_refused_not_dropped(text):
    assert parse_article(text) is None and split_citation("刑法" + text)[1] is None


@pytest.mark.parametrize("text,ref", [("第一百三十三条之一", (133, 1)), ("第133条之第一款", (133, 0)), ("第一百三十三条之规定", (133, 0)), ("第一百三十三条（第一款）", (133, 0))])
def test_what_only_looks_like_a_suffix_is_still_read(text, ref):
    got = parse_article(text)
    assert (got.n, got.suffix) == ref


@pytest.mark.parametrize("title", ["公司法第88条第1款不溯及适用的批复", "公司法第八十八条第一款批复", "《公司法》第88条溯及力的批复（法释〔2024〕15号）"])
def test_an_article_inside_the_title_of_a_document_is_not_the_cited_article(corpus, title):
    assert split_citation(title) == (title, None)
    for article in ("全文", "第一款", "唯一条款"):
        assert corpus.resolve(title, article)[2] is None


@pytest.mark.parametrize("law,article,found", [
    ("公司法第八十四条", "见前", "第八十四条"), ("公司法第八十四条", "第二款", "第八十四条"), ("公司法第八十四条", "第84条第2款", "第八十四条"),
    ("公司法第八十四条", "第八十四条、第八十五条", None), ("公司法第八十四条", "84、85", None), ("公司法第八十四条", "第八十五条", None),
])
def test_an_article_written_into_the_law_field_counts_only_if_the_article_field_agrees(corpus, law, article, found):
    art = corpus.resolve(law, article)[2]
    assert (art and art.no) == found
