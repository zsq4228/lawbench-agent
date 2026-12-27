"""Parsing and normalising statute citations.

A citation is compared as (law, article). Writing style never matters:
《公司法》第84条第2款, 《中华人民共和国公司法》第八十四条第二款 and 公司法 84 条 are the same citation.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

_CN = "零一二三四五六七八九"
_NUM = "零〇一二两三四五六七八九十百千"
_ORD = "一二三四五六七八九十"
_D = "[一二三四五六七八九]"
# A numeral below ten thousand as statutes write it: 一千二百六十, 一百零五, 十二, 二十.
_FORMAL = re.compile(rf"(?:({_D})千)?(零)?(?:({_D})百)?(零)?(?:({_D})?(十))?(零)?({_D})?")
MAX_ARTICLE = 9999


def cn2int(s: str) -> int:
    """Chinese numeral below ten thousand to int: 一百三十三 -> 133, 一〇八四 -> 1084.

    Raises ValueError for anything that is not a well-formed numeral, so a slip such as
    一百零八十四 is rejected instead of being read as some other article.
    """
    s = str(s).replace("〇", "零").replace("两", "二")
    if not s:
        raise ValueError("empty numeral")
    if all(ch in _CN for ch in s):            # digits written one by one: 五〇六
        if len(s) > 4:
            raise ValueError(f"numeral too long: {s!r}")
        return int("".join(str(_CN.index(ch)) for ch in s))
    m = _FORMAL.fullmatch(s)
    if not m:
        raise ValueError(f"not a Chinese numeral: {s!r}")
    thousands, z1, hundreds, z2, tens_digit, ten, z3, ones = m.groups()
    # 零 stands for a skipped place and for nothing else
    if z1 and (hundreds or not (ten or ones) or not thousands):
        raise ValueError(f"misplaced 零: {s!r}")
    if z2 and (ten or not ones or not (hundreds or thousands)):
        raise ValueError(f"misplaced 零: {s!r}")
    if z3:
        raise ValueError(f"misplaced 零: {s!r}")
    if z1 and z2:
        raise ValueError(f"misplaced 零: {s!r}")
    # a skipped place must be written: 一百五 is not 105
    if ones and not ten and (hundreds or thousands) and not (z1 or z2):
        raise ValueError(f"ambiguous numeral: {s!r}")
    if ten and thousands and not hundreds and not z1:
        raise ValueError(f"ambiguous numeral: {s!r}")
    value = 0
    if thousands:
        value += _CN.index(thousands) * 1000
    if hundreds:
        value += _CN.index(hundreds) * 100
    if ten:
        value += (_CN.index(tens_digit) if tens_digit else 1) * 10
    if ones:
        value += _CN.index(ones)
    return value


def int2cn(n: int) -> str:
    """int to Chinese numeral as statutes write it: 105 -> 一百零五, 12 -> 十二."""
    if not 0 < n <= MAX_ARTICLE:
        raise ValueError("article numbers run from 1 to 9999")
    digits, out = str(n), ""
    units = ["", "十", "百", "千"]
    for i, ch in enumerate(digits):
        d = int(ch)
        if d:
            out += _CN[d] + units[len(digits) - i - 1]
        elif out and not out.endswith("零") and any(int(c) for c in digits[i:]):
            out += "零"
    return out[1:] if out.startswith("一十") else out


def _to_int(token: str, limit: int = MAX_ARTICLE) -> int:
    token = token.strip()
    n = int(token) if token.isdigit() else cn2int(token)
    if not 0 < n <= limit:
        raise ValueError(f"out of range: {token!r}")
    return n


@dataclass(frozen=True)
class ArticleRef:
    """An article number with optional 之N suffix, paragraph (款) and item (项)."""

    n: int
    suffix: int = 0          # 第一百三十三条之一 -> suffix 1
    paragraph: int = 0       # 第二款 -> 2 (0 = not specified)
    item: int = 0            # 第（三）项 -> 3 (0 = not specified)

    @property
    def article(self) -> str:
        s = f"第{int2cn(self.n)}条"
        return s + (f"之{int2cn(self.suffix)}" if self.suffix else "")

    def __str__(self) -> str:
        s = self.article
        if self.paragraph:
            s += f"第{int2cn(self.paragraph)}款"
        if self.item:
            s += f"第（{int2cn(self.item)}）项"
        return s


_N = rf"[0-9]{{1,4}}|[{_NUM}]{{1,9}}"
_ARTICLE = re.compile(
    rf"第?(?<![0-9{_NUM}万亿])({_N})条"
    rf"(?:之({_N}))?"
    rf"(?:第?({_N})款)?"
    rf"(?:第?[（(]?({_N})[)）]?项)?"
)
# what stands between two article numbers when several are named: 第84、85条, 第84条/85, 第84条以及第85条
_SEP = r"(?:[、，,;；/和及与或至到\-—~～]|以及|或者)+"
_MORE = re.compile(rf"^{_SEP}(?:第?(?:{_N})(?:条|$)|之(?:{_N}))")
_LIST_BEFORE = re.compile(rf"(?:^|第)?(?:{_N})(?:条)?{_SEP}第?$|(?:^|第)(?:{_N})$")
_NAME_END = re.compile(r"(?:法|典|条例|规定|解释|细则|办法|规则|批复|决定|[)）》〉>\]〕])$")
# 第一百三十三条（之一）, 第133条之（一）: another article than the one read so far. 第133条之第一款 and 第133条之规定 are not meant.
_LOOSE_SUFFIX = re.compile(rf"\W*第?\W*之\W*[0-9{_NUM}壹贰叁]")
# 公司法第八十八条第一款不溯及适用的批复: the article is part of a document's name
_IN_A_TITLE = re.compile(r"[^，,：:。；;]*(?:批复|解释|答复)(?:[（(][^（）()]*[)）])?[》〉]?$")
_SPLIT_NUMBER = re.compile(rf"[0-9]\s+[0-9]|[{_NUM}]\s+[{_NUM}]")
_MAX_LEN = 60


def _str(value: object) -> str:
    """str() that cannot fail: Python refuses to print integers of more than 4,300 digits."""
    try:
        return str(value)
    except ValueError:
        return ""


def _clean(text: object) -> str:
    """Full-width digits and letters to ASCII, 條 to 条, no white space."""
    t = unicodedata.normalize("NFKC", _str(text)).replace("條", "条")
    return re.sub(r"\s+", "", t)


def _ref(m: re.Match) -> ArticleRef | None:
    try:
        return ArticleRef(
            n=_to_int(m.group(1)),
            suffix=_to_int(m.group(2), 99) if m.group(2) else 0,
            paragraph=_to_int(m.group(3), 99) if m.group(3) else 0,
            item=_to_int(m.group(4), 99) if m.group(4) else 0,
        )
    except ValueError:
        return None


def parse_article(text: object) -> ArticleRef | None:
    """Parse one article reference: '第84条第2款', '第八十四条', '84', '第一百三十三条之一第一款第（二）项'.

    Returns None when the text is not an article reference or names more than one article
    ('第84条、第85条', '第84、85条', '原第七十一条，现第八十四条'): a citation is one article.
    """
    if isinstance(text, bool) or not isinstance(text, (str, int)):
        return None
    if isinstance(text, int):
        return ArticleRef(text) if 0 < text <= MAX_ARTICLE else None
    raw = text
    if len(raw) > _MAX_LEN or _SPLIT_NUMBER.search(unicodedata.normalize("NFKC", raw)):
        return None
    t = _clean(raw)
    if not t:
        return None
    if re.fullmatch(r"[0-9]{1,4}", t):
        return ArticleRef(int(t)) if int(t) > 0 else None
    if re.fullmatch(rf"[{_NUM}]{{1,9}}", t):
        try:
            return ArticleRef(_to_int(t))
        except ValueError:
            return None
    matches = list(_ARTICLE.finditer(t))
    if len(matches) != 1:
        return None
    m = matches[0]
    before, after = t[: m.start()], t[m.end():]
    if _LIST_BEFORE.search(before) or _MORE.match(after) or _LOOSE_SUFFIX.match(after):
        return None
    if before and not m.group(0).startswith("第") and not _NAME_END.search(before):
        return None                              # 某一条, 这两条: a count, not a number
    return _ref(m)


def find_articles(text: object) -> list[tuple[int, int, ArticleRef]]:
    """Every article reference in a piece of text, as (start, end, ref) on the cleaned text returned by clean_text()."""
    t = _clean(text)
    out = []
    for m in _ARTICLE.finditer(t):
        ref = _ref(m)
        if ref is not None:
            out.append((m.start(), m.end(), ref))
    return out


def clean_text(text: object) -> str:
    return _clean(text)


_PUNCT = str.maketrans({"(": "（", ")": "）", "﹝": "〔", "﹞": "〕", "[": "〔", "]": "〕", "【": "〔", "】": "〕"})
_VERSION_NOTE = re.compile(r"（[^（）]*(?:修订|修正|修改|公布|施行|通过|版|\d{4})[^（）]*）$")
_YEAR_PREFIX = re.compile(r"^(?:\d{4}年?(?:修订|修正|版)?的?|现行的?|最新的?|新修[订正]的?|修[订正]后的?|新|两高|最高人民法院|最高法院?|最高院)+(?=.{2})")
_NUMBER_SUFFIX = re.compile(r"(?<=[\u4e00-\u9fff）]{4})法释〔\d{4}〕\d+号$")
_CIVIL_CODE_BOOK = re.compile(r"(?<=民法典)[·、]?（?第?(?:[一二三四五六七]编)?(?:总则|物权|合同|人格权|婚姻家庭|继承|侵权责任)?编?）?$")
_CRIMINAL_CODE_PART = re.compile(r"(?<=刑法)[·、]?（?(?:总则|分则)）?$")


def law_key(name: object) -> str:
    """Canonical key for matching law names.

    Title marks, spaces, the state prefix and a trailing version note such as （2023年修订） are dropped,
    so 《中华人民共和国公司法》（2023年12月29日修订）, <公司法> and 公司法 give the same key.
    """
    s = unicodedata.normalize("NFKC", _str(name or "")).translate(_PUNCT)
    s = re.sub(r"\s+", "", s)
    s = re.sub(r"[<>〈〉《》“”\"']", "", s)
    s = _VERSION_NOTE.sub("", s)
    s = s.replace("中华人民共和国", "")
    s = s.replace("最高人民法院最高人民检察院", "最高人民法院、最高人民检察院")
    return s


def strip_book(key: str) -> str:
    """A key that names a book of the Civil Code (民法典合同编) or a part of the Criminal Law (刑法分则), reduced to the law."""
    m = _CIVIL_CODE_BOOK.search(key)
    if m and "编" in m.group():
        return key[: m.start()]
    return _CRIMINAL_CODE_PART.sub("", key)


def law_key_loose(name: object) -> str:
    """A more forgiving key, tried only when law_key finds nothing.

    A leading qualifier (2023年, 现行, 新修订的, 两高), a document number at the end, the name of a book of the code
    and the words 若干 and 的 do not count: 适用法律问题的解释 and 适用法律若干问题的解释 are one name.
    """
    k = strip_book(_NUMBER_SUFFIX.sub("", _YEAR_PREFIX.sub("", law_key(name))))
    return re.sub(r"若干|的", "", k)


def _is_reply_title(name: str) -> bool:
    """Whether the text is the title of one reply (批复). Such a title may itself name an article: 关于公司法第八十八条…的批复."""
    if not re.search(r"批复[》〉]?$", name) or re.search(r"[、，,；;和及]《|[》〉][、，,；;和及]", name):
        return False
    depth = 0
    for i, ch in enumerate(name):
        depth += (ch in "《〈") - (ch in "》〉")
        if name[0] in "《〈" and depth == 0 and i < len(name) - 1:      # the first title ends before the text does: two titles
            return False
    return depth == 0


def split_citation(text: object) -> tuple[str, ArticleRef | None]:
    """Split a free-form citation such as '《公司法》第84条第2款' into (law name, article)."""
    raw = _str(text or "").strip()
    if len(raw) > 200:
        return raw, None
    t = _clean(raw)
    matches = list(_ARTICLE.finditer(t))
    if not matches:
        return raw, None
    if len(matches) > 1 and matches[-1].end() == len(t) and _is_reply_title(t[: matches[-1].start()]):
        return t[: matches[-1].start()], _ref(matches[-1])
    m = matches[0]
    before = t[: m.start()]
    several = _LIST_BEFORE.search(before)
    if several:                                           # 第84、85条: neither number is "the" article
        return before[: several.start()].strip("，,：:"), None
    name = before.strip("，,：:")
    after = t[m.end():]
    if len(matches) > 1 or _MORE.match(after):            # more than one article named
        return name, None
    if _LOOSE_SUFFIX.match(after):
        return name, None
    if _IN_A_TITLE.match(after):
        return raw, None
    return name, _ref(m)


def one_string(law: object, article: object) -> tuple[str, ArticleRef | None]:
    """The citation in the law field of an answer that wrote everything there (law: 公司法第八十四条, article: 第二款 or 见前).

    An article field with a number of its own that cannot be read (第84、85条) is not overruled: then there is no article.
    """
    own = re.sub(rf"第?[（(]?(?:{_N})[)）]?[款项]", "", _clean(article))
    if re.search(rf"[0-9{_NUM}]", own):
        return _str(law or "").strip(), None
    return split_citation(law)
