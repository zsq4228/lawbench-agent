"""The statute corpus: official texts as in force on the benchmark's reference date.

Every answer key in the question bank points into this corpus, and every citation an agent
submits is resolved against it. A citation that cannot be resolved here does not exist as
far as the benchmark is concerned.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from lawbench_agent.citations import ArticleRef, clean_text, find_articles, law_key, law_key_loose, one_string, parse_article, split_citation, strip_book

DATA_DIR = Path(__file__).resolve().parent / "data"
CORPUS_DIR = DATA_DIR / "corpus"


@dataclass
class Article:
    no: str                      # 第八十四条 / 第一百三十三条之一
    ref: ArticleRef
    path: list[str]
    text: str                    # paragraphs separated by "\n"
    note: str = ""               # editorial note, used only where a later act formally repealed part of the article


@dataclass
class Law:
    id: str
    title: str
    kind: str
    effective: str
    published: str = ""
    version: str = ""
    doc_no: str = ""
    issuer: str = ""
    source_url: str = ""
    aliases: list[str] = field(default_factory=list)
    annex: str = ""              # text the official file carries after the last article (lists, schedules)
    articles: list[Article] = field(default_factory=list)
    _by_ref: dict[tuple[int, int], Article] = field(default_factory=dict, repr=False)

    def get(self, ref: ArticleRef) -> Article | None:
        return self._by_ref.get((ref.n, ref.suffix))

    def names(self) -> list[str]:
        """Every name this law answers to (used for resolving citations)."""
        out = [self.title, *self.aliases]
        if self.doc_no:
            out.append(self.doc_no)
        t = self.title
        for prefix in ("最高人民法院、最高人民检察院关于", "最高人民法院关于"):
            if t.startswith(prefix):
                out += [t[len(prefix):], "关于" + t[len(prefix):]]
        seen: dict[str, None] = {}
        for name in out:
            for v in _variants(name):
                seen.setdefault(v)
        return list(seen)


_ORDINALS = "一二三四五六七八九十"


def _variants(name: str) -> list[str]:
    """Common ways of writing one name: 解释/司法解释, （一）/一/1, with or without 民法典 in front."""
    short = re.sub(r"(?<!公)司法解释", "解释", name)          # 公司法解释 already is the short form
    forms = {name, short}
    if "解释" in short and not short.startswith("最高人民"):
        forms.add(short.replace("解释", "司法解释"))
    for f in sorted(forms):      # a copy: the loop adds to the set
        if f.startswith("民法典") and len(f) > 5 and not f.startswith("民法典》"):
            forms.add(f[3:])
    for f in sorted(forms):
        m = re.search(rf"[（(]([{_ORDINALS}])[)）]", f)
        if m and not f.startswith("最高人民"):
            forms.add(f[: m.start()] + m.group(1) + f[m.end():])
            forms.add(f[: m.start()] + str(_ORDINALS.index(m.group(1)) + 1) + f[m.end():])
    return sorted(forms)


def _name_index(laws: list[Law], key: Callable[[str], str]) -> dict[str, str]:
    """Key of every name -> law id. A name that two laws answer to is ambiguous and left out."""
    owners: dict[str, set[str]] = {}
    for law in laws:
        for name in law.names():
            if k := key(name):
                owners.setdefault(k, set()).add(law.id)
    return {k: next(iter(ids)) for k, ids in owners.items() if len(ids) == 1}


class Corpus:
    def __init__(self, laws: list[Law], as_of: str = ""):
        self.as_of = as_of
        self.laws = {law.id: law for law in laws}
        self._names = _name_index(laws, law_key)
        self._loose_names = _name_index(laws, law_key_loose)
        self._name_keys = sorted(self._names, key=len, reverse=True)
        self._docs: list[tuple[Law, Article, str, str]] = [
            (law, art, art.text, "".join(art.path)) for law in laws for art in law.articles if not is_stub(art.text)
        ]
        self._avg_len = sum(len(t) + len(h) for _, _, t, h in self._docs) / max(1, len(self._docs))
        self._lengths = [len(t) + len(h) for _, _, t, h in self._docs]
        self._span: dict[str, tuple[int, int]] = {}          # law id -> its slice of _docs
        for i, (law, _, _, _) in enumerate(self._docs):
            lo, _hi = self._span.get(law.id, (i, i))
            self._span[law.id] = (lo, i + 1)
        self._postings: dict[str, list[tuple[int, float]]] = {}

    # ------------------------------------------------------------------ loading
    @classmethod
    def load(cls, directory: str | Path | None = None) -> Corpus:
        directory = Path(directory) if directory else CORPUS_DIR
        index_path = directory / "index.json"
        if not index_path.exists():
            raise FileNotFoundError(f"statute corpus not found at {directory}")
        index = json.loads(index_path.read_text(encoding="utf-8"))
        laws = []
        for entry in index["laws"]:
            d = json.loads((directory / f"{entry['id']}.json").read_text(encoding="utf-8"))
            law = Law(
                id=d["id"], title=d["title"], kind=d.get("kind", ""), effective=d.get("effective", ""),
                published=d.get("published", ""), version=d.get("version", ""), doc_no=d.get("doc_no", ""),
                issuer=d.get("issuer", ""), source_url=(d.get("source") or {}).get("url", ""),
                aliases=list(d.get("aliases", [])), annex=d.get("annex", ""),
            )
            for a in d["articles"]:
                ref = parse_article(a["no"])
                if ref is None:
                    raise ValueError(f"{law.id}: unparsable article number {a['no']!r}")
                art = Article(no=ref.article, ref=ref, path=list(a.get("path", [])), text=a["text"], note=a.get("note", ""))
                law.articles.append(art)
                law._by_ref[(ref.n, ref.suffix)] = art
            laws.append(law)
        return cls(laws, as_of=index.get("as_of", ""))

    def fingerprint(self) -> str:
        """Hash of the statute texts and names, recorded with results: tools and scoring depend on them."""
        h = hashlib.sha256()
        for law_id in sorted(self.laws):
            law = self.laws[law_id]
            h.update("\x1f".join([law.id, law.title, law.doc_no, *law.aliases, law.annex]).encode("utf-8"))
            for a in law.articles:
                h.update("\x1f".join([a.no, a.text, a.note, *a.path, ""]).encode("utf-8"))
        return h.hexdigest()[:16]

    # ---------------------------------------------------------------- resolving
    def resolve_law(self, name: str) -> Law | None:
        text = str(name or "").strip()
        law = self.laws.get(text)
        if law:
            return law
        if len(text) > 200:
            return None
        law_id = self._names.get(law_key(text)) or self._names.get(strip_book(law_key(text))) or self._loose_names.get(law_key_loose(text))
        return self.laws[law_id] if law_id else None

    def resolve(self, law_name: str, article: str | int) -> tuple[Law | None, ArticleRef | None, Article | None]:
        """Resolve a (law, article) pair. Returns (law, ref, article); any part may be None."""
        law = self.resolve_law(law_name)
        ref = parse_article(article)
        if law is None and ref is None:          # maybe everything was put in one string
            name, ref = one_string(law_name, article)
            law = self.resolve_law(name)
        elif law is None:                        # maybe the article was written in both places
            name, same = split_citation(law_name)
            if same is not None and (same.n, same.suffix) == (ref.n, ref.suffix):
                law = self.resolve_law(name)
        art = law.get(ref) if (law and ref) else None
        return law, ref, art

    # ----------------------------------------------------------------- searching
    def _named_articles(self, query: str, scope: Law | None) -> tuple[list[tuple[Law, Article]], str, list[tuple[Law, ArticleRef, bool]]]:
        """Articles the query names outright (公司法第八十四条, 《民法典》第188条、第189条), the query without them,
        and the articles it names that the law does not have, with a mark for those an amendment has deleted."""
        q = clean_text(_WORD_GAP.sub("，", str(query)))
        hits: list[tuple[Law, Article]] = []
        absent: list[tuple[Law, ArticleRef, bool]] = []
        spans: list[tuple[int, int]] = []
        last_law, last_end = None, -9
        for start, end, ref in find_articles(q):
            before = law_key(q[:start])
            law = self._law_at_end(before)
            if law is None and last_law is not None and re.fullmatch(r"[、，,和及与或]*", q[last_end:start]):
                law = last_law                       # 第四十六条、第四十七条 after a named law
            if law is None and not _NAME_END.search(before):      # a name the corpus lacks is not the scope's name
                law = scope
            if law is None or (scope is not None and law is not scope):
                continue
            art = law.get(ref)
            if art is not None and not is_stub(art.text):
                if (law, art) not in hits:
                    hits.append((law, art))
                spans.append((start, end))
                last_law, last_end = law, end
            elif (law, ref, art is not None) not in absent:
                absent.append((law, ref, art is not None))
        rest = q
        for start, end in reversed(spans):
            rest = rest[:start] + " " + rest[end:]
        return hits, (rest if spans else str(query)), absent

    def named_articles(self, text: str) -> list[tuple[Law, Article]]:
        """The articles a text names outright, with their law."""
        return self._named_articles(text, None)[0]

    def absent_articles(self, query: str, law: str | None = None) -> list[tuple[Law, ArticleRef, bool]]:
        """Articles a query names although the law does not have them; True marks those deleted by an amendment."""
        return self._named_articles(str(query or "").strip()[:500], self.resolve_law(law) if law else None)[2]

    def laws_named_like(self, keyword: str) -> list[Law]:
        """The laws with the keyword in a name; failing that, the one the keyword is another way of writing."""
        found = [lw for lw in self.laws.values() if any(keyword in name for name in (lw.title, *lw.aliases))]
        key = law_key(keyword)
        if not found and key:
            whole = "中华人民共和国" in keyword          # then the name starts here: 中华人民共和国合同法 is not 劳动合同法
            found = [lw for lw in self.laws.values() if any(k.startswith(key) if whole else key in k for k in map(law_key, (lw.title, *lw.aliases, lw.doc_no)))]
        if not found and key and (one := self.resolve_law(keyword)) is not None:
            found = [one]
        return found

    def _law_at_end(self, before: str) -> Law | None:
        """The law whose name ends the text, provided the name starts there too.

        融资租赁合同解释 ends with a known name (租赁合同解释) and is a different document. What may stand between the
        name and the article is skipped: 民法典合同编第…条, 公司法中的第…条, 刑法（2023年修正）第…条.
        """
        before = strip_book(_BETWEEN.sub("", before))
        key = next((k for k in self._name_keys if before.endswith(k)), None)
        if key is None or not _NAME_START.search(before[: -len(key)]):
            return None
        return self.laws[self._names[key]]

    def search(self, query: str, law: str | None = None, top_k: int = 8) -> list[tuple[float, Law, Article]]:
        """Rank articles for a Chinese query: character-bigram BM25 over article text, headings at half weight.

        `law` restricts the search to one document; nothing else does. An article that the query names
        outright comes first. A law named in the query as a word of its own gives that law a mild preference.
        """
        query = str(query or "").strip()[:500]
        top_k = max(1, int(top_k))
        scope = self.resolve_law(law) if law else None
        if law and scope is None:
            return []
        named, rest, _ = self._named_articles(query, scope)
        direct = [(float("inf"), lw, art) for lw, art in named]
        preferred = set()
        if scope is None:
            for token in re.split(r"[\s，,。；;、：:？?！!]+", rest):
                lw = self.resolve_law(token) if 2 <= len(token) <= 60 else None
                if lw is not None:
                    preferred.add(lw.id)
        grams = _grams(rest)
        if not grams:
            return direct[:top_k]
        lo, hi = (0, len(self._docs)) if scope is None else self._span.get(scope.id, (0, 0))
        n_docs = hi - lo
        if not n_docs:
            return direct[:top_k]
        avg_len = self._avg_len if scope is None else sum(self._lengths[lo:hi]) / n_docs
        scores: dict[int, float] = {}
        for g in grams:
            posting = self._posting(g)
            if scope is not None:
                posting = [p for p in posting if lo <= p[0] < hi]
            df = len(posting)
            if not df:
                continue
            idf = math.log(1 + (n_docs - df + 0.5) / (df + 0.5))
            for i, tf in posting:
                length = max(self._lengths[i], 0.5 * avg_len)                        # very short articles get no bonus
                scores[i] = scores.get(i, 0.0) + idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * length / avg_len))
        if preferred:
            scores = {i: sc * (1.3 if self._docs[i][0].id in preferred else 1.0) for i, sc in scores.items()}
        ranked = sorted(((sc, self._docs[i][0], self._docs[i][1]) for i, sc in sorted(scores.items()) if sc > 0), key=lambda x: -x[0])
        seen = {(lw.id, art.no) for _, lw, art in direct}
        ranked = [r for r in ranked if (r[1].id, r[2].no) not in seen]
        return (direct + ranked)[:top_k]

    def _posting(self, gram: str) -> list[tuple[int, float]]:
        """(document index, weighted term frequency) for one bigram; worked out once per corpus object."""
        hit = self._postings.get(gram)
        if hit is None:
            hit = []
            for i, (_, _, text, head) in enumerate(self._docs):
                tf = text.count(gram) + 0.5 * head.count(gram)
                if tf:
                    hit.append((i, tf))
            if len(self._postings) < 50000:
                self._postings[gram] = hit
        return hit

    def problems(self) -> list[str]:
        """Mechanical defects in the corpus data (empty list = none found)."""
        out = []
        for law in self.laws.values():
            if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", law.effective or ""):
                out.append(f"{law.id}: no effective date")
            elif self.as_of and law.effective > self.as_of:
                out.append(f"{law.id}: effective {law.effective} is after the reference date")
            if not law.articles:
                out.append(f"{law.id}: no articles")
                continue
            plain = [a.ref.n for a in law.articles if not a.ref.suffix]
            if plain != list(range(1, len(plain) + 1)):
                out.append(f"{law.id}: article numbers are not 1..{len(plain)} in order")
            for a in law.articles:
                last = a.text.strip().split("\n")[-1]
                if not a.text.strip():
                    out.append(f"{law.id} {a.no}: empty")
                elif _HEADING.match(last) and len(a.text.strip().split("\n")) > 1:
                    out.append(f"{law.id} {a.no}: a heading is attached to the article text: {last[:20]!r}")
                elif not _ENDS.search(last):
                    out.append(f"{law.id} {a.no}: the last line does not end like a sentence: {last[-20:]!r}")
        return out

    def stats(self) -> dict:
        arts = [a for law in self.laws.values() for a in law.articles]
        return {"as_of": self.as_of, "laws": len(self.laws), "articles": len(arts), "characters": sum(len(a.text) for a in arts)}


_HEADING = re.compile(r"^(?:附则|第[零〇一二三四五六七八九十百]+[编章节]\S{0,30}|[一二三四五六七八九十]+、[^。；：，]{1,30})$")


# white space between two words of a query (股权转让 公司法 第84条), not the one inside 公司法 第 84 条
_WORD_GAP = re.compile(r"(?<=[\u4e00-\u9fff》）)])\s+(?=[\u4e00-\u9fff《（(])(?![第条款项之零〇一二两三四五六七八九十百千])")
_NAME_START = re.compile(
    r"(?:^|[^\u4e00-\u9fff]|根据|依据|依照|按照|违反|适用|参照|比照|结合|检索|搜索|查询|查找|查看|请问|关于|有关|以及|或者|我国|中国|现行的?|"
    r"\d年?(?:修订|修正|版)?的?|[和与及或在对按依据由见即是为如并又将把以的新查看从])$")
_BETWEEN = re.compile(r"(?:[中里内]的?|的)$")
_NAME_END = re.compile(r"(?:法|典|条例|规定|解释|细则|办法|规则|批复)$")
_ENDS = re.compile(r"[。；：:;”）)》.]$")


def is_stub(text: str) -> bool:
    """An article that was deleted by amendment and kept as a numbered placeholder."""
    return len(text.strip()) < 8 and "删" in text


_STOP = set("的了吗呢吧啊是在和与及或对于有无把被请问如何什么怎么怎样是否哪些可以应当需要")


def _grams(query: str) -> list[str]:
    """Character bigrams of the query (unigrams when a segment is a single informative character)."""
    out: list[str] = []
    for seg in re.split(r"[^0-9A-Za-z\u4e00-\u9fff]+", query):
        if not seg:
            continue
        if len(seg) == 1:
            if seg not in _STOP:
                out.append(seg)
            continue
        for i in range(len(seg) - 1):
            g = seg[i:i + 2]
            if not (g[0] in _STOP and g[1] in _STOP):
                out.append(g)
    return list(dict.fromkeys(out))


@lru_cache(maxsize=4)
def default_corpus(directory: str | None = None) -> Corpus:
    return Corpus.load(directory)
