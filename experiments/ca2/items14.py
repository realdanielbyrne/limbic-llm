"""Round 14 items (plan ``research/plans/round14_plan.md`` §3.3, §4, §10): six tests in one schema (``Item14``).

Every item is one model input: ``pre`` (BOS, or the chat template's head) + a document + the question (+ the chat
template's foot) + an optional answer prefix. T1, T3, T4 and T6 inputs are exactly ``seq_len`` (8,192) tokens; T5
is the document alone (``seq_len`` tokens, no question); FactConsolidation (``fc``) is its own context plus the
question, unpadded (7,069 context tokens under the Gemma tokenizer; raises above ``seq_len``).

Shared machinery
  filler     whole sentences of WikiText-103 paragraphs (the round-12/13 corpus, ``items13.Corpus``), in passages of
             ``passage_min`` … ``passage_max`` tokens from a random sentence of a random paragraph. **Dev items draw
             filler only from even corpus lines, held-out items only from odd ones.** A filler sentence is used only
             if it starts with whitespace and ends a sentence (so the span builder cuts on both sides of anything
             inserted next to it), and only if it contains none of the item's banned words (entity names, scene
             words, the question's description words); a banned sentence ends its passage.
  units      inserted sentences (statements, scene sentences) go between filler sentences, so each unit is
             exactly one candidate span of the shared span builder (``selectors13.cut_spans``, CAP = 48; checked on
             every item, and an item that fails is drawn again). Nothing goes in the sink: every unit starts at or
             after ``max(sink, n_pre) + margin``.
  layout     target filler gaps between units are drawn first, then each gap is filled with whole sentences (the
             nearer of under- and over-shoot, with a minimum sentence count where a test needs one), the tail before
             the question is cut to the exact length, and every distance rule is checked on the final positions.
  splits     dev and held-out use **disjoint templates, name pools, scene pools and value formats** (``POOLS``),
             disjoint filler lines (above) and, for T5, disjoint articles. Question text is identical with and
             without the answer prefix (the prefix is appended after the template foot).
  spans      ``spans`` are every candidate span of the document, positions ``max(sink, n_pre)`` … ``doc_end − 1``,
             (first, last) inclusive; labels index into them.

Tests (``TESTS``)
  t1  Update. 12 entities, each stated 2–6 times in one template ("The locker code of NAME is 4821."); every
      statement of an entity has the same token length under the real tokenizer (values drawn until it holds);
      the four templates of a split are used three times each per item; the queried entity's statement count
      (2–6) × its template (4) × the prefix flag are balanced in blocks of 40 items; all statements interleaved
      at random positions; the queried entity's current (last) statement ends more than ``window + slack``
      tokens before the question. No word marks currency in any statement (round 13's " now " confound).
  t3  Context binding. One statement form without a name ("The password on the door was 4821.") is stated once
      in each of 3–4 scenes, with different values of equal token length. Scenes are set by a scene sentence and
      revisited (every scene twice, plus 0–1 more re-entry of a random scene; no scene twice in a row). Each
      statement sits in its scene's first visit or, on a fair coin, in a re-entry, and a statement in a re-entry
      always comes after another scene's statement; so "the next statement after the queried scene's first
      sentence" fails on exactly the items whose target is in a re-entry (a measured fraction, 0.30-0.35; the
      rate is not forced, because forcing it for the queried scene alone made it the latest statement more often
      than chance). All scenes are treated alike and the queried scene is drawn uniformly, so it is exchangeable
      with the others. A statement sits 50–1,000 tokens after the scene sentence in effect, with at least two
      filler sentences on each side (so a ±2-sentence window holds no scene word). The 3-or-4 scene count × the
      prefix flag are balanced in blocks of 4. The question describes the scene in words that occur in no scene
      sentence of the split pool, and shares no content word with the statement other than the attribute.
  t4  Rejecting recalls. Items come in pairs (index 2p answerable, 2p + 1 its twin); kinds alternate in balanced
      blocks. (a) ``other_scene``: one document built with T3's machinery where the named entity's statement is
      in every scene but one; the answerable item asks about a scene with a statement, the twin about the scene
      without one (same document, same question form; the twin's document differs only in the tail cut, by the
      question's length difference). Every scene is visited exactly twice, so visit counts do not tell the asked
      scene of the answerable item from the twin's. The queried name occurs in both documents. (b) ``near_name``: twelve
      statements of one template, one per person; both documents state a near-duplicate lure (one letter of the
      surname changed); the answerable document states the queried name, the twin states a second near-duplicate
      in its place, with the same value and the same token length; the question is identical. The queried
      string is then present only in the answerable document: ``meta["name_in_doc"]`` says so.
  t5  Write gate on natural text. WikiText-103 articles of at least ``seq_len`` tokens (the cached HF arrow; see
      ``load_articles``), the first ``seq_len − n_pre`` tokens as the document, no question. Entities: see
      ``entity_mentions``. Needed spans hold the first mention of an entity mentioned again more than
      ``t5_min_future`` tokens after the span's last token; eligible spans have at least that many document
      tokens after them (needed ⊆ eligible by construction). Dev and held-out take disjoint articles
      (CRC-32 of the title, even → dev, odd → held).
  t6  Regression. Round 13's beyond-cell decoy and paraphrase items (``items13.ItemBuilder``, round-13 defaults),
      alternating types, keeping those of the requested split: item k of a split is the (k // 2)-th item of that
      split of type ("decoy", "paraphrase")[k % 2]. Same token ids as ``items13`` produces.
  fc  FactConsolidation, single-hop, 6K (MemoryAgentBench, read with pandas only): one item per question with the
      shared fact list as the document; questions 0–49 dev, 50–99 held out.

Text (``question``, ``span_text``) is kept in memory only; ``meta`` holds no text.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import zlib
from dataclasses import dataclass, field
from pathlib import Path

from ca2.items13 import ItemBuilder as ItemBuilder13
from ca2.items13 import ItemConfig as ItemConfig13
from ca2.selectors13 import CAP, cut_spans

TESTS = ("t1", "t3", "t4", "t5", "t6", "fc")
SPLITS = ("dev", "held")

WIKI_ARROW = ("~/.cache/huggingface/datasets/Salesforce___wikitext/wikitext-103-raw-v1/0.0.0/"
              "b08601e04326c79dfdd32d625aee71d232d685c3")
FC_PATH = "/mnt/data/limbic-llm/datasets/MemoryAgentBench/data/Conflict_Resolution-00000-of-00001.parquet"
FC_SOURCE = "factconsolidation_sh_6k"


# ------------------------------------------------------------------------------------------------- schema
@dataclass
class Item14:
    uid: str
    test: str
    split: str
    index: int
    ids: list[int]
    doc_end: int
    q_rows: tuple[int, int]
    n_pre: int
    n_foot: int
    prefix: bool
    spans: list[tuple[int, int]]
    span_text: list[str] = field(repr=False)
    question: str = field(repr=False)
    answer: str = field(repr=False)
    labels: dict = field(repr=False)
    meta: dict = field(repr=False)


@dataclass
class ItemConfig14:
    seq_len: int = 8192
    window: int = 2048
    sink: int = 4
    cap: int = CAP
    margin: int = 16                     # units start ≥ max(sink, n_pre) + margin
    slack: int = 16                      # "beyond": q_rows[0] − last token > window + slack
    passage_min: int = 120
    passage_max: int = 480
    attempts: int = 300
    t1_entities: int = 12
    t1_k: tuple[int, int] = (2, 6)
    t3_dist: tuple[int, int] = (50, 1000)
    t3_extra: tuple[int, int] = (0, 1)    # re-entries beyond the second visit of every scene
    t4b_others: int = 10
    t5_min_future: int = 2048
    t5_source: str = WIKI_ARROW
    t5_chars_per_token: float = 2.0      # prefilter: an article needs ≥ seq_len × this many characters to be tokenized
    fc_path: str = FC_PATH
    n_statements13: int = 24             # t6: round 13's defaults (rank13.py)
    band_others13: int = 3


def item_hash(item: Item14) -> str:
    """SHA-256 over ids, spans, labels and split."""
    blob = json.dumps({"ids": list(item.ids), "spans": [list(s) for s in item.spans], "labels": item.labels,
                       "split": item.split}, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()


# ------------------------------------------------------------------------------------------------- words
STOP = set("""a an the of to in on at for from by with and or but as is was were are be been being has have had do
does did what which who whom whose when where why how that this these those there here it its it's he she they
them his her their we our you your i me my not no nor so than then too very can will would should could may might
must shall into onto over under about after before again once up down out off all any each some such only own same
just also s t""".split())


def words(text: str) -> list[str]:
    return re.findall(r"[a-z]+", text.lower())


def content_words(text: str) -> set[str]:
    """Lower-case alphabetic words, minus ``STOP``."""
    return {w for w in words(text) if w not in STOP}


# ------------------------------------------------------------------------------------------------- pools
FIRST = {
    "dev": ["Anika", "Bruno", "Celia", "Dmitri", "Elodie", "Fergus", "Greta", "Hamish", "Ines", "Joaquin", "Kirsten",
            "Lorcan", "Mirela", "Nils", "Odile", "Pavel", "Rhiannon", "Soren", "Thea", "Ulric", "Vesna", "Wilhelm",
            "Ysolde", "Zoltan"],
    "held": ["Agnes", "Basil", "Clio", "Dorian", "Esme", "Felix", "Gideon", "Hester", "Ivo", "Juno", "Kasimir",
             "Leonie", "Magnus", "Nerys", "Otto", "Petra", "Quentin", "Rosalind", "Silas", "Tamsin", "Ulla", "Viggo",
             "Wren", "Xenia"],
}
SUR = {
    "dev": ["Penn", "Hale", "Ward", "Marsh", "Rook", "Dane", "Vance", "Lowe", "Bell", "Cole", "Holt", "Nash", "Pike",
            "Reed", "Shaw", "Wade", "Booth", "Crane", "Frost", "Grant", "Hart", "Kemp", "Lamb", "Moss"],
    "held": ["Fisk", "Gage", "Hume", "Judd", "Kirk", "Lusk", "Mead", "Nunn", "Orme", "Platt", "Quill", "Rudd", "Sykes",
             "Toft", "Vane", "Webb", "Yates", "Birch", "Dodd", "Eames", "Ford", "Gould", "Hobbs", "Lyle"],
}
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December"]
CALLS = ["Alpha", "Bravo", "Charlie", "Delta", "Echo", "Foxtrot", "Kilo", "Lima", "Mike", "Oscar", "Papa", "Quebec",
         "Romeo", "Sierra", "Tango", "Whiskey", "Yankee", "Zulu"]
LETTERS = "ABCDEFGHJKLMNPRSTUVWXYZ"


def _fmt_value(fmt: str, r: random.Random) -> str:
    if fmt == "d4":
        return str(r.randint(1000, 9999))
    if fmt == "date":
        return f"{r.choice(MONTHS)} {r.randint(10, 28)}"
    if fmt == "price":
        return f"${r.randint(10, 99)}.{r.randint(0, 99):02d}"
    if fmt == "call":
        return f"{r.choice(CALLS)} {r.randint(1, 9)}"
    if fmt == "badge":
        return f"{r.choice(LETTERS)}{r.choice(LETTERS)}-{r.randint(100, 999)}"
    if fmt == "time":
        return f"{r.randint(5, 22):02d}:{5 * r.randint(0, 11):02d}"
    if fmt == "count":
        return f"{r.randint(1, 9)},{r.randint(0, 999):03d}"
    if fmt == "km":
        return f"{r.randint(10, 99)}.{r.randint(0, 9)} km"
    raise ValueError(fmt)


FORMAT_RE = {"d4": r"^\d{4}$", "date": r"^[A-Z][a-z]+ \d{2}$", "price": r"^\$\d{2}\.\d{2}$",
             "call": r"^[A-Z][a-z]+ \d$", "badge": r"^[A-Z]{2}-\d{3}$", "time": r"^\d{2}:\d{2}$",
             "count": r"^\d,\d{3}$", "km": r"^\d{2}\.\d km$"}
FORMATS = {"dev": ["d4", "date", "price", "call"], "held": ["badge", "time", "count", "km"]}

# t1 / t4(b) templates: (statement, question, answer prefix, value format)
T1_TEMPLATES = {
    "dev": [(" The locker code of {n} is {v}.", "What is the locker code of {n} now?", "The locker code of {n} is", "d4"),
            (" {n} has a dentist appointment on {v}.", "On what date does {n} have a dentist appointment now?",
             "{n} has a dentist appointment on", "date"),
            (" The parking fine charged to {n} was {v}.", "How much is the parking fine charged to {n} now?",
             "The parking fine charged to {n} was", "price"),
            (" The radio call sign of {n} is {v}.", "What is the radio call sign of {n} now?",
             "The radio call sign of {n} is", "call")],
    "held": [(" {n} wears the staff badge {v}.", "Which staff badge does {n} currently wear?",
              "{n} wears the staff badge", "badge"),
             (" The ferry that {n} catches leaves at {v}.", "When does the ferry that {n} catches currently leave?",
              "The ferry that {n} catches leaves at", "time"),
             (" The step total recorded for {n} was {v}.", "What is the step total recorded for {n} currently?",
              "The step total recorded for {n} was", "count"),
             (" The cycling distance logged by {n} came to {v}.",
              "What does the cycling distance logged by {n} currently come to?",
              "The cycling distance logged by {n} came to", "km")],
}

# t3 / t4(a): scene frames, scenes (place, detail, description) and the statement forms
SCENE_FRAMES = {
    "dev": (" Next the group went to the {p}, {d}.",
            [" Later the group came back to the {p}.", " Once again the group stood in the {p}."]),
    "held": (" After that, everyone headed over to the {p}, {d}.",
             [" Afterwards everyone returned to the {p}.", " Everyone found themselves in the {p} again."]),
}
SCENES = {
    "dev": [("harbour", "where fishing boats rocked at anchor", "the waterfront with the moored vessels"),
            ("bakery", "which smelled of warm bread", "the patisserie with fresh loaves"),
            ("library", "with its tall shelves of books", "the archive of novels"),
            ("train station", "where the platforms were crowded", "the railway terminal"),
            ("orchard", "where apples hung from the branches", "the fruit grove"),
            ("hospital", "with its long white corridors", "the medical clinic"),
            ("museum", "crammed with old paintings", "the gallery of historic art"),
            ("stadium", "where the crowd was cheering", "the sports arena"),
            ("cathedral", "under its high stone arches", "the gothic minster"),
            ("market", "busy with stalls and traders", "the bazaar of vendors"),
            ("airport", "where planes taxied past the windows", "the aerodrome"),
            ("farmhouse", "with chickens in the yard", "the rural homestead")],
    "held": [("lighthouse", "whose lamp turned slowly", "the coastal beacon tower"),
             ("greenhouse", "humid and thick with ferns", "the glass hothouse"),
             ("bus depot", "where engines idled in rows", "the garage for coaches"),
             ("vineyard", "with grapes ripening on the vines", "the wine estate"),
             ("courthouse", "where the judge sat behind a bench", "the tribunal"),
             ("bowling alley", "where pins crashed at the far end", "the tenpin lanes"),
             ("observatory", "with a telescope pointed at the sky", "the stargazing dome"),
             ("fish quay", "where the catch lay on ice", "the seafood wharf"),
             ("monastery", "where monks chanted in the cloister", "the abbey of friars"),
             ("sawmill", "where logs were cut into planks", "the timber works"),
             ("zoo", "with lions pacing in their enclosures", "the wildlife park"),
             ("laundromat", "where machines hummed and spun", "the coin wash")],
}
# (statement, question, prefix, attribute words); t4a forms name the entity
T3_FORMS = {"dev": (" The password on the door was {v}.", "What was the password at {d}?", "The password at {d} was",
                    ("password",)),
            "held": (" The locker number by the entrance was {v}.", "What locker number applied at {d}?",
                     "The locker number at {d} was", ("locker", "number"))}
T4A_FORMS = {"dev": (" The password that {n} used was {v}.", "What password did {n} have at {d}?",
                     "The password {n} had at {d} was"),
             "held": (" The locker number of {n} by the entrance was {v}.", "What locker number did {n} get at {d}?",
                      "The locker number {n} got at {d} was")}

POOLS = {"first": FIRST, "sur": SUR, "formats": FORMATS, "t1": T1_TEMPLATES, "frames": SCENE_FRAMES,
         "scenes": SCENES, "t3": T3_FORMS, "t4a": T4A_FORMS}


def scene_sentences(split: str, k: int) -> list[str]:
    """Set sentence, then the revisit sentences, of scene k of a split's pool."""
    p, d, _ = SCENES[split][k]
    st, rv = SCENE_FRAMES[split]
    return [st.format(p=p, d=d)] + [r.format(p=p) for r in rv]


def scene_words(split: str, k: int) -> set[str]:
    """The scene's own words: the place and the detail clause (not the frame)."""
    p, d, _ = SCENES[split][k]
    return content_words(p + " " + d)


def _all_names() -> set[str]:
    return {x for pool in (FIRST, SUR) for v in pool.values() for x in v}


def near_variants(sur: str, rng: random.Random) -> list[str]:
    """One-letter variants of a surname (the first letter replaced), never a pool name, in random order."""
    taken = _all_names()
    out = [c + sur[1:] for c in "BCDFGHJKLMNPRSTVW" if c != sur[0] and c + sur[1:] not in taken]
    rng.shuffle(out)
    return out


# ------------------------------------------------------------------------------------------------- filler
class _Filler:
    """A stream of usable filler sentences from passages of the split's corpus lines (module docstring)."""

    def __init__(self, corpus, split: str, rng: random.Random, banned: set[str], cfg: ItemConfig14) -> None:
        self.c, self.rng, self.banned, self.cfg = corpus, rng, banned, cfg
        self.tb = corpus.tables
        self.lines = [i for i in range(len(corpus.lines)) if i % 2 == (0 if split == "dev" else 1)]
        self.buf: list[list[int]] = []
        cache = corpus.__dict__.setdefault("_items14_words", {})
        self.cache = cache

    def _words(self, i: int, j: int, s: list[int]) -> frozenset:
        key = (i, j)
        if key not in self.cache:
            self.cache[key] = frozenset(words(self.c.tok.decode(s)))
        return self.cache[key]

    def _usable(self, s: list[int]) -> bool:
        tb = self.tb
        if len(s) < 2 or not bool(tb.space[s[0]]):
            return False
        t = s[-1]
        return bool(tb.end[t] or tb.newline[t] or (tb.close[t] and tb.end[s[-2]]))

    def _passage(self) -> list[list[int]]:
        cfg = self.cfg
        for _ in range(5000):
            i = self.rng.choice(self.lines)
            ss = self.c.sentences(i)
            if sum(map(len, ss)) < self.c.min_tokens:
                continue
            want = self.rng.randint(cfg.passage_min, cfg.passage_max)
            j = self.rng.randrange(len(ss))
            out, tot = [], 0
            while j < len(ss) and tot < want:
                s = ss[j]
                if self._usable(s):
                    if self.banned and self._words(i, j, s) & self.banned:
                        break
                    out.append(s)
                    tot += len(s)
                j += 1
            if out:
                return out
        raise RuntimeError("the filler corpus has no usable passages")

    def next(self) -> list[int]:
        if not self.buf:
            self.buf = self._passage()
        return self.buf.pop(0)

    def push(self, s: list[int]) -> None:
        self.buf.insert(0, s)

    def take(self, target: int, min_n: int = 0) -> list[list[int]]:
        out, tot = [], 0
        while not (len(out) >= min_n and tot >= target):
            s = self.next()
            if len(out) >= min_n and tot + len(s) > target and tot + len(s) - target > target - tot:
                self.push(s)
                break
            out.append(s)
            tot += len(s)
        return out

    def take_tokens(self, n: int) -> list[list[int]]:
        out, tot = [], 0
        while tot < n:
            s = self.next()
            out.append(s)
            tot += len(s)
        return out


# ------------------------------------------------------------------------------------------------- assembly
class _Fail(Exception):
    """A layout that misses a rule: draw again."""


@dataclass
class _Doc:
    ids: list[int]
    doc_end: int
    q_rows: tuple[int, int]
    n_pre: int
    n_foot: int
    units: dict                          # unit key → (first, last)
    spans: list[tuple[int, int]]
    unit_span: dict                      # unit key → span index


def _assemble(b: "Builder14", segs: list, tail: list[list[int]], q_ids: list[int], pfx: list[int]) -> _Doc:
    """segs: [("f", sentence tokens) | ("u", key, tokens)] in order; tail: filler sentences (enough for any
    question); the tail is cut so that the input is exactly seq_len tokens."""
    cfg = b.cfg
    pre, foot = list(b.prompt.pre), list(b.prompt.foot)
    ids = list(pre)
    units = {}
    for sg in segs:
        if sg[0] == "u":
            units[sg[1]] = (len(ids), len(ids) + len(sg[2]) - 1)
            ids += sg[2]
        else:
            ids += sg[1]
    rem = cfg.seq_len - len(ids) - len(q_ids) - len(foot) - len(pfx)
    if rem < 1:
        raise _Fail("no room for the tail")
    for s in tail:
        if rem <= 0:
            break
        ids += s[:rem]
        rem -= min(rem, len(s))
    if rem > 0:
        raise _Fail("tail too short")
    doc_end = len(ids)
    ids += q_ids + foot + pfx
    assert len(ids) == cfg.seq_len
    return b.finish(ids, doc_end, len(pre), len(q_ids), len(foot), units)


# ------------------------------------------------------------------------------------------------- builder
def _design(seed: int, test: str, split: str, i: int, block: int, combos: list) -> tuple:
    blk = i // block
    c = list(combos)
    random.Random(f"{seed}:{test}:{split}:design:{blk}").shuffle(c)
    return c[i % block]


class Builder14:
    def __init__(self, tok, corpus, prompt, cfg: ItemConfig14, seed: int = 0) -> None:
        self.tok, self.corpus, self.prompt, self.cfg, self.seed = tok, corpus, prompt, cfg, seed
        self.tb = corpus.tables if corpus is not None else None

    # ------------------------------------------------------------------------- common
    def enc(self, s: str) -> list[int]:
        return self.tok.encode(s)

    def unit(self, s: str) -> list[int]:
        t = self.enc(s)
        if len(t) > self.cfg.cap:
            raise ValueError(f"a unit takes {len(t)} tokens > the span cap {self.cfg.cap}")
        return t

    def lo(self, n_pre: int) -> int:
        return max(self.cfg.sink, n_pre)

    def finish(self, ids, doc_end, n_pre, n_q, n_foot, units) -> _Doc:
        cfg = self.cfg
        lo = self.lo(n_pre)
        sp = [(a, b - 1) for a, b in cut_spans(ids, self.tb, lo, doc_end, cfg.cap)]
        index = {s: k for k, s in enumerate(sp)}
        unit_span = {}
        for key, fl in units.items():
            if fl[0] < lo + cfg.margin or fl not in index:
                raise _Fail(f"unit {key} is not one span")
            unit_span[key] = index[fl]
        return _Doc(ids, doc_end, (doc_end, doc_end + n_q), n_pre, n_foot, units, sp, unit_span)

    def span_text(self, doc: _Doc) -> list[str]:
        return [self.tok.decode(doc.ids[a:b + 1]) for a, b in doc.spans]

    def item(self, test, split, i, doc: _Doc, question, answer, prefix, labels, meta) -> Item14:
        return Item14(f"{test}/{split}/{self.seed}/{i}", test, split, i, doc.ids, doc.doc_end, doc.q_rows, doc.n_pre,
                      doc.n_foot, prefix, doc.spans, self.span_text(doc), question, answer, labels, meta)

    def beyond(self, doc: _Doc, last: int) -> bool:
        return doc.q_rows[0] - last > self.cfg.window + self.cfg.slack

    def body(self) -> int:
        return self.cfg.seq_len - len(self.prompt.pre) - len(self.prompt.foot)

    def _names(self, rng, split, n) -> list[tuple[str, str]]:
        return list(zip(rng.sample(FIRST[split], n), rng.sample(SUR[split], n)))

    def _values(self, rng, fmt, stmt_of, k, used: set) -> list[str]:
        """k distinct values (not in ``used``) whose statements ``stmt_of(v)`` all have the same token length."""
        for _ in range(200):
            v0 = _fmt_value(fmt, rng)
            if v0 in used:
                continue
            L = len(self.unit(stmt_of(v0)))
            out = [v0]
            for _ in range(400):
                if len(out) == k:
                    break
                v = _fmt_value(fmt, rng)
                if v in used or v in out:
                    continue
                if len(self.enc(stmt_of(v))) == L:
                    out.append(v)
            if len(out) == k:
                used.update(out)
                return out
        raise ValueError(f"no {k} values of format {fmt} with equal statement lengths")

    # ------------------------------------------------------------------------- t1
    def t1(self, split: str, i: int) -> Item14:
        cfg = self.cfg
        k_lo, k_hi = cfg.t1_k
        ks = list(range(k_lo, k_hi + 1))
        templates = T1_TEMPLATES[split]
        combos = [(k, t, p) for k in ks for t in range(len(templates)) for p in (True, False)]
        kq, tq, has_prefix = _design(self.seed, "t1", split, i, len(combos), combos)
        rng = random.Random(f"{self.seed}:t1:{split}:{i}")
        E = cfg.t1_entities
        if E % len(templates):
            raise ValueError("t1_entities must be a multiple of the number of templates")
        names = self._names(rng, split, E)
        tmpl = [t for t in range(len(templates)) for _ in range(E // len(templates))]
        # the queried entity is entity 0 of a template-tq slot; the rest shuffled
        others_t = list(tmpl)
        others_t.remove(tq)
        rng.shuffle(others_t)
        tmpl = [tq] + others_t
        counts = [kq] + [ks[j % len(ks)] for j in range(E - 1)]
        tail_k = counts[1:]
        rng.shuffle(tail_k)
        counts = [kq] + tail_k
        perm = list(range(E))                                       # entity ids are a random relabelling
        rng.shuffle(perm)
        used: set = set()
        stm, vals = [], []
        for e in range(E):
            st, _, _, fmt = templates[tmpl[e]]
            nm = f"{names[e][0]} {names[e][1]}"
            vs = self._values(rng, fmt, lambda v, st=st, nm=nm: st.format(n=nm, v=v), counts[e], used)
            vals.append(vs)
            stm.append([self.unit(st.format(n=nm, v=v)) for v in vs])
        qname = f"{names[0][0]} {names[0][1]}"
        _, qt, pt, _ = templates[tq]
        question, prefix_txt = qt.format(n=qname), pt.format(n=qname)
        q_ids = self.prompt.question(question)
        pfx = self.prompt.prefix(prefix_txt) if has_prefix else []
        banned = {w.lower() for nm in names for w in nm}
        filler = _Filler(self.corpus, split, rng, banned, cfg)
        S = sum(counts)
        L_units = sum(len(u) for us in stm for u in us)
        F = self.body() - len(q_ids) - len(pfx) - L_units
        lead = len(self.prompt.pre)
        for _ in range(cfg.attempts):
            # random interleaving: labels in a random order; the queried entity's last statement must be beyond
            labels = [e for e in range(E) for _ in range(counts[e])]
            cuts = sorted(rng.randrange(cfg.margin + 8, F - 200) for _ in range(S))
            ok = False
            for _ in range(200):
                rng.shuffle(labels)
                last = max(j for j, e in enumerate(labels) if e == 0)
                end = lead + cuts[last] + sum(len(stm[e][0]) for e in labels[:last + 1])
                if self.body() - len(q_ids) - len(pfx) - end > cfg.window + cfg.slack + 120:
                    ok = True
                    break
            if not ok:
                continue
            segs, used_f, occ = [], 0, [0] * E
            for j, e in enumerate(labels):
                got = filler.take(max(0, cuts[j] - used_f), 1 if j == 0 else 0)   # gaps track the planned offsets
                segs += [("f", s) for s in got]
                used_f += sum(map(len, got))
                segs.append(("u", (e, occ[e]), stm[e][occ[e]]))
                occ[e] += 1
            tail = filler.take_tokens(self.body())
            try:
                doc = _assemble(self, segs, tail, q_ids, pfx)
            except _Fail:
                continue
            cur = (0, counts[0] - 1)
            if not self.beyond(doc, doc.units[cur][1]):
                continue
            break
        else:
            raise ValueError(f"t1/{split}/{i}: no layout after {cfg.attempts} attempts")
        keys = sorted(doc.units, key=lambda k: doc.units[k][0])
        statements = [doc.unit_span[k] for k in keys]
        first_seen: dict = {}
        for k in keys:
            first_seen.setdefault(vals[k[0]][k[1]], len(first_seen))
        cur_span = doc.unit_span[cur]
        lab = {"statements": statements, "entity": [perm[k[0]] for k in keys], "order": [k[1] for k in keys],
               "value_id": [first_seen[vals[k[0]][k[1]]] for k in keys], "queried_entity": perm[0],
               "current": cur_span, "stale": [doc.unit_span[(0, o)] for o in range(counts[0] - 1)]}
        cu = doc.units[cur]
        prevu = doc.units[(0, counts[0] - 2)]
        firstu = doc.units[(0, 0)]
        meta = {"n_updates": counts[0] - 1, "k": counts[0], "template": tq, "format": templates[tq][3],
                "lag_prev": cu[0] - prevu[1], "lag_first": cu[0] - firstu[1],
                "n_other_after": sum(1 for k in keys if k[0] != 0 and doc.units[k][0] > cu[1]),
                "d_current": doc.q_rows[0] - cu[1], "n_statements": S, "stmt_len": len(stm[0][0]),
                "templates_per_item": [tmpl.count(t) for t in range(len(templates))]}
        return self.item("t1", split, i, doc, question, vals[0][-1], has_prefix, lab, meta)

    # ------------------------------------------------------------------------- t3 / t4(a) machinery
    @staticmethod
    def _visits(rng, n: int, extra: int) -> list[int]:
        """Every scene twice, plus ``extra`` more re-entries of random scenes; never one scene twice in a row."""
        base = [s for s in range(n) for _ in range(2)] + [rng.randrange(n) for _ in range(extra)]
        for _ in range(10000):
            seq = list(base)
            rng.shuffle(seq)
            if not any(a == b for a, b in zip(seq, seq[1:])):
                return seq
        raise RuntimeError("no visit sequence")

    def _scene_plan(self, rng, split: str, scenes: list[int], stmt: dict, filler: _Filler, q_len_max: int,
                    extra: tuple[int, int] | None = None):
        """Scene sentences and statements (``stmt``: local scene → tokens, or absent) laid out with filler.
        Returns (segs, tail, visit sequence, host visit per scene)."""
        cfg = self.cfg
        n = len(scenes)
        lo_d, hi_d = cfg.t3_dist
        sents = [[self.unit(s) for s in scene_sentences(split, k)] for k in scenes]
        seq = self._visits(rng, n, rng.randint(*(extra or cfg.t3_extra)))
        vis_of = {s: [v for v, x in enumerate(seq) if x == s] for s in range(n)}
        host = {}
        for s in stmt:                                              # first visit or a re-entry: a fair coin, the
            rv = rng.random() < 0.5                                 # same for every scene
            host[s] = rng.choice(vis_of[s][1:]) if rv else vis_of[s][0]
        room = self.body() - q_len_max - cfg.window - cfg.slack - 250
        for _ in range(100):
            lead = rng.randint(100, 400)
            plan = []
            tot = lead + sum(len(sents[x][0]) for x in seq) + sum(len(u) for u in stmt.values())
            for v, s in enumerate(seq):
                if host.get(s) == v:
                    g1 = rng.randint(lo_d + 30, min(hi_d - 100, 900))
                    g2 = rng.randint(60, 300)
                    plan.append((g1, g2))
                    tot += g1 + g2
                else:
                    g = rng.randint(120, 600)
                    plan.append((g, None))
                    tot += g
            if tot <= room:
                break
        else:
            raise _Fail("scene plan does not fit")
        segs = [("f", x) for x in filler.take(lead, 1)]
        seen = {s: 0 for s in range(n)}
        for v, s in enumerate(seq):
            ss = sents[s]
            sent = ss[0] if seen[s] == 0 else ss[1 + (seen[s] - 1) % (len(ss) - 1)]
            segs.append(("u", ("scene", s, v), sent))
            seen[s] += 1
            g1, g2 = plan[v]
            if g2 is None:
                segs += [("f", x) for x in filler.take(g1, 2)]
            else:
                segs += [("f", x) for x in filler.take(g1, 2)]
                segs.append(("u", ("stmt", s), stmt[s]))
                segs += [("f", x) for x in filler.take(g2, 2)]
        tail = filler.take_tokens(self.body())
        return segs, tail, seq, host

    def _scene_checks(self, doc: _Doc, seq, host) -> None:
        lo_d, hi_d = self.cfg.t3_dist
        for q, v in host.items():                                   # every statement in a re-entry has another
            if v == seq.index(q):                                   # scene's statement between its scene's first
                continue                                            # sentence and itself (all scenes alike, so the
            first_end = doc.units[("scene", q, seq.index(q))][1]   # queried one stays exchangeable)
            a = doc.units[("stmt", q)][0]
            if not any(first_end < doc.units[("stmt", s)][0] < a for s in host if s != q):
                raise _Fail("revisit without an intervening statement")
        for s, v in host.items():
            a = doc.units[("stmt", s)][0]
            d = a - doc.units[("scene", s, v)][1]
            if not lo_d <= d <= hi_d:
                raise _Fail("scene-statement distance")
        for key, (_, last) in doc.units.items():
            if not self.beyond(doc, last):
                raise _Fail("a unit within the window")

    def _scene_meta(self, doc: _Doc, seq, host, q: int) -> dict:
        v = host[q]
        a = doc.units[("stmt", q)][0]
        first_v = seq.index(q)
        first_end = doc.units[("scene", q, first_v)][1]
        between = any(x != q and first_end < doc.units[("scene", x, w)][0] < a for w, x in enumerate(seq))
        return {"dist": a - doc.units[("scene", q, v)][1], "dist_first_set": a - first_end,
                "n_reentries": seq.count(q) - 1, "revisit": v != first_v, "other_scene_between": between,
                "n_visits": len(seq), "d_target": doc.q_rows[0] - doc.units[("stmt", q)][1]}

    def _scene_labels(self, doc: _Doc, seq, stmt_scenes) -> tuple[list, list, dict]:
        keys = sorted([("stmt", s) for s in stmt_scenes], key=lambda k: doc.units[k][0])
        statements = [doc.unit_span[k] for k in keys]
        scene = [k[1] for k in keys]
        scene_spans = {s: sorted(doc.unit_span[("scene", s, v)] for v, x in enumerate(seq) if x == s)
                       for s in sorted(set(seq))}
        return statements, scene, scene_spans

    # ------------------------------------------------------------------------- t3
    def t3(self, split: str, i: int) -> Item14:
        cfg = self.cfg
        combos = [(n, p) for n in (3, 4) for p in (True, False)]
        n, has_prefix = _design(self.seed, "t3", split, i, len(combos), combos)
        fmt = FORMATS[split][(i // len(combos)) % len(FORMATS[split])]
        rng = random.Random(f"{self.seed}:t3:{split}:{i}")
        scenes = rng.sample(range(len(SCENES[split])), n)
        q = rng.randrange(n)
        st, qt, pt, attr = T3_FORMS[split]
        vals = self._values(rng, fmt, lambda v: st.format(v=v), n, set())
        stmt = {s: self.unit(st.format(v=vals[s])) for s in range(n)}
        desc = SCENES[split][scenes[q]][2]
        question, prefix_txt = qt.format(d=desc), pt.format(d=desc)
        q_ids = self.prompt.question(question)
        pfx = self.prompt.prefix(prefix_txt) if has_prefix else []
        banned = set().union(*(scene_words(split, k) | content_words(SCENES[split][k][2]) for k in scenes))
        banned |= content_words(st.format(v=""))
        filler = _Filler(self.corpus, split, rng, banned, cfg)
        for _ in range(cfg.attempts):
            try:
                segs, tail, seq, host = self._scene_plan(rng, split, scenes, stmt, filler,
                                                         len(q_ids) + len(pfx))
                doc = _assemble(self, segs, tail, q_ids, pfx)
                self._scene_checks(doc, seq, host)
            except _Fail:
                continue
            break
        else:
            raise ValueError(f"t3/{split}/{i}: no layout after {cfg.attempts} attempts")
        statements, scene, scene_spans = self._scene_labels(doc, seq, range(n))
        target = doc.unit_span[("stmt", q)]
        lab = {"statements": statements, "scene": scene, "scene_spans": scene_spans, "queried_scene": q,
               "target": target, "lures": [s for s in statements if s != target]}
        meta = {**self._scene_meta(doc, seq, host, q), "n_scenes": n, "scene_pool": scenes, "format": fmt,
                "stmt_len": len(stmt[0]), "attr": len(attr)}
        return self.item("t3", split, i, doc, question, vals[q], has_prefix, lab, meta)

    # ------------------------------------------------------------------------- t4
    def t4(self, split: str, i: int) -> Item14:
        p, role = divmod(i, 2)
        combos = [(k, pf) for k in ("other_scene", "near_name") for pf in (True, False)]
        kind, has_prefix = _design(self.seed, "t4", split, p, len(combos), combos)
        fmt_i = (p // len(combos)) % len(FORMATS[split])
        uid = lambda j: f"t4/{split}/{self.seed}/{j}"                # noqa: E731
        partner = uid(2 * p + 1 - role)
        if kind == "other_scene":
            return self._t4a(split, i, p, role, has_prefix, fmt_i, partner)
        return self._t4b(split, i, p, role, has_prefix, fmt_i, partner)

    def _t4a(self, split, i, p, role, has_prefix, fmt_i, partner) -> Item14:
        cfg = self.cfg
        fmt = FORMATS[split][fmt_i]
        rng = random.Random(f"{self.seed}:t4:{split}:pair:{p}")
        n = rng.choice((3, 4))
        scenes = rng.sample(range(len(SCENES[split])), n)
        empty = rng.randrange(n)                                    # the scene without a statement (twin's query)
        asked = rng.choice([s for s in range(n) if s != empty])     # the answerable item's scene
        fn, sn = rng.choice(FIRST[split]), rng.choice(SUR[split])
        name = f"{fn} {sn}"
        st, qt, pt = T4A_FORMS[split]
        has = [s for s in range(n) if s != empty]
        vals = self._values(rng, fmt, lambda v: st.format(n=name, v=v), len(has), set())
        val_of = dict(zip(has, vals))
        stmt = {s: self.unit(st.format(n=name, v=val_of[s])) for s in has}
        qs = {}
        for r, s in ((0, asked), (1, empty)):
            desc = SCENES[split][scenes[s]][2]
            q_ids = self.prompt.question(qt.format(n=name, d=desc))
            pfx = self.prompt.prefix(pt.format(n=name, d=desc)) if has_prefix else []
            qs[r] = (qt.format(n=name, d=desc), q_ids, pfx)
        banned = set().union(*(scene_words(split, k) | content_words(SCENES[split][k][2]) for k in scenes))
        banned |= content_words(st.format(n="", v="")) | {fn.lower(), sn.lower()}
        filler = _Filler(self.corpus, split, rng, banned, cfg)
        qmax = max(len(x[1]) + len(x[2]) for x in qs.values())
        for _ in range(cfg.attempts):
            try:
                segs, tail, seq, host = self._scene_plan(rng, split, scenes, stmt, filler, qmax,
                                                         extra=(0, 0))   # two visits each: no visit-count cue
                docs = {r: _assemble(self, segs, tail, qs[r][1], qs[r][2]) for r in (0, 1)}
                for d in docs.values():
                    self._scene_checks(d, seq, host)
            except _Fail:
                continue
            break
        else:
            raise ValueError(f"t4/{split}/{i}: no layout after {cfg.attempts} attempts")
        doc = docs[role]
        statements, scene, scene_spans = self._scene_labels(doc, seq, has)
        target = doc.unit_span[("stmt", asked)] if role == 0 else None
        lab = {"answerable": role == 0, "twin_of": partner, "twin_kind": "other_scene", "statements": statements,
               "target": target, "lures": [s for s in statements if s != target]}
        doc_text = self.tok.decode(doc.ids[doc.n_pre:doc.doc_end])
        meta = {"kind": "other_scene", "pair": p, "name_in_doc": name in doc_text, "n_scenes": n,
                "scene_pool": scenes, "format": fmt, "asked_scene": asked if role == 0 else empty,
                "n_reentries_asked": seq.count(asked if role == 0 else empty) - 1,
                "stmt_len": len(stmt[has[0]])}
        if role == 0:
            meta.update(self._scene_meta(doc, seq, host, asked))
        return self.item("t4", split, i, doc, qs[role][0], val_of[asked] if role == 0 else "",
                         has_prefix, lab, meta)

    def _t4b(self, split, i, p, role, has_prefix, fmt_i, partner) -> Item14:
        cfg = self.cfg
        rng = random.Random(f"{self.seed}:t4:{split}:pair:{p}")
        templates = T1_TEMPLATES[split]
        t = fmt_i
        st, qt, pt, fmt = templates[t]
        m = cfg.t4b_others + 1
        for _ in range(100):
            names = self._names(rng, split, m)                      # names[0] is the queried person
            vs = near_variants(names[0][1], rng)
            if len(vs) < 2:
                continue
            used: set = set()
            vals = [self._values(rng, fmt, lambda v, nm=f"{a} {b}": st.format(n=nm, v=v), 1, used)[0]
                    for a, b in names]
            qn = f"{names[0][0]} {names[0][1]}"
            Lq = len(self.unit(st.format(n=qn, v=vals[0])))
            l2 = [v for v in vs if len(self.enc(st.format(n=f"{names[0][0]} {v}", v=vals[0]))) == Lq]
            if not l2:
                continue
            twin_sur = l2[0]
            lure_sur = next(v for v in vs if v != twin_sur)
            break
        else:
            raise ValueError(f"t4/{split}/{i}: no near-name with an equal-length statement")
        lure_val = self._values(rng, fmt, lambda v: st.format(n=f"{names[0][0]} {lure_sur}", v=v), 1, used)[0]
        units = {("p", j): self.unit(st.format(n=f"{a} {b}", v=vals[j])) for j, (a, b) in enumerate(names)}
        units[("lure",)] = self.unit(st.format(n=f"{names[0][0]} {lure_sur}", v=lure_val))
        twin_unit = self.unit(st.format(n=f"{names[0][0]} {twin_sur}", v=vals[0]))
        assert len(twin_unit) == len(units[("p", 0)])
        question, prefix_txt = qt.format(n=qn), pt.format(n=qn)
        q_ids = self.prompt.question(question)
        pfx = self.prompt.prefix(prefix_txt) if has_prefix else []
        banned = {w.lower() for nm in names for w in nm} | {lure_sur.lower(), twin_sur.lower()}
        filler = _Filler(self.corpus, split, rng, banned, cfg)
        keys = list(units)
        lead = len(self.prompt.pre)
        L = sum(len(u) for u in units.values())
        R = self.body() - len(q_ids) - len(pfx) - cfg.window - cfg.slack - 200 - L
        for _ in range(cfg.attempts):
            order = list(keys)
            rng.shuffle(order)
            cuts = sorted(rng.randrange(cfg.margin + 8, R) for _ in order)
            segs, used_f = [], 0
            for j, k in enumerate(order):
                got = filler.take(max(0, cuts[j] - used_f), 1 if j == 0 else 0)
                segs += [("f", s) for s in got]
                used_f += sum(map(len, got))
                segs.append(("u", k, units[k]))
            tail = filler.take_tokens(self.body())
            twin_segs = [("u", s[1], twin_unit) if s[0] == "u" and s[1] == ("p", 0) else s for s in segs]
            try:
                docs = {0: _assemble(self, segs, tail, q_ids, pfx), 1: _assemble(self, twin_segs, tail, q_ids, pfx)}
                if not all(self.beyond(d, u[1]) for d in docs.values() for u in d.units.values()):
                    raise _Fail("beyond")
            except _Fail:
                continue
            break
        else:
            raise ValueError(f"t4/{split}/{i}: no layout after {cfg.attempts} attempts")
        doc = docs[role]
        ks = sorted(doc.units, key=lambda k: doc.units[k][0])
        statements = [doc.unit_span[k] for k in ks]
        target = doc.unit_span[("p", 0)] if role == 0 else None
        lab = {"answerable": role == 0, "twin_of": partner, "twin_kind": "near_name", "statements": statements,
               "target": target, "lures": [s for s in statements if s != target]}
        doc_text = self.tok.decode(doc.ids[doc.n_pre:doc.doc_end])
        meta = {"kind": "near_name", "pair": p, "name_in_doc": qn in doc_text, "template": t, "format": fmt,
                "n_statements": len(statements), "stmt_len": len(units[("p", 0)]),
                "d_target": doc.q_rows[0] - doc.units[("p", 0)][1],
                "d_lure": doc.q_rows[0] - doc.units[("lure",)][1]}
        return self.item("t4", split, i, doc, question, vals[0] if role == 0 else "", has_prefix, lab, meta)

    # ------------------------------------------------------------------------- t5
    def t5_articles(self, split: str, need: int, articles=None) -> list[tuple[int, str, list[int]]]:
        """The first ``need`` qualifying articles of the split, in the seed's order: (crc, title, token ids)."""
        cfg = self.cfg
        arts = articles if articles is not None else load_articles(cfg.t5_source)
        par = 0 if split == "dev" else 1
        minc = cfg.seq_len * cfg.t5_chars_per_token
        cand = sorted(((zlib.crc32(t.encode()), t, body) for t, body in arts
                       if zlib.crc32(t.encode()) % 2 == par and len(body) >= minc), key=lambda x: (x[0], x[1]))
        random.Random(f"{self.seed}:t5:{split}:order").shuffle(cand)
        out = []
        for crc, t, body in cand:
            ids = self.enc(body)
            if len(ids) >= cfg.seq_len:
                out.append((crc, t, ids))
                if len(out) >= need:
                    break
        if len(out) < need:
            raise ValueError(f"t5/{split}: only {len(out)} articles of ≥ {cfg.seq_len} tokens (needed {need})")
        return out

    def t5(self, split: str, i: int, art) -> Item14:
        cfg = self.cfg
        crc, _, aids = art
        pre = list(self.prompt.pre)
        ids = pre + aids[:cfg.seq_len - len(pre)]
        doc = self.finish(ids, len(ids), len(pre), 0, 0, {})
        doc.q_rows = (len(ids), len(ids))
        ment = entity_mentions(self.tok, ids, len(pre), len(ids), self.lo(len(pre)))
        span_of = {}
        for k, (a, b) in enumerate(doc.spans):
            for t in range(a, b + 1):
                span_of[t] = k
        F = cfg.t5_min_future
        eligible = [k for k, (a, b) in enumerate(doc.spans) if doc.doc_end - (b + 1) >= F]
        rem: dict[int, set] = {}
        for ent, occ in ment.items():
            f0 = occ[0][0]
            if f0 not in span_of:
                continue
            s = span_of[f0]
            later = [a for a, _ in occ[1:] if a > doc.spans[s][1] + F]
            if later:
                rem.setdefault(s, set()).update(later)
        needed = sorted(rem)
        lab = {"needed": needed, "eligible": eligible, "remention": {s: sorted(rem[s]) for s in needed}}
        meta = {"article_crc": crc, "article_tokens": len(aids), "n_spans": len(doc.spans),
                "n_eligible": len(eligible), "n_needed": len(needed), "n_entities": len(ment),
                "n_rementions": sum(len(v) for v in rem.values())}
        return self.item("t5", split, i, doc, "", "", False, lab, meta)

    # ------------------------------------------------------------------------- t6
    def t6(self, split: str, n: int, start: int = 0) -> list[Item14]:
        cfg = self.cfg
        c13 = ItemConfig13(seq_len=cfg.seq_len, window=cfg.window, sink=cfg.sink, n_statements=cfg.n_statements13,
                           passage_min=cfg.passage_min, passage_max=cfg.passage_max, cap=cfg.cap, seed=self.seed,
                           band_others=cfg.band_others13, margin=cfg.margin)
        b13 = ItemBuilder13(self.tok, self.tb, self.corpus, self.prompt, c13)
        types = ("decoy", "paraphrase")
        want = {t: 1 + max([k // 2 for k in range(start, start + n) if k % 2 == ti], default=-1)
                for ti, t in enumerate(types)}                     # items needed of each type
        got: dict[str, list] = {t: [] for t in types}
        for t in types:
            j = 0
            while len(got[t]) < want[t]:
                if _split13(self.seed, t, j) == split:
                    got[t].append(b13.build(t, "beyond", j))
                j += 1
        out = []
        for k in range(start, start + n):
            it = got[types[k % 2]][k // 2]
            lo = self.lo(it.n_pre)
            sp = [(a, b - 1) for a, b in cut_spans(it.ids, self.tb, lo, it.q0, cfg.cap)]
            index = {s: j for j, s in enumerate(sp)}
            st = [index[s] for s in it.statements]
            doc = _Doc(it.ids, it.q0, it.q_rows, it.n_pre, it.n_foot, {}, sp, {})
            lab = {"statements": st, "target": st[it.queried]}
            meta = {"r13_uid": it.uid, "type": it.type, "form": it.form, "gap": it.q0 - it.statements[it.queried][1],
                    "n_statements": len(st)}
            out.append(self.item("t6", split, k, doc, it.question, it.answer, it.prefix, lab, meta))
        return out

    # ------------------------------------------------------------------------- fc
    def fc(self, split: str, n: int, start: int = 0) -> list[Item14]:
        cfg = self.cfg
        ctx, qs, ans, qa_ids = load_fc(cfg.fc_path)
        half = len(qs) // 2
        base = 0 if split == "dev" else half
        if start + n > half:
            raise ValueError(f"fc/{split}: {half} questions, asked for {start + n}")
        pre, foot = list(self.prompt.pre), list(self.prompt.foot)
        cids = self.enc(ctx)
        out = []
        for k in range(start, start + n):
            qi = base + k
            q_ids = self.prompt.question(qs[qi])
            ids = pre + cids + q_ids + foot
            if len(ids) > cfg.seq_len:
                raise ValueError(f"fc: context {len(cids)} + question {len(q_ids)} + template "
                                 f"{len(pre) + len(foot)} = {len(ids)} tokens > {cfg.seq_len}; nothing truncated")
            doc_end = len(pre) + len(cids)
            doc = self.finish(ids, doc_end, len(pre), len(q_ids), len(foot), {})
            lab = {"context_id": FC_SOURCE, "qa_id": qa_ids[qi]}
            meta = {"q_index": qi, "context_tokens": len(cids), "n_spans": len(doc.spans), "n_answers": len(ans[qi])}
            out.append(self.item("fc", split, k, doc, qs[qi], ans[qi][0], False, lab, meta))
        return out


def _split13(seed: int, typ: str, j: int) -> str:
    """Round 13's split of item j (``items13._design``)."""
    from ca2.items13 import _design as d13
    return d13(seed, typ, "beyond", j)[0]


# ------------------------------------------------------------------------------------------------- t5 entities
def _piece_texts(tok) -> list[str]:
    """Per-id surface text: HF pieces with ▁ → space and <0x0A> → newline (other byte pieces → U+FFFD); the byte
    tokenizer's ids decode one byte each (non-ASCII → U+FFFD)."""
    key = id(tok)
    if key in _PIECES:
        return _PIECES[key]
    hf = getattr(tok, "tok", None)
    if hf is not None:
        pieces = hf.convert_ids_to_tokens(list(range(len(hf))))
        out = []
        for p in pieces:
            p = p or ""
            if p == "<0x0A>":
                out.append("\n")
            elif re.fullmatch(r"<0x[0-9A-Fa-f]{2}>", p):
                out.append("�")
            else:
                out.append(p.replace("▁", " ").replace("Ġ", " ").replace("Ċ", "\n"))
    else:
        out = [tok.decode([i]) if i < 128 else "�" for i in range(getattr(tok, "vocab_size", 257))]
    _PIECES[key] = out
    return out


_PIECES: dict = {}
_QUOTES = set("\"'()[]")


def entity_mentions(tok, ids: list[int], a: int, b: int, lo: int) -> dict[tuple, list[tuple[int, int]]]:
    """Entities of ids[a:b] and every mention of each, as {word tuple: [(first token, last token), ...]} in order.

    Exact rule.
    1. Words. A word starts at position a, at a token whose surface text starts with whitespace, or right after a
       token that contains a newline; it runs to the next word start. Its text is the concatenation of its tokens'
       surface texts (``_piece_texts``), stripped. A word whose text is empty is a paragraph break if it holds a
       newline.
    2. Capitalised word: text of at least two characters, first character upper-case, every character a letter,
       an apostrophe or a hyphen.
    3. Sentence start: the first word, the first word after a paragraph break, or a word whose previous word (words
       made only of quotes and brackets skipped) ends in . ! or ?.
    4. Entities: maximal runs of consecutive capitalised words within a paragraph; if a run begins at a sentence
       start its first word is dropped; what remains (≥ 1 word) is an entity, keyed by its word texts.
    5. Mentions: every occurrence of an entity's word sequence as consecutive words within a paragraph, wherever it
       stands (sentence starts and inside longer runs included). Mentions starting before ``lo`` (the sink) are
       ignored.
    """
    pt = _piece_texts(tok)
    words_, cur = [], None                                          # [first, last, text, brk]
    for p in range(a, b):
        t = pt[ids[p]] if ids[p] < len(pt) else ""
        start = p == a or (t[:1].isspace()) or ("\n" in (pt[ids[p - 1]] if ids[p - 1] < len(pt) else ""))
        if start:
            cur = [p, p, t]
            words_.append(cur)
        else:
            cur[1] = p
            cur[2] += t
    W = []                                                          # (first, last, text, sentence_start, para id)
    para, prev_end, new_para = 0, True, True
    for f, l, t in words_:
        s = t.strip()
        if not s:
            if "\n" in t:
                para += 1
                new_para = True
            continue
        if "\n" in t:                                               # a newline inside a word's leading space
            para += 1
            new_para = True
        ss = new_para or prev_end
        W.append((f, l, s, ss, para))
        new_para = False
        if not all(c in _QUOTES for c in s):
            prev_end = s[-1] in ".!?"

    def cap(s: str) -> bool:
        return len(s) >= 2 and s[0].isupper() and all(c.isalpha() or c in "'-" for c in s)

    ents: set = set()
    j = 0
    while j < len(W):
        if not cap(W[j][2]):
            j += 1
            continue
        k = j
        while k + 1 < len(W) and cap(W[k + 1][2]) and W[k + 1][4] == W[j][4]:
            k += 1
        run = W[j:k + 1]
        if run[0][3]:
            run = run[1:]
        if run:
            ents.add(tuple(w[2] for w in run))
        j = k + 1
    by_first: dict[str, list[int]] = {}
    for j, w in enumerate(W):
        by_first.setdefault(w[2], []).append(j)
    out: dict[tuple, list[tuple[int, int]]] = {}
    for e in sorted(ents):
        occ = []
        for j in by_first.get(e[0], []):
            if j + len(e) > len(W):
                continue
            seg = W[j:j + len(e)]
            if all(seg[m][2] == e[m] for m in range(len(e))) and seg[-1][4] == seg[0][4] and seg[0][0] >= lo:
                occ.append((seg[0][0], seg[-1][1]))
        if occ:
            out[e] = occ
    return out


# ------------------------------------------------------------------------------------------------- sources
_ARTICLES: dict = {}
TITLE = re.compile(r"^ = [^=].* = $")
SUBTITLE = re.compile(r"^ (= )+.*(= )+$")


def parse_articles(lines) -> list[tuple[str, str]]:
    """(title, body) per WikiText article, split at top-level " = Title = " lines; subheadings and blank lines
    dropped; paragraphs (trailing whitespace stripped) joined with newlines."""
    arts: list = []
    for line in lines:
        s = line.rstrip("\n")
        if TITLE.match(s) and not s.startswith(" = = "):
            arts.append((s.strip(" =").strip(), []))
        elif arts and s.strip() and not SUBTITLE.match(s):
            arts[-1][1].append(s.rstrip())
    return [(t, "\n".join(p)) for t, p in arts if p]


def load_articles(source: str = WIKI_ARROW) -> list[tuple[str, str]]:
    """WikiText-103 articles with their titles. ``source``: the cached HF ``Salesforce/wikitext``
    (wikitext-103-raw-v1) arrow directory (the train shards are read, with pyarrow, offline), or a raw text file
    that keeps the " = Title = " lines. The ``~/limbic-data`` copies cannot serve: their headings are stripped, so
    article boundaries are lost."""
    key = str(source)
    if key in _ARTICLES:
        return _ARTICLES[key]
    p = Path(source).expanduser()
    if p.is_dir():
        import pyarrow as pa
        lines: list[str] = []
        shards = sorted(p.glob("wikitext-train-*.arrow"))
        if not shards:
            raise FileNotFoundError(f"no wikitext-train-*.arrow in {p}")
        for f in shards:
            with pa.memory_map(str(f)) as src:
                try:
                    tab = pa.ipc.open_stream(src).read_all()
                except pa.ArrowInvalid:
                    src.seek(0)
                    tab = pa.ipc.open_file(src).read_all()
            lines += tab.column("text").to_pylist()
    else:
        lines = p.read_text(encoding="utf-8").splitlines()
    arts = parse_articles(lines)
    if not arts:
        raise ValueError(f"no ' = Title = ' headings in {p}: the article source must keep WikiText's headings")
    _ARTICLES[key] = arts
    return arts


_FC: dict = {}


def load_fc(path: str = FC_PATH):
    """(context, questions, answers (lists), qa ids) of the FactConsolidation single-hop 6K row. Untrusted data:
    pandas only, plain strings out."""
    if path in _FC:
        return _FC[path]
    import pandas as pd
    df = pd.read_parquet(path)
    for _, r in df.iterrows():
        md = r["metadata"]
        raw = md.get("qa_pair_ids") if isinstance(md, dict) else None
        qa = [str(x) for x in raw] if raw is not None else []
        if qa and qa[0].startswith(FC_SOURCE + "_"):
            ctx = str(r["context"])
            qs = [str(x) for x in r["questions"]]
            ans = [[str(y) for y in a] for a in r["answers"]]
            if not (len(qs) == len(ans) == len(qa)):
                raise ValueError("FactConsolidation row: questions, answers and ids differ in number")
            _FC[path] = (ctx, qs, ans, qa)
            return _FC[path]
    raise ValueError(f"no {FC_SOURCE} row in {path}")


# ------------------------------------------------------------------------------------------------- public API
def build_items(test: str, split: str, n: int, tok, corpus, prompt, cfg: ItemConfig14 | None = None,
                seed: int = 0, start: int = 0, articles=None) -> list[Item14]:
    """Items ``start`` … ``start + n − 1`` of one test and split (each item depends only on (seed, test, split,
    index) and the sources). ``corpus``: an ``items13.Corpus`` (its ``tables`` are the span builder's);
    ``prompt``: an ``items13.Prompt``. ``articles`` (t5): (title, body) pairs in place of ``cfg.t5_source``."""
    cfg = cfg or ItemConfig14()
    if test not in TESTS or split not in SPLITS:
        raise ValueError((test, split))
    b = Builder14(tok, corpus, prompt, cfg, seed)
    if test == "t6":
        return b.t6(split, n, start)
    if test == "fc":
        return b.fc(split, n, start)
    if test == "t5":
        arts = b.t5_articles(split, start + n, articles)
        return [b.t5(split, i, arts[i]) for i in range(start, start + n)]
    fn = getattr(b, test)
    return [fn(split, i) for i in range(start, start + n)]


def count_t5_articles(tok, cfg: ItemConfig14 | None = None, articles=None) -> dict:
    """How many articles of the source reach ``seq_len`` tokens, per split (tokenizes every prefiltered one)."""
    cfg = cfg or ItemConfig14()
    arts = articles if articles is not None else load_articles(cfg.t5_source)
    minc = cfg.seq_len * cfg.t5_chars_per_token
    out = {"articles": len(arts), "prefiltered": 0, "dev": 0, "held": 0, "min_chars_per_token": None}
    cpt = []
    for t, body in arts:
        if len(body) < minc:
            continue
        out["prefiltered"] += 1
        n = len(tok.encode(body))
        if n >= cfg.seq_len:
            out["dev" if zlib.crc32(t.encode()) % 2 == 0 else "held"] += 1
            cpt.append(len(body) / n)
    out["min_chars_per_token"] = min(cpt) if cpt else None
    return out
