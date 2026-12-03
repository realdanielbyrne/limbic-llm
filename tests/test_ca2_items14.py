"""CPU tests for experiments/ca2/items14.py (round 14 items, plan §3.3, §4, §10): the schema, determinism and pinned
hashes; dev / held-out pools disjoint (templates, names, scenes, value formats, filler lines, T5 articles); every
statement exactly one span and never in the sink; T1 equal token lengths per entity, counterbalance, and a
content-only (bag-of-words) rule at chance; T3 paraphrased scenes, distances, the scene-hop failure fraction and
the ±2-span window; T4 twins paired with the string-presence property; T5 needed ⊆ eligible; T6 ids equal to
items13's; FactConsolidation loads (and raises rather than truncates). Byte tokenizer and synthetic filler in CI;
the real Gemma tokenizers, the WikiText arrow cache and the MemoryAgentBench parquet when present."""

import hashlib
import json
import math
import os
import random
import re
import sys
from collections import Counter
from pathlib import Path

import pytest

pytest.importorskip("transformers")  # CI installs neither transformers nor the [pretrained] extra

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

import pretrained_loop as pl  # noqa: E402
from ca2 import items13 as I13  # noqa: E402
from ca2 import items14 as I  # noqa: E402
from ca2 import selectors13 as S  # noqa: E402

TOK = pl.ByteTokenizer()
TB = S.TokenTables(TOK)
WORDS = "river mill town bridge castle valley forest road hill meadow canal quarry".split()
VERBS = "ran grew stood opened closed crossed faced joined".split()
CFG = I.ItemConfig14(cap=128)                                       # byte statements are 35-55 tokens


def lines(n=300, seed=0):
    r = random.Random(seed)
    return ["".join(" the %s %s the %s ." % (r.choice(WORDS), r.choice(VERBS), r.choice(WORDS))
                    for _ in range(r.randint(4, 12))) for _ in range(n)]


@pytest.fixture(scope="module")
def env():
    return TOK, I13.Corpus(TOK, TB, lines=lines()), I13.Prompt(TOK, chat=False)


_CACHE: dict = {}


def items(env, test, split, n, cfg=CFG, seed=0):
    key = (test, split, n, seed, id(cfg))
    if key not in _CACHE:
        tok, corpus, prompt = env
        _CACHE[key] = I.build_items(test, split, n, tok, corpus, prompt, cfg, seed=seed)
    return _CACHE[key]


def text(it, s):
    return it.span_text[s]


# --------------------------------------------------------------------------------------------- schema / common
@pytest.mark.parametrize("test", ["t1", "t3", "t4"])
@pytest.mark.parametrize("split", I.SPLITS)
def test_schema_and_invariants(env, test, split):
    for it in items(env, test, split, 16):
        assert it.uid == f"{test}/{split}/0/{it.index}" and it.test == test and it.split == split
        assert len(it.ids) == CFG.seq_len and it.n_pre == 1 and it.ids[0] == TOK.bos_token_id
        assert it.q_rows[0] == it.doc_end and it.q_rows[1] > it.q_rows[0]
        assert it.ids[it.q_rows[0]:it.q_rows[1]] == I13.Prompt(TOK, False).question(it.question)
        tail = TOK.decode(it.ids[it.q_rows[1]:])
        assert tail.startswith("\nAnswer:") and (len(tail) > len("\nAnswer:")) == it.prefix
        lo = max(CFG.sink, it.n_pre)
        assert it.spans == [(a, b - 1) for a, b in S.cut_spans(it.ids, TB, lo, it.doc_end, CFG.cap)]
        assert it.span_text == [TOK.decode(it.ids[a:b + 1]) for a, b in it.spans]
        st = it.labels["statements"]
        assert st == sorted(st) and len(set(st)) == len(st)
        for s in st:
            f, l = it.spans[s]
            assert f >= lo + CFG.margin                            # never in the sink
            assert text(it, s).startswith(" ") and text(it, s).endswith(".")   # one whole statement per span
        meta = json.dumps(it.meta)
        assert it.question not in meta and all(not isinstance(v, str) or len(v) < 20 for v in it.meta.values())


@pytest.mark.parametrize("test", ["t1", "t3", "t4"])
def test_deterministic_and_independent_of_n(env, test):
    tok, corpus, prompt = env
    a = I.build_items(test, "dev", 4, tok, corpus, prompt, CFG)
    b = I.build_items(test, "dev", 4, tok, corpus, prompt, CFG)
    assert [I.item_hash(x) for x in a] == [I.item_hash(x) for x in b]
    c = I.build_items(test, "dev", 1, tok, corpus, prompt, CFG, start=3)[0]
    assert I.item_hash(c) == I.item_hash(a[3]) and c.uid == a[3].uid
    d = I.build_items(test, "dev", 1, tok, corpus, prompt, CFG, seed=1, start=3)[0]
    assert d.ids != c.ids and d.uid == f"{test}/dev/1/3"


@pytest.mark.parametrize("test", ["t1", "t3", "t4"])
def test_prefix_balanced(env, test):
    for split in I.SPLITS:
        n = 40 if test == "t1" else 16                               # one design block (t1: 5 counts x 4 x 2)
        c = Counter(it.prefix for it in items(env, test, split, n))
        assert c[True] == c[False] == n // 2


# ------------------------------------------------------------------------------------------- disjoint pools
def test_pools_disjoint():
    for pool in ("first", "sur"):
        assert not set(I.POOLS[pool]["dev"]) & set(I.POOLS[pool]["held"])
    assert not set(I.FIRST["dev"] + I.SUR["dev"]) & set(I.FIRST["held"] + I.SUR["held"])
    assert not set(I.FORMATS["dev"]) & set(I.FORMATS["held"])
    for pool in ("t1",):
        dev, held = I.POOLS[pool]["dev"], I.POOLS[pool]["held"]
        assert not {x[:3] for x in dev} & {x[:3] for x in held}
        # no template word sequence of one split is shared with the other (frame words beyond stopwords)
        dw = set().union(*(I.content_words(s.format(n="", v="") + " " + q.format(n="")) for s, q, _, _ in dev))
        hw = set().union(*(I.content_words(s.format(n="", v="") + " " + q.format(n="")) for s, q, _, _ in held))
        assert not dw & hw, dw & hw
    ds = set().union(*(I.content_words(" ".join(x)) for x in I.SCENES["dev"]))
    hs = set().union(*(I.content_words(" ".join(x)) for x in I.SCENES["held"]))
    assert not ds & hs, ds & hs
    assert not set(I.SCENE_FRAMES["dev"][1]) & set(I.SCENE_FRAMES["held"][1])
    assert I.T3_FORMS["dev"][:3] != I.T3_FORMS["held"][:3] and I.T4A_FORMS["dev"] != I.T4A_FORMS["held"]
    # each value format matches exactly its own pattern, and no pattern of the other split
    r = random.Random(0)
    for split in I.SPLITS:
        other = "held" if split == "dev" else "dev"
        for f in I.FORMATS[split]:
            for _ in range(200):
                v = I._fmt_value(f, r)
                assert re.match(I.FORMAT_RE[f], v)
                assert not any(re.match(I.FORMAT_RE[g], v) for g in I.FORMATS[other]), (f, v)


@pytest.mark.parametrize("test", ["t1", "t3", "t4"])
def test_items_use_only_their_split_pools(env, test):
    for split in I.SPLITS:
        other = "held" if split == "dev" else "dev"
        bad = set(I.FIRST[other] + I.SUR[other])
        for it in items(env, test, split, 16):
            doc = TOK.decode(it.ids[it.n_pre:it.doc_end])
            toks = set(re.findall(r"[A-Za-z]+", doc + " " + it.question))
            assert not toks & bad
            if "format" in it.meta:
                assert it.meta["format"] in I.FORMATS[split]
            if it.answer:
                assert any(re.match(I.FORMAT_RE[f], it.answer) for f in I.FORMATS[split])


def test_filler_lines_disjoint(env):
    tok, corpus, prompt = env
    for split, par in (("dev", 0), ("held", 1)):
        f = I._Filler(corpus, split, random.Random(0), set(), CFG)
        assert f.lines and all(i % 2 == par for i in f.lines)


# ------------------------------------------------------------------------------------------------------- t1
VALUE_RE = (r"[A-Z]{2}-\d{3}|\$\d{2}\.\d{2}|\d{2}\.\d km|\d,\d{3}|\d{2}:\d{2}|(?:" + "|".join(I.MONTHS) + r") \d{2}|(?:"
            + "|".join(I.CALLS) + r") \d|\d{4}")


def test_t1_labels_and_equal_lengths(env):
    for split in I.SPLITS:
        for it in items(env, "t1", split, 16):
            L = it.labels
            n = len(L["statements"])
            assert len(L["entity"]) == len(L["order"]) == len(L["value_id"]) == n
            ents = Counter(L["entity"])
            assert len(ents) == CFG.t1_entities and all(2 <= k <= 6 for k in ents.values())
            for e in ents:                                         # same template, same token length, in order
                idx = [j for j in range(n) if L["entity"][j] == e]
                assert [L["order"][j] for j in idx] == list(range(len(idx)))
                lens = {it.spans[L["statements"][j]][1] - it.spans[L["statements"][j]][0] for j in idx}
                assert len(lens) == 1
                frames = {re.sub(VALUE_RE, "#", text(it, L["statements"][j])) for j in idx}
                assert len(frames) == 1, frames
            q = [j for j in range(n) if L["entity"][j] == L["queried_entity"]]
            assert L["current"] == L["statements"][q[-1]] and L["stale"] == [L["statements"][j] for j in q[:-1]]
            assert it.meta["k"] == len(q) and it.meta["n_updates"] == len(q) - 1
            assert it.answer in text(it, L["current"])
            assert all(it.answer not in text(it, s) for s in L["stale"])
            assert len({L["value_id"][j] for j in q}) == len(q)    # every restatement changes the value
            assert it.q_rows[0] - it.spans[L["current"]][1] > CFG.window + CFG.slack
            assert it.meta["d_current"] == it.q_rows[0] - it.spans[L["current"]][1]
            # the question names the entity exactly as stated
            name = " ".join(it.question.replace("?", "").split()[-3:-1]) if split == "dev" else None
            if name and "now" in it.question:
                assert name in text(it, L["current"])
            for w in ("now", "current", "currently", "updated", "new"):
                assert all(f" {w} " not in text(it, s) for s in L["statements"])
            assert it.meta["templates_per_item"] == [3, 3, 3, 3]


def test_t1_counterbalanced(env):
    """One block of 40: every (statement count of the queried entity, its template, prefix) exactly once; the
    others' counts spread over 2-6."""
    for split in I.SPLITS:
        its = items(env, "t1", split, 40)
        c = Counter((it.meta["k"], it.meta["template"], it.prefix) for it in its)
        assert len(c) == 40 and set(c.values()) == {1}
        allk = Counter(v for it in its for v in Counter(it.labels["entity"]).values())
        assert set(allk) == {2, 3, 4, 5, 6} and max(allk.values()) - min(allk.values()) <= 40


def _bow(question, span_texts, idf=None):
    q = I.content_words(question)
    out = []
    for t in span_texts:
        w = Counter(x for x in I.words(t) if x not in I.STOP)
        if idf is None:
            out.append(sum(1 for x in q if x in w))
        else:
            dot = sum(idf.get(x, 0) ** 2 * w[x] for x in q)
            norm = math.sqrt(sum((idf.get(x, 0) * c) ** 2 for x, c in w.items())) or 1.0
            out.append(dot / norm)
    return out


def test_t1_content_only_at_chance(env):
    """RV6.3: a content-only rule must sit at 1 / (statements of the entity). Bag-of-words overlap ties every
    statement of the queried entity exactly; a TF-IDF cosine (which also sees the value words) is within noise
    of the chance rate."""
    rng = random.Random(1)
    hits, chance, hits_tfidf, n = 0, 0.0, 0, 0
    for split in I.SPLITS:
        for it in items(env, "t1", split, 40):
            L = it.labels
            st = L["statements"]
            texts = [text(it, s) for s in st]
            sc = _bow(it.question, texts)
            top = max(sc)
            tied = [st[j] for j in range(len(st)) if sc[j] == top]
            q = [st[j] for j in range(len(st)) if L["entity"][j] == L["queried_entity"]]
            assert sorted(tied) == sorted(q)                        # overlap cannot tell the restatements apart
            hits += rng.choice(tied) == L["current"]
            chance += 1 / len(q)
            docs = [set(I.words(t)) for t in it.span_text]
            idf = {w: math.log(len(docs) / sum(w in d for d in docs)) for w in set().union(*docs)}
            sc2 = _bow(it.question, texts, idf)
            best = max(range(len(st)), key=lambda j: (sc2[j], rng.random()))
            hits_tfidf += st[best] == L["current"]
            n += 1
    p = chance / n
    se = math.sqrt(p * (1 - p) / n)
    assert abs(hits / n - p) < 3 * se, (hits / n, p)
    assert abs(hits_tfidf / n - p) < 3 * se, (hits_tfidf / n, p)
    # value order carries no information either: "largest value" picks the current at chance
    big = sum(max([s for s, e in zip(it.labels["statements"], it.labels["entity"])
                   if e == it.labels["queried_entity"]], key=lambda s: text(it, s)) == it.labels["current"]
              for split in I.SPLITS for it in items(env, "t1", split, 40))
    assert abs(big / n - p) < 3 * se, (big / n, p)


# ------------------------------------------------------------------------------------------------------- t3
def _scene_vocab(it):
    split = it.split
    return set().union(*(I.scene_words(split, k) | I.content_words(I.SCENES[split][k][2])
                         for k in it.meta["scene_pool"]))


def test_t3_paraphrase_and_attribute_only(env):
    for split in I.SPLITS:
        attr = set(I.T3_FORMS[split][3])
        for it in items(env, "t3", split, 32):
            L = it.labels
            qw = I.content_words(it.question)
            for ss in L["scene_spans"].values():
                for s in ss:
                    assert not qw & I.content_words(text(it, s)), (it.question, text(it, s))
            for s in L["statements"]:
                vw = I.content_words(it.answer) | {w for w in I.words(text(it, s)) if w in I.words(" ".join(
                    I.MONTHS + I.CALLS).lower()) or w == "km"}
                assert (qw & I.content_words(text(it, s))) - vw == attr
            # the description is from the queried scene, and in no scene sentence of the whole split pool
            desc = I.SCENES[split][it.meta["scene_pool"][L["queried_scene"]]][2]
            assert desc in it.question
            pool_words = set().union(*(I.content_words(x) for k in range(len(I.SCENES[split]))
                                       for x in I.scene_sentences(split, k)))
            assert not I.content_words(desc) & pool_words


def test_t3_structure_and_distances(env):
    lo_d, hi_d = CFG.t3_dist
    for split in I.SPLITS:
        its = items(env, "t3", split, 32)
        for it in its:
            L = it.labels
            n = it.meta["n_scenes"]
            assert len(L["statements"]) == n and sorted(L["scene"]) == list(range(n))
            assert L["target"] == L["statements"][L["scene"].index(L["queried_scene"])]
            assert sorted(L["lures"] + [L["target"]]) == L["statements"]
            assert it.answer in text(it, L["target"])
            visits = sorted((s, sc) for sc, ss in L["scene_spans"].items() for s in ss)
            assert sum(len(ss) for ss in L["scene_spans"].values()) >= n + 2          # re-entries
            assert all(a[1] != b[1] for a, b in zip(visits, visits[1:]))            # never the same scene twice in a row
            for s, sc in zip(L["statements"], L["scene"]):
                prev = [v for v in visits if v[0] < s]
                assert prev and prev[-1][1] == sc                   # the scene in effect is the statement's own
                d = it.spans[s][0] - it.spans[prev[-1][0]][1]
                assert lo_d <= d <= hi_d
                assert len(L["scene_spans"][sc]) >= 1
            for s in L["statements"] + [v[0] for v in visits]:
                assert it.q_rows[0] - it.spans[s][1] > CFG.window + CFG.slack
        assert Counter(it.meta["n_scenes"] for it in its) == {3: 16, 4: 16}


def _scene_hop(it, which):
    """'Find the queried scene's sentence (oracle), take the next statement after it.'"""
    L = it.labels
    ss = L["scene_spans"][L["queried_scene"]]
    s0 = ss[0] if which == "first" else ss[-1]
    nxt = [s for s in L["statements"] if s > s0]
    return bool(nxt) and nxt[0] == L["target"]


def test_t3_scene_hop_fails_on_a_fraction(env):
    its = [it for split in I.SPLITS for it in items(env, "t3", split, 32)]
    fail_first = sum(not _scene_hop(it, "first") for it in its) / len(its)
    fail_last = sum(not _scene_hop(it, "last") for it in its) / len(its)
    print(f"\nt3 scene-hop failure: first scene sentence {fail_first:.2f}, last scene sentence {fail_last:.2f}")
    assert 0.25 <= fail_first <= 0.6, fail_first                  # the items whose target sits in a re-entry
    assert fail_last >= 0.15, fail_last                           # measured 0.25 on the byte items
    # by design it fails exactly on the revisit items
    assert all(_scene_hop(it, "first") != it.meta["revisit"] for it in its)


def test_t3_window_has_no_scene_word(env):
    for split in I.SPLITS:
        for it in items(env, "t3", split, 32):
            voc = _scene_vocab(it)
            for s in it.labels["statements"]:
                for j in range(s - 2, s + 3):
                    if j != s:
                        assert not I.content_words(text(it, j)) & voc, (it.uid, text(it, j))
            # and no filler span names any scene word
            scene = {s for ss in it.labels["scene_spans"].values() for s in ss}
            for j, t in enumerate(it.span_text):
                if j not in scene:
                    assert not I.content_words(t) & voc


# ------------------------------------------------------------------------------------------------------- t4
def test_t4_twins(env):
    for split in I.SPLITS:
        its = items(env, "t4", split, 32)
        kinds = Counter()
        for p in range(0, len(its), 2):
            a, t = its[p], its[p + 1]
            La, Lt = a.labels, t.labels
            assert La["answerable"] and not Lt["answerable"]
            assert La["twin_of"] == t.uid and Lt["twin_of"] == a.uid
            assert La["twin_kind"] == Lt["twin_kind"] and a.prefix == t.prefix
            assert len(a.ids) == len(t.ids) == CFG.seq_len
            assert La["target"] in La["statements"] and Lt["target"] is None
            assert Lt["lures"] == Lt["statements"] and a.answer and t.answer == ""
            assert len(La["statements"]) == len(Lt["statements"])
            assert [a.spans[s][1] - a.spans[s][0] for s in La["statements"]] == \
                   [t.spans[s][1] - t.spans[s][0] for s in Lt["statements"]]   # same form and lengths
            kinds[La["twin_kind"]] += 1
            name = re.search(r"([A-Z][a-z]+ [A-Z][a-z]+)", a.question).group(1)
            doc_a = TOK.decode(a.ids[a.n_pre:a.doc_end])
            doc_t = TOK.decode(t.ids[t.n_pre:t.doc_end])
            if La["twin_kind"] == "other_scene":
                assert name in doc_a and name in doc_t              # string presence cannot tell them apart
                assert a.meta["name_in_doc"] and t.meta["name_in_doc"]
                assert a.question != t.question
                k = min(a.doc_end, t.doc_end) - 600                  # same document up to the tail cut
                assert a.ids[:k] == t.ids[:k]
                assert I.content_words(a.question) - I.content_words(I.SCENES[split][a.meta["scene_pool"][
                    a.meta["asked_scene"]]][2]) == I.content_words(t.question) - I.content_words(
                    I.SCENES[split][t.meta["scene_pool"][t.meta["asked_scene"]]][2])
            else:
                assert name in doc_a and name not in doc_t           # a real cue, flagged for the bench's baseline
                assert a.meta["name_in_doc"] and not t.meta["name_in_doc"]
                assert a.question == t.question and a.ids[a.q_rows[0]:] == t.ids[t.q_rows[0]:]
                assert a.spans == t.spans
                diff = [j for j in range(len(a.ids)) if a.ids[j] != t.ids[j]]
                f, l = a.spans[La["target"]]
                assert diff and all(f <= j <= l for j in diff)       # only the queried name differs
                sa, st_ = text(a, La["target"]), text(t, La["target"])
                na, nt = re.search(r"[A-Z][a-z]+ [A-Z][a-z]+", sa).group(0), re.search(
                    r"[A-Z][a-z]+ [A-Z][a-z]+", st_).group(0)
                assert na == name and nt != name and len(na) == len(nt)
                assert sum(x != y for x, y in zip(na, nt)) == 1      # one character
                # both documents also state a second near-duplicate (the lure)
                first, sur = name.split()
                lures = [s for s in La["statements"] if first in text(a, s) and name not in text(a, s)]
                assert len(lures) == 1
        assert kinds["other_scene"] == kinds["near_name"] == 8


# ------------------------------------------------------------------------------------------------------- t5
def _articles(n=12, seed=0):
    r = random.Random(seed)
    arts = []
    for k in range(n):
        ent = f"Zarnov{chr(65 + k)} Castle"
        paras = [f" The {ent} was built by Lord Ambrose Quill in the valley ."]
        while sum(map(len, paras)) < 9500:
            paras.append("".join(" the %s %s the %s ." % (r.choice(WORDS), r.choice(VERBS), r.choice(WORDS))
                                 for _ in range(8)))
            if len(paras) == 20:
                paras.append(f" Later , the {ent} fell to ruin and Lord Ambrose Quill left .")
        arts.append((f"Article {k}", "\n".join(paras)))
    arts.append(("Short one", " Too short ."))
    return arts


def test_entity_rule():
    s = (" Robert Boulter is an actor . He met John Smith in Paris , and \" The Bill \" ran .\n In 2006 , Boulter "
         "starred with John Smith .")
    ids = [TOK.bos_token_id] + TOK.encode(s)
    m = I.entity_mentions(TOK, ids, 1, len(ids), 1)
    assert set(m) == {("Boulter",), ("John", "Smith"), ("Paris",), ("The", "Bill")}
    # 'Robert' (a sentence start) is dropped from its run, 'He' and 'In' (sentence starts) are never entities,
    # 'The Bill' follows a quote mid-sentence, so its 'The' stays
    assert len(m[("Boulter",)]) == 2 and len(m[("John", "Smith")]) == 2
    assert TOK.decode(ids[m[("Boulter",)][1][0]:m[("Boulter",)][1][1] + 1]).strip() == "Boulter"


def test_t5_needed_eligible_disjoint(env):
    tok, corpus, prompt = env
    arts = _articles()
    cfg = I.ItemConfig14(cap=128, t5_chars_per_token=0.0)
    seen = {}
    for split in I.SPLITS:
        its = I.build_items("t5", split, 3, tok, corpus, prompt, cfg, articles=arts)
        for it in its:
            L = it.labels
            assert len(it.ids) == cfg.seq_len and it.doc_end == cfg.seq_len and it.q_rows == (it.doc_end,) * 2
            assert it.question == "" and it.answer == "" and not it.prefix and it.n_foot == 0
            assert set(L["needed"]) <= set(L["eligible"])
            for s in L["eligible"]:
                assert it.doc_end - (it.spans[s][1] + 1) >= cfg.t5_min_future
            for s in L["needed"]:
                assert L["remention"][s] and all(p > it.spans[s][1] + cfg.t5_min_future for p in L["remention"][s])
            assert L["needed"], it.uid                              # the castle and the lord come back
            seen.setdefault(split, set()).add(it.meta["article_crc"])
        b = I.build_items("t5", split, 1, tok, corpus, prompt, cfg, articles=arts, start=2)[0]
        assert I.item_hash(b) == I.item_hash(its[2])
    assert not seen["dev"] & seen["held"]
    with pytest.raises(ValueError, match="articles"):
        I.build_items("t5", "dev", 50, tok, corpus, prompt, cfg, articles=arts)


def test_parse_articles():
    raw = [" = Alpha = \n", " \n", " First para . \n", " = = Sub = = \n", " Second para . \n", " = Beta = \n",
           " Only para . \n"]
    assert I.parse_articles(raw) == [("Alpha", " First para .\n Second para ."), ("Beta", " Only para .")]


# ------------------------------------------------------------------------------------------------------- t6
def test_t6_ids_equal_items13(env):
    tok, corpus, prompt = env
    c13 = I13.ItemConfig(seq_len=CFG.seq_len, window=CFG.window, sink=CFG.sink, cap=CFG.cap, seed=0)
    b13 = I13.ItemBuilder(tok, TB, corpus, prompt, c13)
    for split in I.SPLITS:
        its = items(env, "t6", split, 6)
        for it in its:
            typ, _, _, j = it.meta["r13_uid"].split("/")
            ref = b13.build(typ, "beyond", int(j))
            assert ref.split == split and it.ids == ref.ids and it.q_rows == ref.q_rows and it.doc_end == ref.q0
            assert [it.spans[s] for s in it.labels["statements"]] == ref.statements
            assert it.labels["target"] == it.labels["statements"][ref.queried] and it.answer == ref.answer
        assert [it.meta["type"] for it in its] == ["decoy", "paraphrase"] * 3
        idx = [int(it.meta["r13_uid"].split("/")[-1]) for it in its]
        assert idx[0::2] == sorted(idx[0::2]) and idx[1::2] == sorted(idx[1::2])
    t = I.build_items("t6", "held", 2, tok, corpus, prompt, CFG, start=3)
    assert [x.ids for x in t] == [x.ids for x in items(env, "t6", "held", 6)[3:5]]


# ------------------------------------------------------------------------------------------------------- fc
def test_fc_raises_rather_than_truncates(env):
    if not Path(I.FC_PATH).exists():
        pytest.skip("MemoryAgentBench parquet not available")
    tok, corpus, prompt = env
    with pytest.raises(ValueError, match="nothing truncated"):                    # 26K bytes > 8,192 byte tokens
        I.build_items("fc", "dev", 1, tok, corpus, prompt, CFG)


def test_fc_loads():
    if not Path(I.FC_PATH).exists():
        pytest.skip("MemoryAgentBench parquet not available")
    ctx, qs, ans, qa = I.load_fc(I.FC_PATH)
    assert len(qs) == len(ans) == len(qa) == 100 and all(x.startswith("factconsolidation_sh_6k_no") for x in qa)
    assert ctx.startswith("Here is a list of facts:") and all(a for a in ans)


# ------------------------------------------------------------------------------------------------- pinned
def _digest(its):
    h = hashlib.sha256()
    for it in its:
        h.update(I.item_hash(it).encode())
    return h.hexdigest()


# byte tokenizer, synthetic filler, CFG, seed 0, items 0-3 of each split
PINNED_BYTE = {
    "t1": {
        "dev": "c2896ac60f94200e69bbb7683d3da8b83378af50bc7d05613b48945000adc067",
        "held": "992b0e53fe63d3819111bfc9a654fce59e164468a96ed3360ba59a0378c156d5"
    },
    "t3": {
        "dev": "c525773be583f841a42bff2b8010c145d1a19db4a903e137b322346d5967dd78",
        "held": "46bc105410525b5b81257dabb593907cefae58b31226bf71757d1fdfbb39aaa3"
    },
    "t4": {
        "dev": "6dd7604a0041e84d45bb043911a32cad0a387607d7a7815f6daa5aee60faa143",
        "held": "f2c51618a2d5de08692447836cb214a21d113adf3de43d3cd796f57d136a122e"
    },
    "t6": {
        "dev": "da5ee03b34316adf3b0f2197437b2ca36b6aeee482b2fbc03c800ea174cffdb3",
        "held": "08f275eaabfa26d840ea4b82544a106e9c08b71754f7c5266696386503167cd3"
    }
}


@pytest.mark.parametrize("test", ["t1", "t3", "t4", "t6"])
def test_items_pinned(env, test):
    if test not in PINNED_BYTE:
        pytest.skip("not pinned")
    tok, corpus, prompt = env
    got = {sp: _digest(I.build_items(test, sp, 4, tok, corpus, prompt, CFG)) for sp in I.SPLITS}
    assert got == PINNED_BYTE[test]


# real tokenizers and sources, default ItemConfig14, seed 0, items 0-1 of each split
PINNED_GEMMA = {
    "google/recurrentgemma-2b": {
        "t1": {
            "dev": "ac98f85264de40cabea3e181db884497769c9990e8a201fb71184cc318adabb7",
            "held": "b2737f6952d844b552a1163567d1c110540c5709acca3a6f328f28550994fa46"
        },
        "t3": {
            "dev": "f2db2d51ba27f99a49af5289d6a49f32e263236c2f8d0e0c425cb385f9e9fd07",
            "held": "1e77d4cb5cb0e8469040649d8e48ae48513b14ad65766473794347bee51ac5a1"
        },
        "t4": {
            "dev": "c65202718fe5ed38ee7ba15a9c8f6217186e7ae9949f928f464e028938a1067e",
            "held": "e91335a9248ce2b5a465b7609fa0f1c91b5dd6a644d23c4d955fd60fa7b20dd5"
        },
        "t5": {
            "dev": "757e98b46568c3a78c538603bf4095331a6866e6cc26e82dbf22bba4301ed053",
            "held": "7edcce3f2874ce74239c671732ccee8197f2dde130b72f9eb1863bb64049712c"
        },
        "t6": {
            "dev": "865415a1afca0417812c7c80007d842ba8bcdf8023be3eb2e7d011bb0533e3dd",
            "held": "26c755b09f0ab5242bfa369bf0bdeb927d911b5b2adf1d924a67e56669638d68"
        },
        "fc": {
            "dev": "ba0b93d92eceb4000ab292cf02fd35b9ef2aaefc1af06d76d590b1c5bc4d4fe2",
            "held": "4efdd7a9421179b1512afda6db3758d108042dcb14a2d9eab4b82ee95890da3d"
        }
    },
    "google/recurrentgemma-2b-it": {
        "t1": {
            "dev": "1674c509072a9ba01127208592ac6d85c3cb77d7144e6ef64e9e1560f281190a",
            "held": "18525b3295842e329229a0a0798746b4e2048d51798beafefdc3488f74ed5513"
        },
        "t3": {
            "dev": "06599ac82a604e76d528ffda957092cf7018f78d1523acd1c5fc387bd3d55482",
            "held": "ff7db9dd1fb45d147e1df64afe7174a604e61d6d945c1966a05e59e11d3cd4c4"
        },
        "t4": {
            "dev": "92efec06d529af7a607f88d0f487c971f1e1edc92e1a57e1679328368122934a",
            "held": "1c327d4cef6de497d5c0b0a16dedaab27626a5f4decbef4277a425c8d01a1bb1"
        },
        "t5": {
            "dev": "8f1f11c395f90c48624c79c0d86d3b015ea5896b3466798c5db15277739ad52e",
            "held": "7e0e23f93d04173833e6339018233f34b8d2f6590e4f23e637de759e36835232"
        },
        "t6": {
            "dev": "756527b17849a2f91d7fe0644c9259bac73a827f1e78b0b1b94441b0c2e5b5ce",
            "held": "e75992c95127dd25520e482dd2a0e407d8d2a8c5d7000063f95cafb43632d543"
        },
        "fc": {
            "dev": "2bf28771d7c4417b8a05223983b61f38aa9b36719b664d7c3ab4f5849eeb9212",
            "held": "592a092824f39d36e342f417783d420d1c3f13fa6fd72d4480c6413440255246"
        }
    }
}


def _gemma_ready(m):
    root = Path(os.environ.get("HF_HOME", "~/.cache/huggingface")).expanduser() / "hub"
    return (root / ("models--" + m.replace("/", "--"))).exists() and Path(I13.DEFAULT_FILLER).expanduser().exists()


@pytest.fixture(scope="module", params=["google/recurrentgemma-2b", "google/recurrentgemma-2b-it"])
def gemma(request):
    m = request.param
    if not _gemma_ready(m):
        pytest.skip("tokenizer or filler corpus not available")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from transformers import AutoTokenizer
    tok = pl.HFTokenizer(AutoTokenizer.from_pretrained(m))
    tb = S.TokenTables(tok)
    return m, tok, I13.Corpus(tok, tb), I13.Prompt(tok, chat=bool(tok.tok.chat_template))


def _source_ready(test):
    if test == "t5":
        return any(Path(I.WIKI_ARROW).expanduser().glob("wikitext-train-*.arrow"))
    if test == "fc":
        return Path(I.FC_PATH).exists()
    return True


@pytest.mark.parametrize("test", I.TESTS)
def test_items_pinned_real_tokenizer(gemma, test):
    m, tok, corpus, prompt = gemma
    if not _source_ready(test):
        pytest.skip("source not available")
    its = {sp: I.build_items(test, sp, 2, tok, corpus, prompt) for sp in I.SPLITS}
    for sp, xs in its.items():
        for it in xs:
            assert len(it.ids) <= 8192 and all(f >= max(4, it.n_pre) for f, _ in it.spans)
            if test == "t1":                                        # equal lengths under the real tokenizer
                L = it.labels
                for e in set(L["entity"]):
                    lens = {it.spans[s][1] - it.spans[s][0] for s, x in zip(L["statements"], L["entity"]) if x == e}
                    assert len(lens) == 1
            if test == "fc":
                assert it.meta["context_tokens"] == 7069 and it.labels["context_id"] == I.FC_SOURCE
    got = {sp: _digest(xs) for sp, xs in its.items()}
    if m not in PINNED_GEMMA or test not in PINNED_GEMMA[m]:
        pytest.skip(f"not pinned: {got}")
    assert got == PINNED_GEMMA[m][test]
