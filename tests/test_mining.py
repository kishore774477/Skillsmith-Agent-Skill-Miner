import itertools
import random

import pytest

from skillsmith.mining import align, closed, is_subsequence, mine, prefixspan, symbol_idf, _lcs


def exists(pattern, seq, max_gap):
    """Independent oracle: can ``pattern`` be matched in ``seq`` with at most ``max_gap`` skipped items between consecutive steps?"""
    def go(k, last):
        if k == len(pattern):
            return True
        lo = 0 if k == 0 else last + 1
        hi = len(seq) if k == 0 else min(len(seq), last + 2 + max_gap)
        return any(seq[j] == pattern[k] and go(k + 1, j) for j in range(lo, hi))
    return go(0, -1)


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("max_gap", [0, 1, 2])
def test_prefixspan_equals_brute_force(seed, max_gap):
    rng = random.Random(seed)
    seqs = [[rng.choice("abcd") for _ in range(rng.randint(3, 8))] for _ in range(9)]
    got = prefixspan(seqs, min_support=3, max_gap=max_gap, min_len=1, max_len=4)
    want = {}
    for n in range(1, 5):
        for pat in itertools.product("abcd", repeat=n):
            sup = {i for i, s in enumerate(seqs) if exists(pat, s, max_gap)}
            if len(sup) >= 3:
                want[pat] = sup
    assert got == want


def test_support_is_counted_in_sessions_not_occurrences():
    seqs = [["a", "b", "a", "b", "a", "b"], ["x", "y", "z"], ["x", "y", "z"]]
    got = prefixspan(seqs, min_support=2, min_len=2)
    assert ("a", "b") not in got                       # many occurrences, but only one session
    assert got[("x", "y", "z")] == {1, 2}


def test_gap_limit_is_honoured():
    seqs = [["a", "n", "n", "n", "b"]] * 3
    assert ("a", "b") not in prefixspan(seqs, 2, max_gap=2, min_len=2)
    assert ("a", "b") in prefixspan(seqs, 2, max_gap=3, min_len=2)


def test_min_support_validation():
    with pytest.raises(ValueError):
        prefixspan([["a"]], 0)


def test_closed_drops_patterns_inside_a_longer_one_with_the_same_support():
    found = {("a", "b"): {0, 1}, ("a", "b", "c"): {0, 1}, ("a", "c"): {0, 1}, ("b", "c"): {0, 1, 2}}
    cl = closed(found)
    assert set(cl) == {("a", "b", "c"), ("b", "c")}     # (b, c) survives: more sessions support it than the longer one


def test_align_returns_the_tightest_valid_match_or_none():
    seq = ["a", "x", "x", "b", "c", "a", "b", "c"]
    assert align(("a", "b", "c"), seq, 2) == [5, 6, 7]
    assert align(("a", "c"), ["a", "x", "x", "x", "c"], 2) is None
    assert is_subsequence(("a", "c"), ("a", "b", "c")) and not is_subsequence(("c", "a"), ("a", "b", "c"))
    assert _lcs(("a", "b", "c"), ("a", "x", "c")) == 2


def test_idf_ranks_rare_symbols_higher():
    seqs = [["read", "edit"], ["read", "docker"], ["read", "edit"], ["read"]]
    idf = symbol_idf(seqs)
    assert idf["docker"] > idf["edit"] > idf["read"]


# ---------------------------------------------------------------------------- selection
def test_demo_mining_finds_the_four_procedures(sessions):
    res = mine([s.symbols() for s in sessions])
    assert len(res.selected) == 4 and res.params["min_support"] == 5
    labels = [sorted({sessions[i].label for i in p.sessions}) for p in res.selected]
    assert sorted(l[0] for l in labels) == ["add-api-endpoint", "bump-dependency", "deploy-to-staging", "fix-failing-test"]
    assert all(len(l) == 1 for l in labels)             # no pattern mixes procedures
    assert res.candidates >= len(res.patterns) > 4


def test_rare_procedure_below_min_support_is_not_mined(sessions):
    res = mine([s.symbols() for s in sessions])
    assert not any("aws" in x for p in res.selected for x in p.symbols)           # rotate-secret occurs twice
    res2 = mine([s.symbols() for s in sessions], min_support=2)
    assert any("bash:aws" in " ".join(p.symbols) or "bash:kubectl rollout" in p.symbols for p in res2.patterns)


def test_every_pattern_has_a_reason_and_selected_ones_are_not_nested(sessions):
    res = mine([s.symbols() for s in sessions])
    assert all(p.reason for p in res.patterns)
    sel = res.selected
    assert all(not is_subsequence(a.symbols, b.symbols) for a in sel for b in sel if a is not b)
    assert sum(1 for p in res.patterns if p.reason == "selected") == len(sel)


def test_a_loop_over_two_commands_is_not_a_procedure():
    rng = random.Random(3)
    others = [[f"bash:tool{rng.randrange(40)}" for _ in range(4)] for _ in range(30)]          # unrelated, varied sessions so the loop's steps are rare
    seqs = [["bash:sed", "bash:grep", "bash:sed", "bash:grep"]] * 6 + others
    res = mine(seqs, min_support=4)
    assert res.selected == []
    assert any("loop" in p.reason for p in res.patterns)


def test_generic_patterns_are_not_selected():
    seqs = [["read:source", "edit:source", "bash:pytest", "read:source"] for _ in range(8)]
    assert mine(seqs, min_support=4).selected == []                                   # every session does this: it says nothing specific


def test_empty_and_tiny_inputs():
    assert mine([]).selected == []
    assert mine([["a", "b", "c"]]).selected == []


def test_higher_support_means_fewer_skills(sessions):
    seqs = [s.symbols() for s in sessions]
    assert len(mine(seqs, min_support=8).selected) <= len(mine(seqs, min_support=5).selected) <= len(mine(seqs, min_support=3).selected) + 1
    strict = mine(seqs, min_support=12).selected
    assert all(len(p.symbols) <= 4 for p in strict)     # no full procedure is that common; at most a short motif shared by several of them survives
    assert not any("bash:docker push" in p.symbols for p in strict)
