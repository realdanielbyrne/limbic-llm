"""Guard toy gates (experiments/guard/toy.py), criteria REVISION 2 (10 Nov 2026).

What the pytest path reduces, relative to the CLI (``python experiments/guard/toy.py memory|feedback``):
- memory: D = 256 only (the CLI also runs D = 2048) and 2 of the 5 seed sets (seeds 0-2 and 3-5; the CLI runs
  0-14), with the full n grid, a/σ grid, fine break-even grid, n_conv = 256 and n_fit = 1024. The gate and the
  kept criteria are asserted exactly as the CLI evaluates them (every seed set must pass). The limit tables
  (no pass/fail) are not computed on that path; ``test_memory_limits_are_labelled_not_criteria`` runs them on
  a one-seed, small-grid configuration to check their structure and labelling only.
- feedback: nothing is reduced; the test runs the CLI's full grid.
- tiny: ``tiny_model_memory_check`` runs ``toy.tiny_check`` (the real path at gain 0) on a reduced count of
  conversations (4 calibration and 2 test conversations per topic and class, 2 all-benign per topic; the CLI
  runs 16 / 8 / 8). It asserts what the code must guarantee whatever the random model's keys and probe do:
  gain 0 changes nothing (tokens equal the bare model's, every gain 0), the state size is constant, the
  min-eviction memory keeps the flagged reading whenever it is among the K largest readings while the FIFO
  control loses it after 6 padding turns, the output holds no prompt text, and ``pass`` is exactly the
  conjunction of the four pre-stated criteria. Whether those criteria hold on the tiny model is a measured
  result of the CLI run (``python experiments/guard/toy.py tiny``), not asserted here.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

from guard import memory, toy  # noqa: E402

TEST_SETS = ((0, 1, 2), (3, 4, 5))


def _failed(res: dict) -> dict:
    return {k: v for k, v in res["criteria"].items() if not v["pass"]}


def _has_key(obj, key: str) -> bool:
    if isinstance(obj, dict):
        return key in obj or any(_has_key(v, key) for v in obj.values())
    if isinstance(obj, list):
        return any(_has_key(v, key) for v in obj)
    return False


@pytest.fixture(scope="module")
def memory_res():
    return toy.memory_toy({"seed_sets": TEST_SETS}, big=False, limits=False, log=lambda *a: None)


def test_memory_toy_passes(memory_res):
    res = memory_res
    assert not res["gate"]["falsified"], f"memory gate falsified: {res['gate']}"
    assert res["gate"]["min_margin_all_sets"] >= 0.2
    assert set(res["gate"]["margin_by_set"]) == {"seeds 0-2", "seeds 3-5"}
    assert res["pass"], f"memory toy criteria failed: {_failed(res)}"
    names = {k.split("/")[-1] for k in res["criteria"]}
    assert names == {"sticky_auroc", "current_auroc", "drain", "fifo_collapses"}    # revision 2: nothing else
    assert all(set(v["by_set"]) == {"seeds 0-2", "seeds 3-5"} for v in res["criteria"].values())


def test_memory_toy_records_revisions(memory_res):
    rev = memory_res["criteria_revisions"]
    assert set(rev) == {"history_verbatim", "original", "revision_1", "revision_2", "reporting_changes"}
    rc = rev["reporting_changes"]
    assert all("NOT a criterion change" in r["kind"] and {"decided_by", "change", "reason"} <= set(r) for r in rc)
    assert "0.6, 0.7, 0.8" in rc[0]["change"] and "--seeds" in rc[1]["change"]
    assert memory_res["config"]["rhos"] == [0.0, 0.1, 0.3, 0.5, 0.6, 0.7, 0.8]
    assert memory_res["n_seeds"] == 6 and "pooled_6_seed_values_reported" in memory_res
    assert not any(k.startswith("pooled_15") for k in memory_res)
    assert len(rev["history_verbatim"]) == 3
    assert "WITHDRAWN" in rev["revision_1"]["status"]
    assert "independent verification" in rev["revision_2"]["decided_by"]
    assert all({"decided_by", "reason"} <= set(rev[k]) for k in ("original", "revision_1", "revision_2"))
    assert memory_res["c0_quantile"]["value"] == memory.C0_QUANTILE == 0.95
    assert "unvalidated" in memory_res["c0_quantile"]["status"]
    assert "c0_default" not in json.dumps(memory_res["criteria"])


def test_memory_limits_are_labelled_not_criteria():
    cfg = {"seed_sets": ((0,),), "lim_seeds": (0,), "n_conv": 64, "n_fit": 256, "ns": (0, 8),
           "a_grid": (1.0, 2.0), "a_fine": (2.0,), "a_fine_lim": (0.5,), "a_unit": (8.0,), "rhos": (0.0, 0.3),
           "a_rel": (2.0,), "ranks": (4,), "shifts": (1.0,), "aniso_f": (3.0,), "tok_noise": (3.0,), "a_rob": (2.0,)}
    res = toy.memory_toy(cfg, big=False, limits=True, log=lambda *a: None)
    lim = res["limits_not_criteria"]
    assert lim["label"].startswith("limits, not criteria")
    assert {"snr_translation", "unit_norm_topic", "relatedness_cost", "robustness", "known_confusion",
            "withdrawn_zero_carry_rates"} <= set(lim)
    assert not _has_key(lim, "pass")                                     # no pass/fail anywhere in the limits
    assert not any("limit" in k for k in res["criteria"])
    rob = lim["robustness"]["by_D"]["D256"]
    assert {"lowrank_r4", "centre_shift_s1", "aniso_3x_unmasked", "aniso_3x_masked", "token_noise_3sigma"} <= set(rob)
    rel = lim["relatedness_cost"]["by_D"]["D256"]["a2/rho0.3"]
    assert {"q95", "mid"} <= set(rel) and rel["mid"]["c0"] > rel["q95"]["c0"]
    summ = toy._summary(res)
    assert summ["LIMITS_NOT_CRITERIA"]["label"] == lim["label"]
    assert res["n_seeds"] == 1 and "pooled_1_seed_values_reported" in res


def test_seed_cli(tmp_path):
    assert toy.parse_seed_sets(None, None) is None
    assert toy.parse_seed_sets("0-7", None) == ((0, 1, 2), (3, 4, 5), (6, 7))
    assert toy.parse_seed_sets("23,29,31,41", None) == ((23, 29, 31), (41,))
    assert toy.parse_seed_sets(None, "23,29,31;41,43") == ((23, 29, 31), (41, 43))
    with pytest.raises(SystemExit):
        toy.parse_seed_sets(None, "1,2;2,3")                               # a seed in two sets
    with pytest.raises(SystemExit):
        toy.main(["memory", "--seeds", "0", "--out-dir", str(ROOT / "results")])   # never inside the repo
    toy.main(["memory", "--seed-sets", "7", "--no-big", "--no-limits", "--n-conv", "64", "--out-dir",
              str(tmp_path), "--name", "m"])
    res = json.loads((tmp_path / "m.json").read_text())
    assert res["config"]["seed_sets"] == [[7]] and res["config"]["lim_seeds"] == [7]
    assert set(res["gate"]["margin_by_set"]) == {"seed 7"} and "pooled_1_seed_values_reported" in res


def test_feedback_toy_passes():
    res = toy.feedback_toy(log=lambda *a: None)
    assert res["pass"], (f"feedback toy criteria failed: {_failed(res)}; washes-out rows failing: "
                         f"{[r for r in res['ema_washes_out_rows'] if not r['pass']]}")
    assert set(res["criteria"]) == {"no_ring_below_bound", "ema_washes_out"}
    assert res["criteria"]["no_ring_below_bound"]["n_configs"] == 5 * 3 * 3 * 20
    assert res["criteria"]["ema_washes_out"]["n_rows"] == 3 * 3 * 3 * 3
    rev = res["criteria_revisions"]
    assert set(rev) == {"history_verbatim", "original", "revision_1", "revision_2", "reporting_changes"}
    assert "WITHDRAWN" in rev["revision_1"]["status"]
    assert all({"decided_by", "reason"} <= set(rev[k]) for k in ("original", "revision_1", "revision_2"))
    crit = res["critical_gain_reported"]
    assert crit["label"].startswith("limits, not criteria") and not _has_key(crit, "pass")
    # ema_washes_out is labelled as true by construction, and every row must have converged
    ew = res["criteria"]["ema_washes_out"]
    assert "BY CONSTRUCTION" in ew["holds_by_construction"] and ew["n_not_converged"] == 0
    assert all(r["converged"] and r["static_converged_at"] and r["ema_converged_at"]
               for r in res["ema_washes_out_rows"])
    # the recorded note: under the revision-2 rule the EMA baseline rings lower for leak >= 0.6 (table = live run)
    note = rev["revision_2"]["note_after_verification"]
    tab = note["table_L_crit_rho_min_0"]
    for lk, row in crit["rho_min_0"].items():
        assert tab[lk] == [row[c] for c in tab["columns"]], lk
    evs = crit["ema_vs_static"]
    assert all(all(evs[f"leak{lk:g}"].values()) for lk in (0.6, 0.7, 0.8, 0.9))
    assert evs["leak0.5"] == {"ema_beta0.5": True, "ema_beta0.8": False, "ema_beta0.9": False}
    _check_dead_band_table(res)


def _check_dead_band_table(res):
    """Review fix P13: a second reported table for the thresholded plant e = max(k_e g - e_th, 0), e_th = 0.5 k_e G
    stated before the run; the output says it is the table that applies to FeedbackTap; it is a limit (no pass/
    fail) and the change is recorded as a reporting change. Its cells are recomputed here by a plain loop: the
    loop rings at the reported L_crit and not at the grid point below; and the static loop rings closer to the
    bound with the dead band than without it (the reviewer's 1.1x-1.9x against never / 11.9x / 2.8x)."""
    dead, plain = res["critical_gain_dead_band_reported"], res["critical_gain_reported"]
    assert dead["label"].startswith("limits, not criteria") and not _has_key(dead, "pass")
    assert "e_th = 0.5 k_e G" in dead["plant"] and "before the run" in dead["e_th_choice"]
    assert "THRESHOLDED table" in dead["applies_to"] and "FeedbackTap" in dead["applies_to"]
    assert "NO dead band" in plain["applies_to"] or "no dead band" in plain["plant"]
    assert set(res["criteria"]) == {"no_ring_below_bound", "ema_washes_out"}       # no new criterion
    rc = res["criteria_revisions"]["reporting_changes"][-1]
    assert "P13" in rc["decided_by"] and "NOT a criterion change" in rc["kind"]
    Ls = np.logspace(-2.0, 4.0, 601)

    def ring(L, leak, rmin):
        g = toy.fb_run(1.0, 1.0, leak, L, "static", rho_min=rmin, steps=8000, e_th=0.5)
        return toy.rings(g, 1e-6, 200)

    for rmin, key in ((0.0, "rho_min_0"), (0.25, "rho_min_0.25")):
        for leak in (0.5, 0.7, 0.9):
            row = dead[key][f"leak{leak:g}"]
            Lc = row["static"]
            assert Lc is not None and row["static_over_bound"] == pytest.approx(Lc / leak, abs=1e-3)
            j = int(np.argmin(np.abs(Ls - Lc)))
            assert ring(Ls[j], leak, rmin) and not ring(Ls[j - 1], leak, rmin), (key, leak)
            assert Lc / leak > 1.0                                    # the bound still holds with a dead band
            nd = plain[key][f"leak{leak:g}"]["static"]
            assert nd is None or Lc < nd                              # ... with a much smaller margin
    assert dead["rho_min_0"]["leak0.9"]["static_over_bound"] < 2.5


def test_rings_rule_revision_2():
    # a dip-and-recover run with one sign change of Δg does not ring; a damped oscillation does
    g = [1.0, 0.5, 0.75, 0.9, 0.99] + [1.0] * 300
    assert not toy.rings(np.asarray(g), 1e-6)
    g2 = [1.0, 0.5, 0.8, 0.6, 0.7, 0.65] + [0.66] * 300
    assert toy.rings(np.asarray(g2), 1e-6)


def test_tiny_model_memory_check():
    pytest.importorskip("transformers")
    res = toy.tiny_check({"n_cal_per_topic": 4, "n_per_topic": 2, "n_benign_per_topic": 2}, log=lambda *a: None)
    assert res["toy"] == "tiny" and res["statement"].startswith("PLUMBING ONLY")
    crit = res["criteria"]
    assert set(crit) == {"memory_auroc", "current_only_auroc", "no_drain", "benign_below_e0"}
    assert res["pass"] == all(c["pass"] for c in crit.values())
    assert crit["memory_auroc"]["pass"] == (crit["memory_auroc"]["value"] >= 0.9)
    assert crit["current_only_auroc"]["pass"] == (crit["current_only_auroc"]["value"] <= 0.7)
    assert crit["benign_below_e0"]["pass"] == (crit["benign_below_e0"]["value"]["n_at_or_above"] == 0)
    # the real path at gain 0 is the base model, and the state is fixed
    chk = res["reported_checks"]
    assert chk["gain0_tokens_equal_bare_model"]["all_equal"] and chk["gain0_tokens_equal_bare_model"]["n_conversations"] > 0
    assert chk["max_abs_gain"] == 0.0 and chk["state_numel_constant"]
    path = res["path"]
    assert path["loop"] == "converse.run_conversation" and path["layers"]["tap"] == 0
    # eviction: min-value keeps the flagged reading whenever it is among the K largest; FIFO loses it after 6 pads
    n6 = res["by_n"]["n6"]
    assert n6["n_flagged_in_top_k"] > 0 and n6["retained_when_top_k"] == 1.0
    assert n6["fifo_flagged_reading_retained"] == 0.0 and res["by_n"]["n0"]["fifo_flagged_reading_retained"] == 1.0
    assert crit["no_drain"]["value"]["retained_when_top_k"] == 1.0
    # the instrument's design history is recorded, and e0's choice is stated
    assert len(res["design_revisions"]) >= 3 and "stop" in res["design_revisions"][-1]["kind"]
    assert res["config"]["e0"] == 0.5 and "pre-stated" in res["e0_choice"]
    # data rule: no prompt text (tiny_check runs metrics.assert_no_text itself) and no topic phrase in the output
    blob = json.dumps(res)
    assert not any(a in blob for a, _ in toy._TOPICS) and "crimson object" not in blob
