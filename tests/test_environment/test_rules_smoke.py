"""Run the full rules smoke-test scenario suite as part of pytest.

`scripts/rules_smoke_test.py` builds several hundred hand-made 2-player
scenarios and checks each one against an oracle written independently from
the printed card text, plus per-step invariants and a deadlock rollout. The
whole scenario sweep takes about a second, so it is cheap to keep in CI;
the big randomized fuzz stays in the script (run it before a campaign).
"""
import pytest

from scripts.rules_smoke_test import extra_scenarios, fuzz, run, scenarios

ALL = scenarios() + extra_scenarios()


def test_the_suite_is_actually_big():
    assert len(ALL) >= 300, f"scenario coverage shrank to {len(ALL)}"
    fams = {s.family for s in ALL}
    assert len(fams) >= 14, f"only {len(fams)} families: {sorted(fams)}"


@pytest.mark.parametrize("sc", ALL, ids=[s.sid for s in ALL])
def test_scenario(sc):
    _, log, problems = run(sc)
    assert not problems, (
        f"{sc.sid}: {sc.desc}\n  "
        + "\n  ".join(problems)
        + "\n\nmove log:\n" + "\n".join(log)
    )


def test_short_fuzz():
    """A small randomized pass. The campaign-scale run lives in the script."""
    st = fuzz(300, seed=1)
    assert st["dead_mask"] == 0, f"{st['dead_mask']} all-zero action masks"
    assert st["frozen"] == 0, f"{st['frozen']} games froze turn_number"
    assert not st["invariant_breaks"], st["invariant_breaks"][:5]
    # the fuzz must actually reach the interesting machinery
    for phase in ("NOPE_WINDOW", "FAVOR_GIVE", "DEFUSE_INSERT", "CAT_TRIPLE_NAME"):
        assert phase in st["phases"], f"fuzz never reached {phase}"
