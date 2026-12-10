"""Random ``if``/``for`` programs against an independent model of the language.

``_plain_flow_spec`` decides, without PAL's front end, whether each program is valid and
what distribution it computes. PAL must reject every invalid program in its front end
and compute the model's distribution for every valid one. ``_plain_flow_fuzz.py`` runs
more seeds from the command line."""

from _plain_flow_fuzz import run_cases


def test_random_programs_agree_with_the_model(tmp_path):
    cases = run_cases(0, 600, tmp_path)
    disagreements = [c for c in cases if not c.outcome.startswith("agree")]
    report = "\n".join(f"--- seed {c.seed}: {c.outcome}\n{c.source}" for c in disagreements[:5])
    assert not disagreements, f"{len(disagreements)} disagreement(s):\n{report}"
    # Enough programs of each kind that both comparisons mean something.
    valid = sum(c.outcome == "agree-valid" for c in cases)
    assert valid >= 0.5 * len(cases)
    assert len(cases) - valid >= 0.1 * len(cases)
