import pytest

from indian_portfolio_agent.portfolio import risk
from indian_portfolio_agent.portfolio.allocation import RISK_BANDS, SLEEVES, TARGETS


def test_every_risk_band_sums_to_100_and_covers_every_sleeve():
    for band in RISK_BANDS:
        assert set(TARGETS[band]) == set(SLEEVES)
        assert sum(TARGETS[band].values()) == pytest.approx(100.0)


def test_effective_number():
    assert risk.effective_number([25, 25, 25, 25]) == pytest.approx(4.0)
    assert risk.effective_number([1, 1]) == pytest.approx(2.0)
    # shares .9/.1: HHI = .81 + .01 = .82
    assert risk.effective_number([90, 10]) == pytest.approx(1 / 0.82)
    assert risk.effective_number([100]) == pytest.approx(1.0)
    assert risk.effective_number([]) == 0.0


def test_non_positive_values_are_ignored():
    assert risk.effective_number([50, 50, 0, -10]) == pytest.approx(2.0)


def test_top_n_share():
    assert risk.top_n_share([50, 30, 10, 10], 2) == pytest.approx(0.8)
    assert risk.top_n_share([50, 50], 5) == pytest.approx(1.0)
    assert risk.top_n_share([], 3) == 0.0


def test_risk_contributions_uncorrelated():
    # variances .04 and .01, equal weights: parts .25*.04=.01 and .25*.01=.0025
    rc = risk.risk_contributions([0.5, 0.5], [[0.04, 0.0], [0.0, 0.01]])
    assert rc == pytest.approx([0.8, 0.2])
    assert sum(rc) == pytest.approx(1.0)


def test_risk_contributions_identical_assets_split_evenly():
    rc = risk.risk_contributions([0.5, 0.5], [[0.04, 0.04], [0.04, 0.04]])
    assert rc == pytest.approx([0.5, 0.5])


def test_small_weight_can_carry_large_risk():
    # 10% in a far more volatile asset (var .25) next to 90% in a calm one (var .01)
    rc = risk.risk_contributions([0.9, 0.1], [[0.01, 0.0], [0.0, 0.25]])
    # parts: .81*.01=.0081 and .01*.25=.0025 -> .0106 total
    assert rc[1] == pytest.approx(0.0025 / 0.0106)
    assert rc[1] > 0.2


@pytest.mark.parametrize("weights,cov", [
    ([0.5, 0.5], [[0.04, 0.0]]),
    ([], []),
    ([1.0], [[0.0]]),
])
def test_risk_contributions_reject_bad_input(weights, cov):
    with pytest.raises(ValueError):
        risk.risk_contributions(weights, cov)


@pytest.mark.parametrize("actual,target,expected", [
    (51.9, 47, False),   # large sleeve: absolute 5pp band, 4.9 away
    (52.0, 47, True),    # exactly 5pp away
    (41.0, 47, True),
    (12.4, 10, False),   # small sleeve: relative band, 25% of 10 = 2.5
    (12.5, 10, True),
    (7.6, 10, False),   # 2.4 below
    (7.5, 10, True),    # exactly 2.5 below
    (0.0, 5, True),
    (0.0, 0, False),
])
def test_band_breach(actual, target, expected):
    assert risk.band_breach(actual, target) is expected
