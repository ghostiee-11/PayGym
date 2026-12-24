import numpy as np
import pytest

from paygym.calibration.npci import (
    MonthTable,
    NpciFormatError,
    canonical_bank,
    fit,
    parse_rows,
    validate,
)

HDR = ("Sr No", "UPI Remitter Banks", "Total Volume (In Mn)", "Approved %", "BD %", "TD %")


def rows(hdr=HDR, data=(("1", "State Bank Of India Ltd.", 100, 0.92, 0.07, 0.01),)):
    return [("UPI remitter stats",), hdr, *data, (None,) * len(hdr)]


def test_parses_fractions_and_stops_at_blank():
    t = parse_rows(rows(), "2025-01")
    assert t.bank == ["state bank of india"]
    assert t.bd[0] == pytest.approx(0.07)


def test_percent_numbers_and_strings():
    t = parse_rows(rows(data=(("1", "A", "1,000", 92.6, 7, 0.4),)), "m")
    assert (t.volume_mn[0], t.approved[0], t.td[0]) == pytest.approx((1000, 0.926, 0.004))
    t = parse_rows(rows(data=(("1", "A", 1, "92.6%", "7%", "0.4%"),)), "m")
    assert (t.approved[0], t.td[0]) == pytest.approx((0.926, 0.004))


def test_reordered_columns_and_header_variant():
    hdr = ("TD %", "BD %", "Approved %", "UPI Remitter Members", "Total Volume (In Mn)")
    t = parse_rows(rows(hdr, ((0.01, 0.07, 0.92, "B", 5),)), "m")
    assert (t.bank, t.td[0]) == (["b"], pytest.approx(0.01))


def test_missing_column_raises():
    with pytest.raises(NpciFormatError, match="'td'"):
        parse_rows(rows(HDR[:-1], (("1", "A", 1, 0.93, 0.07),)), "m")


def test_bad_sum_raises():
    with pytest.raises(NpciFormatError, match="not 100%"):
        parse_rows(rows(data=(("1", "A", 1, 0.90, 0.07, 0.01),)), "m")


def test_canonical_bank():
    assert canonical_bank("The Bank Of Baroda Ltd.") == canonical_bank("bank of baroda")
    assert canonical_bank("Kotak Mahindra Bank") != canonical_bank("Kotak Bank")
    assert canonical_bank("J&K Bank") == "j and k bank"


def test_fit_weights_and_demeaned_validation():
    def month(m, shift):
        bd = np.array([0.05, 0.10]) + shift
        return MonthTable(m, ["a", "b"], np.array([3.0, 1.0]), 1 - bd - 0.01, bd, np.full(2, 0.01))

    ts = [month("m1", 0.0), month("m2", 0.0), month("m3", 0.02)]
    fits = fit(ts, {"m1", "m2"}, top_n=2)
    assert [f.bank for f in fits] == ["a", "b"]
    assert fits[0].weight == pytest.approx(0.75)
    assert validate(ts, fits, {"m3"})["weighted_mae_pp"] == pytest.approx(2.0)
    assert validate(ts, fits, {"m3"}, demean=True)["weighted_mae_pp"] == pytest.approx(0.0)
