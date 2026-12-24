"""Single answer of the network and the peaks. Run with: python -m unittest discover tests"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gammanet.isotopes import identify_peak, score_isotopes  # noqa: E402
from gammanet.spectrum_fit import Fit  # noqa: E402
from gammanet.verdict import judge, shown_candidates, supported_isotopes  # noqa: E402


def peaks(**confidences):
    return [{"isotope": name.replace("_", "-"), "confidence": c} for name, c in confidences.items()]


class VerdictTest(unittest.TestCase):
    def levels(self, verdict):
        return [(f.label, f.level) for f in verdict.findings]

    def test_nothing_is_said_with_few_counts(self):
        verdict = judge([("Cs-137", 99.0)], peaks(Cs_137=90), 4999)
        self.assertEqual((verdict.state, verdict.findings, verdict.missing_counts), ("few", [], 1))

    def test_the_peaks_raise_the_confidence(self):
        self.assertEqual(self.levels(judge([("Cs-137", 99.0)], peaks(Cs_137=90), 20000)), [("Cs-137", "high")])
        self.assertEqual(self.levels(judge([("Cs-137", 99.0)], [], 20000)), [("Cs-137", "medium")])
        self.assertEqual(self.levels(judge([("Cs-137", 60.0)], [], 20000)), [("Cs-137", "low")])

    def test_the_counts_limit_it(self):
        for counts, level in ((5000, "medium"), (19999, "medium"), (20000, "high")):
            self.assertEqual(self.levels(judge([("Cs-137", 99.0)], peaks(Cs_137=90), counts)), [("Cs-137", level)])

    def test_the_peaks_alone_do_not_name_a_source(self):
        self.assertEqual(judge([("Cs-137", 3.0)], peaks(Tl_201=80), 20000).state, "nothing")

    def test_a_series_needs_two_of_its_isotopes(self):
        network = [("Serie Th-232", 99.0)]
        self.assertEqual(judge(network, peaks(Pb_212=70), 20000).findings[0].level, "medium")
        self.assertEqual(judge(network, peaks(Pb_212=70, Tl_208=70), 20000).findings[0].level, "high")

    def test_background(self):
        network = [("K-40", 99.0), ("Cs-137", 90.0)]
        found = peaks(K_40=70, Cs_137=90)
        both = judge(network, found, 20000, in_background=["K-40"], has_background=True)
        self.assertEqual((both.state, self.levels(both)), ("found", [("Cs-137", "high"), ("K-40", "low")]))
        self.assertEqual(judge(network[:1], found, 20000, ["K-40"], True).state, "background")
        self.assertTrue(judge(network[:1], found, 20000).findings[0].unchecked)
        self.assertFalse(judge(network[:1], found, 20000, has_background=True).findings[0].unchecked)

    def test_beta_goes_before_the_network(self):
        self.assertEqual(judge([("Cs-137", 3.0)], [], 20000, has_background=True, beta=True).state, "beta")
        self.assertEqual(judge([("K-40", 99.0)], [], 20000, ["K-40"], True, beta=True).state, "beta")
        self.assertEqual(judge([("Cs-137", 99.0)], [], 20000, has_background=True, beta=True).state, "beta")
        self.assertEqual(judge([], [], 4999, has_background=True, beta=True).state, "few")

    @staticmethod
    def fitted(network, excess, sure=(), possible=(), in_background=()):
        return judge(network, [], 20000, in_background, True, fit=Fit(excess, list(sure), list(possible)))

    def test_the_fit_finds_what_the_network_does_not_see(self):
        verdict = self.fitted([("Cs-137", 5.0)], 0.2, ["Cs-137"])
        self.assertEqual((verdict.state, self.levels(verdict)), ("found", [("Cs-137", "medium")]))
        self.assertTrue(verdict.findings[0].fitted)

    def test_the_network_needs_the_fit_in_weak_samples(self):
        network = [("Sm-153", 90.0), ("Serie Th-232", 90.0)]
        self.assertEqual(self.fitted(network, 0.1).state, "nothing")
        self.assertEqual(self.levels(self.fitted(network, 0.1, ["Cs-137"])), [("Cs-137", "medium")])
        self.assertEqual(len(self.fitted(network, 0.1, ["Cs-137"], ["Sm-153"]).findings), 2)
        self.assertEqual(self.fitted(network[1:], 0.1, in_background=["Serie Th-232"]).state, "background")

    def test_the_network_decides_in_strong_samples(self):
        self.assertEqual(self.levels(self.fitted([("Cs-137", 99.0)], 1.5, ["Sm-153"])), [("Cs-137", "medium")])
        self.assertEqual(self.fitted([("Cs-137", 99.0)], 0.5).state, "found")

    def test_a_little_radium_can_be_radon(self):
        weak = self.fitted([], 0.08, ["Serie Ra-226"])
        self.assertEqual((weak.state, weak.findings[0].radon), ("background", True))
        self.assertEqual(self.fitted([], 0.12, ["Serie Ra-226"]).state, "found")
        self.assertEqual(self.fitted([], 0.08, ["Cs-137"]).state, "found")

    def test_both_names_of_the_radium_series_are_the_same(self):
        verdict = self.fitted([("Serie U-238", 90.0)], 0.5, ["Serie Ra-226"])
        self.assertEqual([(f.label, f.fitted) for f in verdict.findings], [("Serie U-238", True)])


class PeakLabels(unittest.TestCase):
    """The label of a peak cannot contradict the result. Peaks (keV: height) taken from the real spectra."""
    THORIUM = {65.4: 1774, 241.7: 1000, 334.9: 286, 582.4: 152, 917.6: 71}

    @staticmethod
    def labels(peaks, *classes, counts=20000):
        candidates = score_isotopes(list(peaks), list(peaks.values()))
        supported = supported_isotopes(judge([(c, 99.0) for c in classes], candidates, counts))
        scores = {c["isotope"]: c["confidence"] for c in candidates}
        matches = [identify_peak(e, candidate_scores=scores, supported=supported) for e in peaks]
        return [m and m[0] for m in matches]

    def test_thorium(self):  # the first one, X-rays of the tungsten of the rod, was labelled Ir-192
        labels = self.labels(self.THORIUM, "Serie Th-232")
        self.assertIsNone(labels[0])
        self.assertEqual(labels[1:], ["Pb-212", "Ac-228", "Tl-208", "Ac-228"])

    def test_radium(self):  # they were labelled Zr-95 (751) and Zn-65 (1113)
        peaks = {241.7: 500, 295.6: 700, 352.2: 1000, 607.8: 500, 751.1: 60, 1113.5: 60}
        self.assertEqual(self.labels(peaks, "Serie Ra-226"), ["Pb-214"] * 3 + ["Bi-214"] * 3)

    def test_the_isotopes_of_the_result_go_first(self):
        self.assertEqual(self.labels({751.1: 500}, "Fallout (Fisión persistente)"), ["Zr-95"])
        self.assertEqual(self.labels({65.4: 500, 315.0: 900, 468.0: 400}, "Ir-192"), ["Ir-192"] * 3)
        self.assertEqual(self.labels({60.0: 9000, **self.THORIUM}, "Serie Th-232", "Am-241")[0], "Am-241")

    def test_the_natural_background_is_always_possible(self):
        self.assertEqual(self.labels({661.0: 900, 1460.0: 100}, "Cs-137"), ["Cs-137", "K-40"])

    def test_without_a_result_the_peaks_decide(self):
        self.assertEqual(self.labels({661.0: 900}), ["Cs-137"])
        self.assertEqual(self.labels({661.0: 900}, "Cs-137", counts=1000), ["Cs-137"])
        self.assertNotIn("Ir-192", self.labels(self.THORIUM))  # 9% of confidence

    def test_the_table_agrees_with_the_labels(self):
        candidates = peaks(Ra_224=99, Ac_228=88, Pb_212=75, La_140=51, K_40=60)
        matches = [("Pb-212", 238.6, "", 3.1), ("K-40", 1460.8, "", 1.0), None]
        supported = supported_isotopes(judge([("Serie Th-232", 99.0)], candidates, 20000))
        shown = [c["isotope"] for c in shown_candidates(candidates, matches, supported)]
        self.assertEqual(shown, ["Ac-228", "Pb-212", "K-40"])
        self.assertEqual(shown_candidates(candidates, matches, None), candidates)


if __name__ == "__main__":
    unittest.main()
