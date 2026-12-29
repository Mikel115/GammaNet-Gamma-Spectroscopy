"""Single answer of the network and the peaks. Run with: python -m unittest discover tests"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gammanet.isotopes import compton_edges, identify_peak, label_scores, score_isotopes  # noqa: E402
from gammanet.verdict import (  # noqa: E402
    BETA, MIN_COUNTS, UNKNOWN, judge, shown_candidates, supported_isotopes,
)


def peaks(**confidences):
    return [{"isotope": name.replace("_", "-"), "confidence": c} for name, c in confidences.items()]


class VerdictTest(unittest.TestCase):
    def levels(self, verdict):
        return [(f.label, f.level) for f in verdict.findings]

    def test_nothing_is_said_with_few_counts(self):
        verdict = judge([("Cs-137", 99.0)], peaks(Cs_137=90), MIN_COUNTS - 1)
        self.assertEqual((verdict.state, verdict.findings, verdict.missing_counts), ("few", [], 1))

    def test_the_peaks_raise_the_confidence(self):
        self.assertEqual(self.levels(judge([("Cs-137", 99.0)], peaks(Cs_137=90), 20000)), [("Cs-137", "high")])
        self.assertEqual(self.levels(judge([("Cs-137", 99.0)], [], 20000)), [("Cs-137", "medium")])
        self.assertEqual(self.levels(judge([("Cs-137", 85.0)], [], 20000)), [("Cs-137", "low")])

    def test_the_counts_limit_it(self):
        for counts, level in ((MIN_COUNTS, "medium"), (19999, "medium"), (20000, "high")):
            self.assertEqual(self.levels(judge([("Cs-137", 99.0)], peaks(Cs_137=90), counts)), [("Cs-137", level)])

    def test_the_peaks_alone_do_not_name_a_source(self):
        self.assertEqual(judge([("Cs-137", 3.0)], peaks(Tl_201=80), 20000).state, "nothing")

    def test_a_series_needs_two_of_its_isotopes(self):
        network = [("Serie Th-232", 99.0)]
        self.assertEqual(judge(network, peaks(Pb_212=70), 20000).findings[0].level, "medium")
        self.assertEqual(judge(network, peaks(Pb_212=70, Tl_208=70), 20000).findings[0].level, "high")

    def test_natural_sources_have_to_be_compared_with_a_background(self):
        network = [("Serie Th-232", 99.0), ("Cs-137", 90.0)]
        self.assertEqual([f.label for f in judge(network, [], 20000).findings if f.unchecked], ["Serie Th-232"])
        self.assertEqual([f.label for f in judge(network, [], 20000, 0.5).findings if f.unchecked], [])

    def test_nothing_over_the_background(self):
        self.assertEqual(judge([("K-40", 20.0)], [], 20000, 0.01).state, "background")
        self.assertEqual(judge([("K-40", 20.0)], [], 20000, 0.40).state, "nothing")
        self.assertEqual(judge([("K-40", 20.0)], [], 20000).state, "nothing")

    def test_the_series_of_uranium_contains_that_of_radium(self):
        network = [("Serie Ra-226", 99.0), ("Serie U-238", 90.0)]
        self.assertEqual([f.label for f in judge(network, [], 20000).findings], ["Serie U-238"])
        self.assertEqual([f.label for f in judge(network[:1], [], 20000).findings], ["Serie Ra-226"])

    def test_a_little_radium_can_be_radon(self):
        network = [("Serie Ra-226", 99.0)]
        weak = judge(network, [], 20000, 0.08)
        self.assertEqual((weak.state, weak.findings, weak.radon), ("background", [], True))
        self.assertEqual(judge(network, [], 20000, 0.12).state, "found")
        self.assertEqual(judge(network + [("Cs-137", 90.0)], [], 20000, 0.08).state, "found")
        # Also next to something else: what counts is how much the radium adds
        for share, labels in ((0.02, ["Serie Th-232"]), (0.2, ["Serie Th-232", "Serie Ra-226"])):
            both = judge([("Serie Th-232", 99.0, 0.3), ("Serie Ra-226", 95.0, share)], [], 20000, 0.5)
            self.assertEqual((both.state, [f.label for f in both.findings], both.radon), ("found", labels, share < 0.1))
        self.assertEqual(judge([("Serie Ra-226", 95.0, 0.02)], [], 20000, 0.5).state, "nothing")

    def test_beta_emitters(self):
        self.assertEqual(judge([(BETA, 90.0)], [], 20000).state, "beta")
        self.assertEqual(judge([("Cs-137", 3.0)], [], 20000, 0.8, beta=True).state, "beta")
        self.assertEqual(judge([], [], MIN_COUNTS - 1, 0.8, beta=True).state, "few")
        rock = judge([("K-40", 60.0)], [], 9000, 0.8, beta=True)   # its peaks are still too small to be seen
        self.assertEqual((rock.state, rock.possible), ("nothing", [("K-40", 60.0)]))
        both = judge([(BETA, 90.0), ("Cs-137", 80.0)], [], 20000)
        self.assertEqual((both.state, [f.label for f in both.findings], both.beta), ("found", ["Cs-137"], 0.0))

    def test_something_unknown(self):
        self.assertEqual(judge([(UNKNOWN, 90.0)], [], 20000).state, "unknown")
        both = judge([(UNKNOWN, 90.0), ("Cs-137", 80.0)], peaks(Cs_137=90), 20000)
        self.assertEqual((both.state, both.unknown), ("found", 90.0))
        self.assertIsNone(supported_isotopes(both))   # its peaks can be of anything


    def test_cadmium_needs_its_peak(self):   # the network takes the X-rays of a tube for it
        for pct in (99.0, 60.0):
            verdict = judge([("Cd-109", pct)], peaks(Pb_X_ray=70), 50000)
            self.assertEqual((verdict.state, verdict.findings, verdict.possible), ("nothing", [], []))
        found = judge([("Cd-109", 99.0)], score_isotopes([88.0], [900]), 50000)
        self.assertEqual([(f.label, f.level, f.peaks) for f in found.findings], [("Cd-109", "high", ["Cd-109"])])
        both = judge([("Cd-109", 99.0), ("Cs-137", 99.0)], peaks(Cs_137=90), 50000)
        self.assertEqual([f.label for f in both.findings], ["Cs-137"])

    def test_what_is_not_sure_is_only_possible(self):
        verdict = judge([("Am-241", 55.0), ("Cs-137", 99.0), ("Co-60", 70.0), ("Zn-65", 40.0), (BETA, 60.0)], [], 20000)
        self.assertEqual([f.label for f in verdict.findings], ["Cs-137"])
        self.assertEqual(verdict.possible, [("Co-60", 70.0), ("Am-241", 55.0)])
        alone = judge([(BETA, 60.0), (UNKNOWN, 55.0)], [], 20000)
        self.assertEqual((alone.state, alone.possible, alone.beta, alone.unknown), ("nothing", [(BETA, 60.0), (UNKNOWN, 55.0)], 0.0, 0.0))
        # The natural ones are in every background: they only count with one to compare
        self.assertEqual(judge([("K-40", 60.0)], [], 20000).possible, [])
        self.assertEqual(judge([("K-40", 60.0)], [], 20000, 0.5).possible, [("K-40", 60.0)])
        # The series of uranium contains that of radium, but if only radium is sure, it is the one to name
        both = judge([("Serie Ra-226", 95.0), ("Serie U-238", 60.0)], [], 20000, 0.5)
        self.assertEqual(([f.label for f in both.findings], both.possible), (["Serie Ra-226"], [("Serie U-238", 60.0)]))


class PeakLabels(unittest.TestCase):
    """The label of a peak cannot contradict the result. Peaks (keV: height) taken from the real spectra."""
    THORIUM = {65.4: 1774, 241.7: 1000, 334.9: 286, 582.4: 152, 917.6: 71}

    @staticmethod
    def labels(peaks, *classes, counts=20000):
        candidates = score_isotopes(list(peaks), list(peaks.values()))
        supported = supported_isotopes(judge([(c, 99.0) for c in classes], candidates, counts))
        scores = label_scores(candidates, supported)
        matches = [identify_peak(e, candidate_scores=scores, supported=supported) for e in peaks]
        return [m and m[0] for m in matches]

    def test_thorium(self):  # the first one, X-rays of the tungsten of the rod, was labelled Ir-192
        labels = self.labels(self.THORIUM, "Serie Th-232")
        self.assertIsNone(labels[0])
        self.assertEqual(labels[1:], ["Pb-212", "Ac-228", "Tl-208", "Ac-228"])

    def test_scatter_is_not_thorium_234(self):  # a hump that potassium leaves when the background is subtracted
        peaks = {94.1: 230, 1463.9: 29}
        self.assertEqual(self.labels(peaks, "K-40"), [None, "K-40"])
        self.assertEqual(self.labels(peaks, "K-40", "Uranio purificado (sin Ra)"), ["Th-234", "K-40"])
        self.assertEqual(self.labels({63.0: 200, 94.1: 230, 1463.9: 29}, "K-40")[1], "Th-234")   # two of its lines

    def test_high_energy_peaks_of_thorium(self):  # both were unknown in a real spectrum of 11 hours
        peaks = {234.4: 18700, 574.8: 3400, 909.7: 1450, 1549.8: 316, 2122.7: 167}
        self.assertEqual(self.labels(peaks, "Serie Th-232"), ["Pb-212", "Tl-208", "Ac-228", "Ac-228", "Tl-208"])
        self.assertAlmostEqual(identify_peak(2122.7, supported={"Tl-208"})[1], 2103.5)
        self.assertIsNone(identify_peak(2122.7, candidate_scores={"Tl-208": 90.0}, supported={"Cs-137"}))

    def test_lines_that_cannot_be_separated(self):  # in a real spectrum, its centre is at 334 keV
        for energy in (327.5, 334.0):
            self.assertAlmostEqual(identify_peak(energy, supported={"Ac-228"})[1], 338.3)

    def test_potassium_next_to_thorium(self):  # the wider tolerance must not take the peak of the background
        for energy in (1440.0, 1461.0, 1480.0):
            self.assertEqual(identify_peak(energy, candidate_scores={"K-40": 90.0}, supported={"Pb-212", "Tl-208", "Ac-228"})[0], "K-40")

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

    def test_compton_edge(self):   # potassium leaves one at 1167 keV, that was unknown in a real spectrum of 56 hours
        k, cs, co = ("K-40", 1460.8, "", 1.0), ("Cs-137", 661.7, "", 1.0), ("Co-60", 1332.5, "", 1.0)
        self.assertEqual(compton_edges([95.0, 230.0, 1167.0, 1456.0], [9788, 5122, 1249, 1419], [None, None, None, k]),
                         [False, False, True, False])
        self.assertEqual(compton_edges([430.0, 661.0], [300, 1200], [None, cs]), [True, False])
        self.assertEqual(compton_edges([1167.0, 1456.0], [1249, 400], [None, k]), [False, False])     # too high for that line
        self.assertEqual(compton_edges([1000.0, 1300.0, 1456.0], [100, 100, 900], [None, None, k]), [False] * 3)
        self.assertEqual(compton_edges([1173.0, 1332.0, 1456.0], [100, 90, 900], [co, co, k]), [False] * 3)   # already named
        self.assertEqual(compton_edges([1167.0], [100], [None]), [False])
        # The photons that come back from the surroundings, not the edge of the 303 keV line
        self.assertEqual(compton_edges([148.0, 303.0, 356.0], [500, 700, 2000], [None, ("Ba-133", 302.9, "", 1.0), ("Ba-133", 356.0, "", 1.0)]), [False] * 3)
        # The chains have so many lines that there would be an edge anywhere
        self.assertEqual(compton_edges([700.0, 911.0], [100, 900], [None, ("Ac-228", 911.2, "", 1.0)]), [False, False])

    def test_the_table_agrees_with_the_labels(self):
        candidates = peaks(Ra_224=99, Ac_228=88, Pb_212=75, La_140=51, K_40=60)
        matches = [("Pb-212", 238.6, "", 3.1), ("K-40", 1460.8, "", 1.0), None]
        supported = supported_isotopes(judge([("Serie Th-232", 99.0)], candidates, 20000))
        shown = [c["isotope"] for c in shown_candidates(candidates, matches, supported)]
        self.assertEqual(shown, ["Ac-228", "Pb-212", "K-40"])
        self.assertEqual(shown_candidates(candidates, matches, None), candidates)


if __name__ == "__main__":
    unittest.main()
