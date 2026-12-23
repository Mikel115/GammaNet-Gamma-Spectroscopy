"""Single answer of the network and the peaks. Run with: python -m unittest discover tests"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gammanet.verdict import judge  # noqa: E402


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


if __name__ == "__main__":
    unittest.main()
