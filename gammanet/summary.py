"""Conclusion of the page "Analysis": whether the result can be trusted, and if not, what to do. No Qt here."""
from dataclasses import dataclass

OK, WARN, INFO = "ok", "warn", "info"
GOOD_FIT = 0.97     # share of the counts that the parts have to explain, see Composition.explained


@dataclass
class Conclusion:
    state: str          # OK, WARN or INFO
    reason: str         # "background", "counts", "unidentified", "residuals", "doubt", "none", "only background" or "fit"
    action: str = ""    # function that helps: "measure", "timed", "composition", "nuclides" or "regions"
    places: tuple = ()  # keV of the residuals
    names: tuple = ()   # classes that are in doubt


def good_fit(composition, left) -> bool:
    """`left`: the result of composition.unexplained()."""
    return not left and composition.explained >= GOOD_FIT


def conclude(verdict, composition) -> Conclusion:
    """`composition` is None without a background. The first problem that has to be solved is the one that is told."""
    if verdict.state == "few":
        return Conclusion(WARN, "counts", "timed")
    if composition is None:
        return Conclusion(WARN, "background", "measure")
    if verdict.state in ("unknown", "beta"):
        return Conclusion(WARN, "unidentified", "nuclides")
    left = composition.unexplained()
    if not good_fit(composition, left):
        return Conclusion(WARN, "residuals", "composition", places=tuple(energy for energy, _ in left))
    if verdict.missing_counts:
        return Conclusion(WARN, "counts", "timed")
    doubt = tuple(f.label for f in verdict.findings if f.level != "high") + tuple(label for label, _ in verdict.possible)
    if doubt:
        return Conclusion(WARN, "doubt", "nuclides", names=doubt)
    if verdict.state == "background":
        return Conclusion(OK, "only background", "regions")
    if not verdict.findings:
        return Conclusion(INFO, "none", "regions")
    return Conclusion(OK, "fit", "regions")
