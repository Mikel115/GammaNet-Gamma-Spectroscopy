"""Colours of the interface, light or dark, with plots that look like graph paper.

They change while the app is open: read them as theme.C_TEXT each time something is painted, and paint in a function
given to Texts.paint() what is made only once.
"""

LIGHT = dict(
    C_BG="#ffffff",
    C_SIDEBAR="#eaf1ef",
    C_SURFACE="#ffffff",
    C_RAISED="#f4f8f7",
    C_FIELD="#ffffff",       # check boxes and what is typed in
    C_HOVER="#dfebe8",
    C_BORDER="#c3d2cf",
    C_STRIPE="#f4f8f7",      # every other row of a table
    C_SELECTED="#cfe5e2",
    C_TEXT="#14302f",
    C_TEXT_DIM="#4d6462",
    C_TEXT_OFF="#8fa09e",
    C_AXIS="#8fa5a2",        # axes of the plots, and their grid with some transparency
    C_ACCENT="#0b6e70",      # spectrum and main action
    C_ACCENT_HOVER="#0f8b8d",
    C_ON_ACCENT="#ffffff",   # text over the accent and other strong colours
    C_PEAK="#d4541a",        # detected peaks and the region in use
    C_MARK="#1f35c7",        # peaks of the source or isotope clicked in the lists
    C_BACKGROUND="#6f8784",  # background curve
    C_COMPARE="#7a3e9d",     # spectrum to compare with, and dose
    C_ALARM="#b3261e",       # threshold and alarm

    # Notices and badges: (background, border, text)
    S_OK=("#e0f1e6", "#9fcfb0", "#17683a"),
    S_WARN=("#fdf3dc", "#e3c377", "#7a5200"),
    S_BUSY=("#e0f0ef", "#8cc3c1", "#0b6e70"),
    S_ALARM=("#fde7e4", "#d9534a", "#a52a22"),
    S_BETA=("#f0edf9", "#c0b4e2", "#574a8c"),
    # Sources of a spectrum, in the order they are added
    C_SOURCES=("#d4541a", "#2f6fb0", "#7a3e9d", "#a87900", "#b8336a", "#4b7f1f"),
    # From nothing to the maximum of the spectrogram
    C_MAP=("#ffffff", "#b5dad6", "#3f9f9e", "#0b6e70", "#04302f"),
)
DARK = dict(
    C_BG="#0f1a1b",
    C_SIDEBAR="#152425",
    C_SURFACE="#132021",
    C_RAISED="#1b2c2d",
    C_FIELD="#2a4243",
    C_HOVER="#243a3b",
    C_BORDER="#33494a",
    C_STRIPE="#182829",
    C_SELECTED="#1f4a4b",
    C_TEXT="#e3eeec",
    C_TEXT_DIM="#a3b8b5",
    C_TEXT_OFF="#647978",
    C_AXIS="#6f8886",
    C_ACCENT="#3fbdb6",
    C_ACCENT_HOVER="#5fd0c9",
    C_ON_ACCENT="#07201f",
    C_PEAK="#ff8a50",
    C_MARK="#ff6fd8",
    C_BACKGROUND="#8aa19e",
    C_COMPARE="#c792ea",
    C_ALARM="#ff6f61",
    S_OK=("#173527", "#2f6b4a", "#7ddba2"),
    S_WARN=("#3a2e12", "#7a6124", "#f0c661"),
    S_BUSY=("#15383a", "#2b6a6c", "#7fd6d0"),
    S_ALARM=("#43201d", "#a5443b", "#ff9c91"),
    S_BETA=("#2a2540", "#5b4f8f", "#c3b6f2"),
    C_SOURCES=("#ff8a50", "#6cabea", "#c792ea", "#d9ab3a", "#f07aa8", "#93c95f"),
    C_MAP=("#132021", "#1c5254", "#2b9793", "#7fdcd5", "#f1fffd"),
)

C_ICON_BG = "#0e1116"     # behind the logo in the icon of the window
is_dark = False


def use(dark):
    """Choose the colours. What is already on screen has to be painted again."""
    globals().update(DARK if dark else LIGHT, is_dark=dark)


use(False)
