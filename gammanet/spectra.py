"""
Spectra saved by the Radiacode apps (.xml, .csv, .rcspg, or a .zip with several) and by GammaNet (.xml, .csv).
It also writes .n42 and .spe, for other programs. No Qt here.

The structure of the .rcspg files was learnt from radiacode-tools, by Chris Kuethe (MIT license):
https://github.com/ckuethe/radiacode-tools
"""
import csv
import io
import os
import re
import struct
import xml.etree.ElementTree as ET
import zipfile
import zlib
from dataclasses import dataclass
from datetime import datetime
from xml.sax.saxutils import escape

import numpy as np

from gammanet.i18n import tr
from gammanet.share import detector_model
from gammanet.spectrogram import Sample, Spectrogram

EXTENSIONS = (".xml", ".csv", ".rcspg", ".zip")
MAX_BYTES = 200_000_000  # far above any real file: a wrong one must not fill the memory
MAX_CHANNELS = 65536
MAX_DATE = 4_102_444_800  # year 2100, Unix time. Windows cannot show dates before 1970 or far away
_FILETIME_1970 = 116_444_736_000_000_000  # .rcspg dates are Windows ones: units of 100 ns since 1601


@dataclass
class Spectrum:
    energies: np.ndarray            # calibration stored in the file
    counts: np.ndarray
    live_time_s: float | None = None
    name: str = ""
    serial: str | None = None
    measured_at: float | None = None  # end of the measurement, Unix time
    background: "Spectrum | None" = None  # the one saved in the same file
    spectrogram: Spectrogram | None = None  # if the file is one, the samples that add up to this spectrum


def read_spectra(path: str) -> list[Spectrum]:
    """Every spectrum of a file, at least one. ValueError, with a text for the user, if it cannot be used."""
    if os.path.getsize(path) > MAX_BYTES:
        raise ValueError(tr("The file is too big to be a spectrum."))
    with open(path, "rb") as f:
        data = f.read()
    name = os.path.basename(path)
    if os.path.splitext(name)[1].lower() != ".zip":
        return _read(name, data)

    found, total, problem = [], 0, None
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            for info in archive.infolist():
                inner = os.path.basename(info.filename)
                if os.path.splitext(inner)[1].lower() not in EXTENSIONS[:3]:
                    continue
                total += info.file_size
                if total > MAX_BYTES:
                    raise ValueError(tr("The file is too big to be a spectrum."))
                try:
                    found += _read(inner, archive.read(info))
                except ValueError as e:  # the others may be fine
                    problem = e
    except (zipfile.BadZipFile, zlib.error, EOFError, RuntimeError, NotImplementedError) as e:  # damaged, or with a password
        raise ValueError(tr("The .zip file could not be read: {e}", e=e)) from e
    if not found:
        raise problem or ValueError(tr("The .zip file has no spectra."))
    return found


def _read(name: str, data: bytes) -> list[Spectrum]:
    ext = os.path.splitext(name)[1].lower()
    if ext == ".xml":
        spectra = _read_xml(data)
    elif ext == ".csv":
        spectra = [_read_csv(name, data.decode("utf-8-sig", errors="replace"))]
    elif ext == ".rcspg":
        spectra = [_read_rcspg(data.decode("utf-8-sig", errors="replace"))]
    else:
        raise ValueError(tr("Unsupported format. Choose a .xml, .csv, .rcspg or .zip file."))
    for spectrum in spectra:
        spectrum.name = spectrum.name or os.path.splitext(name)[0]
        _check(spectrum)
        if spectrum.background is not None:
            _check(spectrum.background)
    return spectra


def _check(s: Spectrum):
    """Refuse what the analysis cannot use, instead of showing wrong isotopes."""
    n = len(s.counts)
    if not 16 <= n <= MAX_CHANNELS:
        raise ValueError(tr("The file has {n} channels: it does not look like a gamma spectrum.", n=n))
    if not np.all(np.isfinite(s.counts)) or np.any(s.counts < 0) or not np.all(np.isfinite(s.energies)):
        raise ValueError(tr("The file has counts or energies that are not valid."))
    if not np.all(np.diff(s.energies) > 0):
        raise ValueError(tr("The energies of the file do not increase from one channel to the next."))
    if n >= 256 and s.energies[0] in (0, 1) and np.all(np.diff(s.energies) == 1):  # 0, 1, 2…: channel numbers
        raise ValueError(tr("The file has channels but no energy calibration. Export the spectrum as .xml, which "
                            "includes it."))
    if s.live_time_s is not None and not 0 < s.live_time_s < float("inf"):
        s.live_time_s = None
    if s.measured_at is not None and not 86400 < s.measured_at < MAX_DATE:
        s.measured_at = None


# ------------------------------------------------------------------
# .xml, the format of the Radiacode apps and of BecqMoni
# ------------------------------------------------------------------
def _tag(el):
    return el.tag.split("}")[-1]


def _texts(root, *tags):
    """Non-empty texts of the elements with one of those names, in the order of the file."""
    return [el.text.strip() for el in root.iter() if _tag(el) in tags and el.text and el.text.strip()]


def _numbers(texts):
    try:
        return [float(t.replace(",", ".")) for t in texts]
    except ValueError as e:
        raise ValueError(tr("The file has counts or energies that are not valid.")) from e


def _unix_time(text):
    try:
        return datetime.fromisoformat(text).timestamp()
    except (ValueError, OSError, OverflowError):
        return None


def _xml_layer(el) -> Spectrum:
    counts = np.array(_numbers(_texts(el, "DataPoint")), dtype=float)
    if not len(counts):
        raise ValueError(tr("The XML file has no <DataPoint> elements."))
    channels = np.arange(len(counts), dtype=float)
    coefficients = _numbers(_texts(el, "Coefficient"))
    energies = sum(c * channels ** i for i, c in enumerate(coefficients)) if len(coefficients) >= 2 else channels
    times = (parse_duration(t) for tag in ("LiveTime", "MeasurementTime", "RealTime", "Duration") for t in _texts(el, tag)[:1])
    return Spectrum(energies, counts, next((t for t in times if t), None),
                    name=next(iter(_texts(el, "SpectrumName")), ""),
                    serial=next(iter(_texts(el, "SerialNumber")), None))


def _read_xml(data: bytes) -> list[Spectrum]:
    try:
        root = ET.fromstring(data)
    except (ET.ParseError, LookupError) as e:  # LookupError: an encoding that does not exist
        raise ValueError(tr("The .xml file could not be read: {e}", e=e)) from e
    spectra = []
    for result in [el for el in root.iter() if _tag(el) == "ResultData"] or [root]:
        layers = {}
        for el in result.iter():
            if _tag(el) in ("EnergySpectrum", "BackgroundEnergySpectrum"):
                layers.setdefault(_tag(el), el)
        main = layers.get("EnergySpectrum")
        spectrum = _xml_layer(result if main is None else main)
        ends = _texts(result, "EndTime")  # the first one is that of the spectrum; the second, that of its background
        spectrum.measured_at = _unix_time(ends[0]) if ends else None
        embedded = layers.get("BackgroundEnergySpectrum")
        if embedded is not None and main is not None and _texts(embedded, "DataPoint"):
            spectrum.background = _xml_layer(embedded)
            spectrum.background.measured_at = _unix_time(ends[1]) if len(ends) > 1 else None
        spectra.append(spectrum)
    return spectra


def _coefficients(energies):
    """The calibration as a polynomial of degree 2, the only one that fits in the files."""
    channels = np.arange(len(energies), dtype=float)
    a2, a1, a0 = np.polyfit(channels, energies, 2)
    if np.max(np.abs(a0 + a1 * channels + a2 * channels ** 2 - energies)) > 0.5:
        raise ValueError(tr("The calibration of this spectrum does not fit in this type of file. Save it as .csv."))
    return a0, a1, a2


def _xml_dates(s: Spectrum) -> str:
    if s.measured_at is None:
        return ""
    start, end = (datetime.fromtimestamp(t).isoformat(timespec="seconds")
                  for t in (s.measured_at - (s.live_time_s or 0.0), s.measured_at))
    return f"      <StartTime>{start}</StartTime>\n      <EndTime>{end}</EndTime>\n"


def _xml_text(tag: str, s: Spectrum) -> str:
    seconds = s.live_time_s
    times = (f"        <MeasurementTime>{seconds:.0f}</MeasurementTime>\n        <LiveTime>{seconds:.3f}</LiveTime>\n"
             if seconds else "")
    coefficients = "".join(f"            <Coefficient>{c:.9g}</Coefficient>\n" for c in _coefficients(s.energies))
    points = "".join(f"          <DataPoint>{c:.10g}</DataPoint>\n" for c in s.counts)
    return f"""      <{tag}>
        <NumberOfChannels>{len(s.counts)}</NumberOfChannels>
        <ChannelPitch>1</ChannelPitch>
        <SpectrumName>{escape(s.name)}</SpectrumName>
        <Comment></Comment>
        <SerialNumber>{escape(s.serial or "")}</SerialNumber>
        <EnergyCalibration>
          <PolynomialOrder>2</PolynomialOrder>
          <Coefficients>
{coefficients}          </Coefficients>
        </EnergyCalibration>
{times}        <Spectrum>
{points}        </Spectrum>
      </{tag}>
"""


def write_xml(path: str, s: Spectrum):
    """Save a spectrum, with its background if it has one, in the format of the Radiacode apps."""
    background = s.background
    model = (detector_model(s.serial or "") or "").replace("RC-", "RadiaCode-")
    text = f"""<?xml version="1.0" encoding="utf-8"?>
<ResultDataFile xmlns:xsd="http://www.w3.org/2001/XMLSchema" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">
  <FormatVersion>120920</FormatVersion>
  <ResultDataList>
    <ResultData>
      <DeviceConfigReference>
        <Name>{model}</Name>
      </DeviceConfigReference>
      <SampleInfo>
        <Name>{escape(s.name)}</Name>
        <Note></Note>
      </SampleInfo>
      <BackgroundSpectrumFile>{escape(background.name) if background else ""}</BackgroundSpectrumFile>
{_xml_dates(s)}{_xml_text("EnergySpectrum", s)}"""
    if background is not None:
        # Dates are told apart by their order: those of the background only make sense after the others
        text += (_xml_dates(background) if s.measured_at is not None else "") + _xml_text("BackgroundEnergySpectrum", background)
    text += """      <Visible>true</Visible>
      <PulseCollection>
        <Format>Base64 encoded binary</Format>
        <Pulses />
      </PulseCollection>
    </ResultData>
  </ResultDataList>
</ResultDataFile>
"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


# ------------------------------------------------------------------
# .n42 and .spe, for other programs
# ------------------------------------------------------------------
def _n42_measurement(s: Spectrum, kind: str) -> tuple[str, str]:
    """(calibration, measurement) of a spectrum. The standard asks for the date and the time: if unknown, they are left out."""
    seconds, start = s.live_time_s, ""
    if s.measured_at is not None:
        began = datetime.fromtimestamp(s.measured_at - (seconds or 0.0)).astimezone()
        start = f"    <StartDateTime>{began.isoformat(timespec='seconds')}</StartDateTime>\n"
    real = f"    <RealTimeDuration>PT{seconds:.10g}S</RealTimeDuration>\n" if seconds else ""
    live = f"      <LiveTimeDuration>PT{seconds:.10g}S</LiveTimeDuration>\n" if seconds else ""
    calibration = f"""  <EnergyCalibration id="{kind}Calibration">
    <CoefficientValues>{" ".join(f"{c:.9g}" for c in _coefficients(s.energies))}</CoefficientValues>
  </EnergyCalibration>
"""
    measurement = f"""  <RadMeasurement id="{kind}">
    <MeasurementClassCode>{kind}</MeasurementClassCode>
{start}{real}    <Spectrum id="{kind}Spectrum" radDetectorInformationReference="Detector" energyCalibrationReference="{kind}Calibration">
{live}      <ChannelData compressionCode="None">{" ".join(f"{c:.10g}" for c in s.counts)}</ChannelData>
    </Spectrum>
  </RadMeasurement>
"""
    return calibration, measurement


def write_n42(path: str, s: Spectrum):
    """Save a spectrum, with its background if it has one, as ANSI N42.42-2012."""
    model = detector_model(s.serial or "")
    crystal = ("<RadDetectorKindCode>CsI</RadDetectorKindCode>" if model and not model.endswith("G") else
               "<RadDetectorKindCode>Other</RadDetectorKindCode>\n    <RadDetectorDescription>"
               f"{'GAGG(Ce)' if model else 'Unknown'}</RadDetectorDescription>")
    identifier = f"    <RadInstrumentIdentifier>{escape(s.serial)}</RadInstrumentIdentifier>\n" if s.serial else ""
    parts = [_n42_measurement(s, "Foreground")]
    if s.background is not None:
        parts.append(_n42_measurement(s.background, "Background"))
    calibrations, measurements = ("".join(texts) for texts in zip(*parts))
    text = f"""<?xml version="1.0" encoding="utf-8"?>
<RadInstrumentData xmlns="http://physics.nist.gov/N42/2011/N42">
  <RadInstrumentDataCreatorName>GammaNet</RadInstrumentDataCreatorName>
  <RadInstrumentInformation id="Instrument">
    <RadInstrumentManufacturerName>Radiacode</RadInstrumentManufacturerName>
{identifier}    <RadInstrumentModelName>{model or "Unknown"}</RadInstrumentModelName>
    <RadInstrumentClassCode>Spectroscopic Personal Radiation Detector</RadInstrumentClassCode>
    <RadInstrumentVersion>
      <RadInstrumentComponentName>Software</RadInstrumentComponentName>
      <RadInstrumentComponentVersion>GammaNet</RadInstrumentComponentVersion>
    </RadInstrumentVersion>
  </RadInstrumentInformation>
  <RadDetectorInformation id="Detector">
    <RadDetectorCategoryCode>Gamma</RadDetectorCategoryCode>
    {crystal}
  </RadDetectorInformation>
{calibrations}{measurements}</RadInstrumentData>
"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def write_spe(path: str, s: Spectrum):
    """Save a spectrum in the text format of the IAEA. It has no place for the background."""
    a0, a1, a2 = (f"{c:.9g}" for c in _coefficients(s.energies))
    lines = ["$SPEC_ID:", re.sub(r"\s+", " ", s.name).strip().lstrip("$") or "GammaNet"]
    if s.measured_at is not None:
        lines += ["$DATE_MEA:", f"{datetime.fromtimestamp(s.measured_at - (s.live_time_s or 0.0)):%m/%d/%Y %H:%M:%S}"]
    if s.live_time_s:
        lines += ["$MEAS_TIM:", f"{s.live_time_s:.10g} {s.live_time_s:.10g}"]   # live and real
    lines += ["$DATA:", f"0 {len(s.counts) - 1}", *(f"{c:.10g}" for c in s.counts)]
    lines += ["$ENER_FIT:", f"{a0} {a1}", "$MCA_CAL:", "3", f"{a0} {a1} {a2} keV", "$ENDRECORD:"]
    with open(path, "w", encoding="utf-8", newline="\r\n") as f:
        f.write("\n".join(lines) + "\n")


def parse_duration(text: str):
    """Numeric seconds, HH:MM:SS or ISO-8601 (PT1H2M3S) as seconds; None if it is something else."""
    s = text.strip()
    try:
        return float(s.replace(",", "."))
    except ValueError:
        pass
    m = re.fullmatch(r"P?(?:(\d+)D)?T?(?:(\d+)H)?(?:(\d+)M)?(?:(\d+(?:\.\d+)?)S)?", s, re.IGNORECASE)
    if m and any(m.groups()):
        return sum(float(value or 0) * unit for value, unit in zip(m.groups(), (86400.0, 3600.0, 60.0, 1.0)))
    m = re.fullmatch(r"(?:(\d+):)?(\d+):(\d+(?:\.\d+)?)", s)
    if m:
        return sum(float(value or 0) * unit for value, unit in zip(m.groups(), (3600.0, 60.0, 1.0)))
    return None


# ------------------------------------------------------------------
# .csv
# ------------------------------------------------------------------
def _read_csv(name: str, text: str) -> Spectrum:
    sample = text[:2048]
    delimiter = max(",;\t", key=sample.count)
    if delimiter == "," and sample.count(";"):  # "12,5;30": the commas are decimal ones
        delimiter = ";"
    try:
        rows = [r for r in csv.reader(io.StringIO(text), delimiter=delimiter) if any(cell.strip() for cell in r)]
    except csv.Error as e:
        raise ValueError(tr("Could not read numeric energy and counts columns from the CSV file.")) from e
    if not rows:
        raise ValueError(tr("The CSV file is empty."))

    header = [h.strip().lower() for h in rows[0]]
    e_col, c_col = (1, 2) if len(header) >= 3 else (0, 1)  # channel, energy, counts; or energy, counts
    if any(re.search(r"[a-z]", h) for h in header):
        e_found = [i for i, h in enumerate(header) if "energ" in h or "kev" in h]
        c_found = [i for i, h in enumerate(header) if "count" in h or "cuenta" in h or "cps" in h]
        if e_found and c_found and e_found[0] != c_found[0]:
            e_col, c_col = e_found[0], c_found[0]

    energies, counts = [], []
    for r in rows:
        try:
            e, c = float(r[e_col].strip().replace(",", ".")), float(r[c_col].strip().replace(",", "."))
        except (ValueError, IndexError):
            continue
        energies.append(e)
        counts.append(c)
    if not energies:
        raise ValueError(tr("Could not read numeric energy and counts columns from the CSV file."))
    # The Radiacode app only writes the time in the name: Spectrum_2021-05-12_13-53-55_1426s.csv
    seconds = re.search(r"_(\d+)s\b[^_]*\.csv$", name, re.IGNORECASE)
    return Spectrum(np.array(energies), np.array(counts), float(seconds[1]) if seconds else None)


# ------------------------------------------------------------------
# .rcspg: a spectrogram, which also gives the spectrum that its samples add up to
# ------------------------------------------------------------------
def _read_rcspg(text: str) -> Spectrum:
    """
    Line 1: "Name: value" fields separated by tabs. Line 2: in hexadecimal, the spectrum the Radiacode had already
    accumulated when the recording began (seconds, a0, a1, a2, counts). The rest: date, seconds and counts of each
    sample, without the zeros of the end.
    """
    try:
        lines = text.splitlines()
        fields = dict(field.split(": ", 1) for field in lines[0].split("\t") if ": " in field)
        if "Spectrogram" not in fields or not lines[1].startswith("Spectrum:"):
            raise ValueError
        raw = bytes.fromhex(lines[1].split(":", 1)[1])
        before_s, a0, a1, a2 = struct.unpack_from("<I3f", raw)
        before = np.frombuffer(raw, dtype="<u4", offset=16).astype(float)
        n = int(fields.get("Channels", len(before)))
        if not 0 < n <= MAX_CHANNELS:
            raise ValueError
        counts, seconds, end, samples = np.zeros(n), 0.0, None, []
        for line in lines[2:]:
            values = line.split()
            if len(values) < 2:
                continue
            sample, recorded = np.zeros(n), values[2:2 + n]
            sample[:len(recorded)] = recorded
            counts += sample
            seconds += float(values[1])
            end = (int(values[0]) - _FILETIME_1970) / 1e7
            samples.append(Sample(float(values[1]), sample, end))
    except (ValueError, IndexError, OverflowError, struct.error) as e:
        raise ValueError(tr("The .rcspg file could not be read: it does not have the structure of a Radiacode "
                            "spectrogram.")) from e
    if not counts.any() and len(before) == n:  # nothing recorded: what there was before is all there is
        counts, seconds = before, float(before_s)
    channels = np.arange(n, dtype=float)
    energies, name = a0 + a1 * channels + a2 * channels ** 2, fields["Spectrogram"].strip()
    serial = fields.get("Device serial", "").strip() or None
    samples = [s for s in samples if 0 < s.seconds < float("inf")]
    return Spectrum(energies, counts, seconds or None, name, serial, end,
                    spectrogram=Spectrogram(energies, samples, name, serial) if samples else None)


def write_rcspg(path: str, s: Spectrogram):
    """Save a spectrogram with the structure that _read_rcspg describes, without a spectrum from before."""
    n = len(s.energies)
    channels = np.arange(n, dtype=float)
    a2, a1, a0 = np.polyfit(channels, s.energies, 2)
    ends = [int((sample.ended_at or 0) * 1e7) + _FILETIME_1970 for sample in s.samples]
    begin = ends[0] - int(s.samples[0].seconds * 1e7)
    date = datetime.fromtimestamp((begin - _FILETIME_1970) / 1e7)
    head = {"Spectrogram": re.sub(r"\s+", " ", s.name), "Time": f"{date:%Y-%m-%d %H:%M:%S}", "Timestamp": begin,
            "Accumulation time": round(s.seconds), "Channels": n, "Device serial": s.serial or "", "Flags": 1, "Comment": ""}
    before = struct.pack("<I3f", 0, a0, a1, a2) + bytes(4 * n)
    whole = np.diff(np.round(s.edges())).astype(int)  # the format has whole seconds: rounded without adding up errors
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\t".join(f"{key}: {value}" for key, value in head.items()) + "\n")
        f.write(f"Spectrum: {before.hex(' ').upper()}\n")
        for end, seconds, sample in zip(ends, whole, s.samples):
            f.write("\t".join(str(int(v)) for v in (end, seconds, *np.trim_zeros(sample.counts, "b"))) + "\n")
