"""
Languages of the interface. No Qt here.

The English text in the code is also the key: `tr("Clear")` returns it as it is, or its Spanish version
from ES. To add a text, write it in English in the app and add its translation here; the tests fail if
one is missing.
"""

LANGUAGES = {"en": "English", "es": "Español"}
_language = "en"


def set_language(code: str):
    global _language
    _language = code if code in LANGUAGES else "en"


def tr(text: str, **values) -> str:
    """`text` in the current language, with its {placeholders} filled in from `values`."""
    if _language == "es":
        text = ES.get(text, text)
    return text.format(**values) if values else text


def number(value: float, decimals: int = 0) -> str:
    """With the separators of the current language."""
    text = f"{value:,.{decimals}f}"
    return text.translate(str.maketrans(",.", ".,")) if _language == "es" else text


def label_name(label: str) -> str:
    """Name to show for a class or isotope. Internally they keep the Spanish names of the training."""
    return label if _language == "es" else LABELS_EN.get(label, label)


class Texts:
    """Fixed texts and colours of a window, so they can be set again when the language or the theme changes."""

    def __init__(self):
        self._bound = []
        self._painted = []

    def bind(self, setter, text: str):
        """Call `setter` with the translated text, now and on every refresh."""
        self._bound.append((setter, text))
        setter(tr(text))

    def label(self, widget, text: str):
        """`bind` for widget.setText; returns the widget."""
        self.bind(widget.setText, text)
        return widget

    def paint(self, function):
        """Call `function`, which sets the colours of something, now and on every refresh."""
        self._painted.append(function)
        function()

    def refresh(self):
        for function in self._painted:
            function()
        for setter, text in self._bound:
            setter(tr(text))


# Classes of the neural network and names of the library that are not just an isotope
LABELS_EN = {
    "Serie Th-232": "Th-232 series",
    "Serie U-238": "U-238 series",
    "Serie Ra-226": "Ra-226 series",
    "Serie Ra-226 / U-238": "Ra-226 / U-238 series",
    "Activación / Material fisible": "Activation / Fissile material",
    "Fallout (Fisión persistente)": "Fallout (long-lived fission)",
    "Fallout (Fisión reciente)": "Fallout (recent fission)",
    "Uranio purificado (sin Ra)": "Purified uranium (no Ra)",
    "Emisor beta puro (Sr-90)": "Pure beta emitter (Sr-90)",
    "Emisor de positrones (F-18)": "Positron emitter (F-18)",
    "Emisor gamma desconocido": "Unknown gamma source",
    "Aniq. e+e-": "e+e- annih.",
}

ES = {
    "The XML file has no <DataPoint> elements.": "El archivo XML no contiene elementos <DataPoint>.",
    "The CSV file is empty.": "El archivo CSV está vacío.",
    "Could not read numeric energy and counts columns from the CSV file.":
        "No se pudieron leer columnas numéricas de energía y cuentas en el CSV.",
    "Unsupported format. Choose a .xml, .csv, .rcspg or .zip file.":
        "Formato no soportado. Elige un archivo .xml, .csv, .rcspg o .zip.",
    "The file is too big to be a spectrum.": "El archivo es demasiado grande para ser un espectro.",
    "The .zip file could not be read: {e}": "No se pudo leer el archivo .zip: {e}",
    "The .zip file has no spectra.": "El archivo .zip no contiene espectros.",
    "The .xml file could not be read: {e}": "No se pudo leer el archivo .xml: {e}",
    "The .rcspg file could not be read: it does not have the structure of a Radiacode spectrogram.":
        "No se pudo leer el archivo .rcspg: no tiene la estructura de un espectrograma de Radiacode.",
    "The file has {n} channels: it does not look like a gamma spectrum.":
        "El archivo tiene {n} canales: no parece un espectro gamma.",
    "The file has counts or energies that are not valid.": "El archivo tiene cuentas o energías que no son válidas.",
    "The energies of the file do not increase from one channel to the next.":
        "Las energías del archivo no aumentan de un canal al siguiente.",
    "The file has channels but no energy calibration. Export the spectrum as .xml, which includes it.":
        "El archivo tiene canales, pero no la calibración en energía. Exporta el espectro como .xml, que la incluye.",
    "Radiacode spectra ({types})": "Espectros de Radiacode ({types})",
    "Open spectrum…": "Abrir espectro…",
    "Open spectrum": "Abrir espectro",
    "Opens a spectrum saved with a Radiacode (.xml, .csv, .rcspg or .zip) to analyse it. You can also drop the file on the window":
        "Abre un espectro guardado con un Radiacode (.xml, .csv, .rcspg o .zip) para analizarlo. También puedes "
        "arrastrar el archivo a la ventana",
    "Error opening the spectrum": "Error al abrir el espectro",
    "Choose a spectrum": "Elige un espectro",
    "Drag the file here": "Arrastra el archivo aquí",
    "Drop it to open it": "Suéltalo para abrirlo",
    "Drop a single Radiacode file": "Suelta un solo archivo de Radiacode",
    "or": "o",
    "Browse files…": "Buscar en el explorador…",
    "Radiacode files: {types}": "Archivos de Radiacode: {types}",
    "Welcome to GammaNet": "Te damos la bienvenida a GammaNet",
    "Looking for a new version…": "Buscando una versión nueva…",
    "The file has {n} spectra:": "El archivo tiene {n} espectros:",
    "● Saved spectrum": "● Espectro guardado",
    "The file does not say how long the measurement took, so the background is not subtracted. To subtract it, set the x factor by hand (sample time divided by background time) and tick Subtract.":
        "El archivo no indica cuánto duró la medida, así que no se resta el fondo. Para restarlo, ajusta el factor x "
        "a mano (tiempo de la muestra dividido entre tiempo del fondo) y marca Restar.",
    "Check for updates": "Buscar actualizaciones",
    "When the app opens, asks GitHub whether there is a new version. It sends no data about you or your measurements.":
        "Al abrir la app, pregunta a GitHub si hay una versión nueva. No envía datos sobre ti ni sobre tus medidas.",
    "You have the latest version ({v}).": "Tienes la última versión ({v}).",
    "Could not check for a new version: {e}": "No se pudo comprobar si hay una versión nueva: {e}",
    "What's new": "Novedades",
    "Not now": "Ahora no",
    "Update": "Actualización",
    "Update ({mb} MB)": "Actualizar ({mb} MB)",
    "Download page": "Página de descarga",
    "Restart and update": "Reiniciar y actualizar",
    "<b>GammaNet {v} is available.</b> You have {mine}.": "<b>GammaNet {v} está disponible.</b> Tienes la {mine}.",
    "<b>Downloading GammaNet {v}:</b> {percent}%. You can go on measuring.":
        "<b>Descargando GammaNet {v}:</b> {percent}%. Puedes seguir midiendo.",
    "<b>GammaNet {v} is ready.</b> The app will close and open again in a few seconds.":
        "<b>GammaNet {v} está lista.</b> La app se cerrará y volverá a abrirse en unos segundos.",
    "The new version could not be downloaded: {e}\n\nTry again later, or download it from:\n{url}":
        "No se pudo descargar la versión nueva: {e}\n\nPrueba más tarde o descárgala de:\n{url}",
    "The background is being measured. Finish or cancel it before updating.":
        "Se está midiendo el fondo. Termínalo o cancélalo antes de actualizar.",
    "There is a scheduled measurement. Wait until it ends, or cancel it, before updating.":
        "Hay una medida programada. Espera a que termine, o cancélala, antes de actualizar.",
    "The update could not start: {e}": "No se pudo iniciar la actualización: {e}",
    "The previous version is still open.": "La versión anterior sigue abierta.",
    "GammaNet could not be updated, and the version you had is still there. Close every GammaNet window and try again, or download the new version from:\n{url}\n\nDetails: {e}":
        "No se pudo actualizar GammaNet, y se mantiene la versión que tenías. Cierra todas las ventanas de GammaNet y "
        "prueba otra vez, o descarga la versión nueva de:\n{url}\n\nDetalles: {e}",
    "The 'radiacode' library is not installed.": "La librería 'radiacode' no está instalada.",
    "Settings": "Ajustes",
    "Not enough counts yet": "Faltan cuentas",
    "Nothing identified yet": "Nada identificado todavía",
    "No source identified": "Ninguna fuente identificada",
    "The neural network does not recognise anything with a probability of {percent}% or more.":
        "La red neuronal no reconoce nada con una probabilidad del {percent} % o más.",
    "Perhaps, but not sure: {names}.": "Quizá, pero no es seguro: {names}.",
    "Excess without gamma peaks": "Exceso sin picos gamma",
    "Isotope not identified": "Isótopo sin identificar",
    "Possible pure β emitter": "Posible emisor β puro",
    "{percent}% more counts than your background, without peaks that explain them. Typical of beta emitters such as Sr-90, but it can also be a shielded gamma source.":
        "{percent} % más de cuentas que tu fondo, sin picos que lo expliquen. Es típico de emisores beta como el Sr-90, pero también puede ser una fuente gamma blindada.",
    "The neural network recognises the spectrum without peaks of the beta emitters, such as Sr-90 ({percent}%), but it can also be a shielded gamma source.":
        "La red neuronal reconoce el espectro sin picos de los emisores beta, como el Sr-90 ({percent} %), pero también puede ser una fuente gamma blindada.",
    "Unidentified source": "Fuente sin identificar",
    "Unknown gamma source": "Fuente gamma desconocida",
    "The neural network sees a source that is none of those it knows ({percent}%). The energies of its peaks can tell you which one it is.":
        "La red neuronal ve una fuente que no es ninguna de las que conoce ({percent} %). Las energías de sus picos te pueden decir cuál es.",
    "There may also be a source that GammaNet does not know.": "Puede haber también una fuente que GammaNet no conoce.",
    "Only natural background": "Solo fondo natural",
    "The sample adds nothing to your background that the neural network recognises.":
        "La red neuronal no reconoce nada en lo que la muestra añade a tu fondo.",
    "{names}: slightly above your background. It may be just a change in the radon of the air.":
        "{names}: un poco por encima de tu fondo. Puede ser solo un cambio en el radón del aire.",
    "Neural network: {names}.": "Red neuronal: {names}.",
    "Peaks that support it: {names}.": "Picos que lo apoyan: {names}.",
    "No peak supports {names}.": "Ningún pico apoya {names}.",
    "Less sure: {names}.": "Menos seguro: {names}.",
    "{names} may come from the natural background: measure yours to find out.":
        "{names} puede venir del fondo natural: mide el tuyo para saberlo.",
    "{n} more counts are needed for a first result{wait}.":
        "Faltan {n} cuentas para un primer resultado{wait}.",
    "{n} more counts are needed for a reliable result{wait}.":
        "Faltan {n} cuentas para un resultado fiable{wait}.",
    "Show in folder": "Mostrar en la carpeta",
    "The folder no longer exists: {path}": "La carpeta ya no existe: {path}",
    "Identified isotope(s)": "Isótopo(s) identificado(s)",
    "High confidence": "Confianza alta",
    "Medium confidence": "Confianza media",
    "Low confidence": "Confianza baja",
    "Scheduled measurement…": "Medida programada…",
    "Scheduled measurement": "Medida programada",
    "Stops by itself after the time or the counts you choose, warns you and saves the spectrum":
        "Se detiene sola al llegar al tiempo o a las cuentas que elijas, te avisa y guarda el espectro",
    "Stop at": "Parar al llegar a",
    "minutes": "minutos",
    "Start from zero (erases the spectrum accumulated in the Radiacode)":
        "Empezar de cero (borra el espectro acumulado en el Radiacode)",
    "What is already measured counts: {time}, {n} counts.": "Lo ya medido cuenta: {time}, {n} cuentas.",
    "Approximate end: {time}.": "Fin aproximado: {time}.",
    "Choose more than that.": "Elige más que eso.",
    "Save the spectrum when it finishes, in:": "Guardar el espectro al terminar, en:",
    "Change…": "Cambiar…",
    "Start": "Empezar",
    "<b>Measurement finished:</b> {time}, {n} counts.": "<b>Medida terminada:</b> {time}, {n} cuentas.",
    "<b>Measurement interrupted:</b> {time}, {n} counts.": "<b>Medida interrumpida:</b> {time}, {n} cuentas.",
    "Saved in {path}": "Guardada en {path}",
    "It could not be saved: {e}": "No se pudo guardar: {e}",
    "<b>Scheduled measurement:</b> {done} of {target}.": "<b>Medida programada:</b> {done} de {target}.",
    "<b>Scheduled measurement:</b> {done} of {target} counts.": "<b>Medida programada:</b> {done} de {target} cuentas.",
    "Time plot": "Gráfica temporal",
    "Save as .csv…": "Guardar como .csv…",
    "Empty the plot": "Vaciar la gráfica",
    "Save the time plot": "Guardar la gráfica temporal",
    "There are no readings to save.": "No hay lecturas para guardar.",
    "date": "fecha",
    "Last 5 minutes": "Últimos 5 minutos",
    "Last hour": "Última hora",
    "Everything": "Todo",
    "Alarm above": "Alarma por encima de",
    "Dose alarm": "Alarma de dosis",
    "Count rate alarm": "Alarma de tasa de cuentas",
    "Sound": "Sonido",
    "Sound of the alarm": "Sonido de la alarma",
    "Choose one to hear it": "Elige uno para escucharlo",
    "Volume of the alarm": "Volumen de la alarma",
    "The volume of this one is changed in the system": "El volumen de este se cambia en el sistema",
    "Double beep": "Doble pitido",
    "Fast beeps": "Pitidos rápidos",
    "Siren": "Sirena",
    "Chime": "Campana",
    "System sound": "Aviso del sistema",
    "The alarm is only a help: it does not replace a calibrated dosimeter.":
        "La alarma es solo una ayuda: no sustituye a un dosímetro calibrado.",
    "Now": "Ahora",
    "Mean": "Media",
    "Maximum": "Máximo",
    "See the plot": "Ver la gráfica",
    "Dismiss": "Quitar aviso",
    "<b>Alarm:</b> {now}. The limit is {limit}.": "<b>Alarma:</b> {now}. El límite es {limit}.",
    "<b>The alarm went off at {time}.</b> Maximum: {values}.": "<b>La alarma saltó a las {time}.</b> Máximo: {values}.",
    "Spectrogram": "Espectrograma",
    "Open spectrogram…": "Abrir espectrograma…",
    "Open spectrogram": "Abrir espectrograma",
    "Save spectrogram…": "Guardar espectrograma…",
    "Save spectrogram": "Guardar espectrograma",
    "Radiacode spectrograms ({types})": "Espectrogramas de Radiacode ({types})",
    "This file has no spectrogram. Open it in Analysis.":
        "Este archivo no tiene espectrograma. Ábrelo en Análisis.",
    "There is no spectrogram to save.": "No hay ningún espectrograma para guardar.",
    "No spectrogram yet": "Todavía no hay ningún espectrograma",
    "It is recorded by itself while you measure, and appears after a few seconds. You can also open a .rcspg file.":
        "Se graba solo mientras mides y aparece a los pocos segundos. También puedes abrir un archivo .rcspg.",
    "Time": "Tiempo",
    "Select everything": "Seleccionar todo",
    "Identify isotopes": "Identificar isótopos",
    "Opens the spectrum of the section in Analysis": "Abre el espectro del tramo en Análisis",
    "<b>Section:</b> {start} to {end}": "<b>Tramo:</b> de {start} a {end}",
    "To analyse a section, GammaNet stops reading the Radiacode, which keeps accumulating. Continue?":
        "Para analizar un tramo, GammaNet deja de leer el Radiacode, que sigue acumulando. ¿Continuar?",
    "Show the side bar": "Mostrar la barra lateral",
    "Hide the side bar": "Ocultar la barra lateral",
    "Restore defaults": "Restaurar valores",
    "Goes back to the default settings. Does not change the calibration or the language.":
        "Vuelve a los ajustes predeterminados. No cambia la calibración ni el idioma.",
    "Back": "Volver",
    "Measurement": "Medida",
    "Reading interval": "Intervalo de lectura",
    "Time between spectrum readings.": "Tiempo entre lecturas del espectro.",
    "Count rate": "Tasa de cuentas",
    "Unit of the rate in the side panel.": "Unidad de la tasa en el panel lateral.",
    "Per minute (CPM)": "Por minuto (CPM)",
    "Per second (CPS)": "Por segundo (CPS)",
    "Confirm before clearing": "Confirmar antes de limpiar",
    "Clearing also erases the spectrum accumulated in the Radiacode.":
        "Limpiar también borra el espectro acumulado en el Radiacode.",
    "Plot": "Gráfico",
    "Peak labels": "Etiquetas de los picos",
    "Isotope name and energy above each peak.": "Nombre del isótopo y energía sobre cada pico.",
    "Reference lines": "Líneas de referencia",
    "Vertical line at the theoretical energy of each identified peak.":
        "Línea vertical en la energía teórica de cada pico identificado.",
    "Area of the peaks": "Área de los picos",
    "Colours the counts added up in the net area of each peak.":
        "Colorea las cuentas que se suman en el área neta de cada pico.",
    "Grid": "Cuadrícula",
    "Remember the view": "Recordar la vista",
    "When the app opens, restores the smoothing, the log scale and the boost.":
        "Al abrir la app, recupera el suavizado, la escala log y el realce.",
    "Peak detection": "Detección de picos",
    "Minimum significance": "Significancia mínima",
    "Higher: fewer false positives, but weak peaks are missed. Does not affect the neural network.":
        "Más alta: menos falsos positivos, pero se pierden picos débiles. No afecta a la red neuronal.",
    "● Disconnected": "● Desconectado",
    "● Stopped": "● Detenido",
    "● Simulation (Cs-137 + K-40)": "● Simulación (Cs-137 + K-40)",
    "● Connecting over USB…": "● Conectando por USB...",
    "● Connected over USB": "● Conectado por USB",
    "Counts per second": "Cuentas por segundo",
    "Counts per minute": "Cuentas por minuto",
    "Energy calibration": "Calibración de energía",
    "There is no spectrum to calibrate.": "No hay ningún espectro cargado para calibrar.",
    "Choose the source that you are measuring:": "Elige la fuente que estás midiendo:",
    "Line (keV)": "Línea (keV)",
    "not found": "no encontrada",
    "No line above 500 keV is clear enough. Measure for longer or nearer.":
        "Ninguna línea por encima de 500 keV se ve con claridad. Mide durante más tiempo o más cerca.",
    "Mean error of these lines: {before} % before, {after} % after.":
        "Error medio de estas líneas: {before} % antes, {after} % después.",
    "These peaks do not fit well with the source chosen: check it before applying it.":
        "Estos picos no encajan bien con la fuente elegida: compruébala antes de aplicarla.",
    "With so few lines, all the energies are corrected by the same factor. Those far from the lines may get worse.":
        "Con tan pocas líneas, todas las energías se corrigen con el mismo factor. Las que estén lejos de esas líneas "
        "pueden empeorar.",
    "Above the last line it may get worse. Th-232 reaches 2614.5 keV.":
        "Por encima de la última línea puede empeorar. El Th-232 llega hasta 2614.5 keV.",
    "Isotope": "Isótopo",
    "Before": "Antes",
    "After": "Después",
    "Apply and save": "Aplicar y guardar",
    "Cancel": "Cancelar",
    "Warning": "Aviso",
    "Calibration restored": "Calibración restaurada",
    "calibration.json has been deleted. The original calibration of the device is in use again.":
        "Se ha eliminado calibration.json. Se vuelve a usar la calibración original del dispositivo.",
    "Connect USB": "Conectar USB",
    "Simulation": "Simulación",
    "Stop": "Detener",
    "Clear": "Limpiar",
    "Measure background…": "Medir fondo…",
    "Measures the background for the time you choose and saves it for this Radiacode":
        "Mide el fondo durante el tiempo que elijas y lo guarda para este Radiacode",
    "Finish now": "Terminar ahora",
    "Remove": "Quitar",
    "Stops using this background and deletes the saved one": "Deja de usar este fondo y borra el guardado",
    "Use current": "Fijar actual",
    "Uses the spectrum being measured as the background": "Usa el espectro que se está midiendo como fondo",
    "Load file": "Cargar archivo",
    "Load a background spectrum from a Radiacode file (.xml, .csv, .rcspg or .zip)":
        "Cargar un espectro de fondo desde un archivo de Radiacode (.xml, .csv, .rcspg o .zip)",
    "Subtract": "Restar",
    "Show": "Mostrar",
    "Auto scale": "Auto-escala",
    "Computes the scale factor (t_sample / t_background) from spec.duration of the Radiacode":
        "Calcula automáticamente el factor de escala (t_muestra / t_fondo) usando spec.duration del Radiacode",
    "Scale factor of the background (t_sample / t_background)": "Factor de escala del fondo (t_muestra / t_fondo)",
    "Log scale": "Escala log",
    "Boost": "Realce",
    "Visual only, in log mode: multiplies by energy to highlight weak and high-energy peaks (K-40, Bi-214, Tl-208)":
        "Solo visual en modo Log: multiplica por energía para resaltar picos débiles y de alta energía (K-40, Bi-214, Tl-208)",
    "Save…": "Guardar…",
    "Saves the spectrum as a Radiacode .xml, which keeps everything, or as .n42, .spe or .csv for other programs":
        "Guarda el espectro como .xml de Radiacode, que lo conserva todo, o como .n42, .spe o .csv para otros programas",
    "Shows or hides the name and the energy above each peak": "Muestra u oculta el nombre y la energía encima de cada pico",
    "Labels": "Etiquetas",
    "Peaks of {name}": "Picos de {name}",
    "No peaks of {name}": "Sin picos de {name}",
    "Expected, but not detected": "Esperado, pero no detectado",
    "Compare": "Comparar",
    "Compare…": "Comparar…",
    "Stop comparing": "Quitar comparación",
    "Draws another saved spectrum over this one, scaled to the same measurement time":
        "Dibuja otro espectro guardado encima de este, escalado al mismo tiempo de medida",
    "Open or measure a spectrum first.": "Primero abre o mide un espectro.",
    "Spectrum to compare with": "Espectro con el que comparar",
    "The calibration of this spectrum does not fit in this type of file. Save it as .csv.":
        "La calibración de este espectro no cabe en este tipo de archivo. Guárdalo como .csv.",
    "Calibration": "Calibración",
    "Calibrate with a source…": "Calibrar con una fuente…",
    "Corrects the energies with the lines of the source being measured: Th-232, Ra-226, K-40, Cs-137, Co-60, Eu-152 or Na-22":
        "Corrige las energías con las líneas de la fuente que se está midiendo: Th-232, Ra-226, K-40, Cs-137, Co-60, "
        "Eu-152 o Na-22",
    "Restore original calibration": "Restaurar calibración original",
    "Deletes calibration.json and goes back to the original calibration of the Radiacode":
        "Elimina calibration.json y vuelve a la calibración original del Radiacode",
    "Recentre": "Centrar",
    "Resets the zoom and centres the spectrum in the view": "Restablece el zoom y centra el espectro en la vista",
    "Smoothing": "Suavizado",
    "x1: original histogram | x2–x5: increasingly smoothed line":
        "x1: histograma original | x2–x5: línea suavizada progresiva",
    "Background": "Fondo",
    "Energy (keV)": "Energía (keV)",
    "Counts": "Cuentas",
    "Gamma spectrum": "Espectro gamma",
    "No spectrum yet": "Todavía no hay ningún espectro",
    "Connect the Radiacode over USB, open a saved spectrum or start a simulation.":
        "Conecta el Radiacode por USB, abre un espectro guardado o inicia una simulación.",
    "Estimated dose": "Dosis estimada",
    "Total counts": "Cuentas totales",
    "Measurement time": "Tiempo de medida",
    "Source or chain (neural network)": "Fuente o cadena (red neuronal)",
    "Source or chain (neural network not loaded)": "Fuente o cadena (red neuronal no cargada)",
    "Source": "Fuente",
    "Probability": "Probabilidad",
    "Evidence": "Evidencia",
    "ΔE": "ΔE",
    "keV": "keV",
    "Height": "Altura",
    "Net area": "Área neta",
    "Counts of the peak above the line under it, with their statistical error (1 sigma).":
        "Cuentas del pico por encima de la línea de su base, con su error estadístico (1 sigma).",
    "The peak does not stand out enough to measure its area.": "El pico no destaca lo suficiente para medir su área.",
    "Confidence": "Confianza",
    "Lines": "Líneas",
    "Evidence per isotope": "Evidencia por isótopo",
    "Detected peaks": "Picos detectados",
    "Spectrum": "Espectro",
    "Identified peak": "Pico identificado",
    "Unidentified": "Sin identificar",
    "Erase the spectrum? The one accumulated in the Radiacode is erased too.":
        "¿Borrar el espectro? También se borra el acumulado en el Radiacode.",
    "There is no spectrum yet to use as the background.":
        "Todavía no hay datos de espectro para fijar como fondo.",
    "Load background spectrum": "Cargar espectro de fondo",
    "Error loading the background": "Error al cargar fondo",
    "Background from another device": "Fondo de otro equipo",
    "This background was measured with another Radiacode. It will be used now, but not saved. It is best to measure the background with the connected device.":
        "Este fondo se midió con otro Radiacode. Se usará ahora, pero no se guardará. Lo mejor es medir el fondo con el equipo conectado.",
    "Background loaded": "Fondo cargado",
    "The file does not say how long the measurement took. Set the x factor by hand: sample time divided by background time.":
        "El archivo no indica cuánto duró la medida. Ajusta el factor x a mano: tiempo de la muestra dividido entre tiempo del fondo.",
    "Remove background": "Quitar fondo",
    "Remove this background and delete the one saved for this Radiacode?":
        "¿Quitar este fondo y borrar el guardado para este Radiacode?",
    "Measure background": "Medir fondo",
    "Connect the Radiacode over USB first.": "Conecta primero el Radiacode por USB.",
    "1. Leave the Radiacode in the place where you measure samples.<br>2. Move any source at least 2 metres away.<br>3. Choose the time. Several hours are recommended: the longer, the less noise.<br><br><b>Starting erases the spectrum accumulated in the Radiacode.</b>":
        "1. Deja el Radiacode en el sitio donde mides las muestras.<br>2. Aleja cualquier fuente a 2 metros o más.<br>3. Elige el tiempo. Se recomiendan varias horas: cuanto más largo, menos ruido.<br><br><b>Al empezar se borra el espectro acumulado en el Radiacode.</b>",
    " hours": " horas",
    "Erase and start": "Borrar y empezar",
    "<br><b>Background ready.</b> Press Clear before measuring a sample.":
        "<br><b>Fondo listo.</b> Pulsa Limpiar antes de medir una muestra.",
    "<br>Background measurement interrupted. The Radiacode keeps accumulating: if you do not clear it or bring sources near, you can press <b>Use current</b> later.":
        "<br>Medida del fondo interrumpida. El Radiacode sigue acumulando: si no lo limpias ni acercas fuentes, puedes usar <b>Fijar actual</b> más tarde.",
    "<b>No background.</b> Measure your own for a few hours, in the place where you use the Radiacode and with any source at least 2 metres away.":
        "<b>Sin fondo.</b> Mide el tuyo durante unas horas, en el sitio donde usas el Radiacode y con las fuentes a 2 metros o más.",
    "unknown date": "fecha desconocida",
    "unknown duration": "duración desconocida",
    "saved for this device": "guardado para este equipo",
    "this session only": "solo para esta sesión",
    "<b>Active background:</b> ": "<b>Fondo activo:</b> ",
    "The calibration of the Radiacode has changed since then: it is best to measure it again.":
        "La calibración del Radiacode ha cambiado desde entonces: conviene repetirlo.",
    "There is no spectrum to save.": "No hay ningún espectro para guardar.",
    "Save spectrum": "Guardar espectro",
    "Radiacode spectrum": "Espectro de Radiacode",
    "Table": "Tabla",
    "Error saving the spectrum": "Error al guardar el espectro",
    "channel": "canal",
    "energy_keV": "energia_keV",
    "counts": "cuentas",
    "Error exporting": "Error al exportar",
    "Error": "Error",
    "peak": "pico",
    "Unknown": "Desconocido",
    "Compton edge": "Borde Compton",
    "Backscatter": "Retrodispersión",
    "X-ray escape": "Escape de rayos X",
    "{element} X-rays": "Rayos X de {element}",
    "Sum peak": "Pico suma",
    "A photon of the {line} keV line can hit an electron of the crystal, give it part of its energy and escape. The most that it can leave is {expected} keV, when it turns straight back: there the counts drop, and just below there is a hump. Every strong line has one. It is not another isotope.":
        "Un fotón de la línea de {line} keV puede chocar con un electrón del cristal, darle parte de su energía y escapar. Lo máximo que puede dejar son {expected} keV, cuando rebota justo hacia atrás: ahí caen las cuentas, y un poco antes queda una joroba. Todas las líneas intensas la tienen. No es otro isótopo.",
    "Photons of the {line} keV line that go past the detector, hit the table, the walls or the sample itself, and turn back into the crystal with less energy: about {expected} keV. The peak is wide because they do not all turn by the same angle, and it grows with more material around. It is not another isotope, although U-235 and Ra-226 have a line at 186 keV.":
        "Fotones de la línea de {line} keV que pasan de largo, chocan con la mesa, las paredes o la propia muestra y vuelven al cristal con menos energía: unos {expected} keV. El pico es ancho porque no todos rebotan con el mismo ángulo, y crece cuanto más material hay alrededor. No es otro isótopo, aunque el U-235 y el Ra-226 tienen una línea a 186 keV.",
    "When the crystal absorbs a photon of the {line} keV line, one of its atoms ({element}) gives an X-ray. If it is near the surface, the X-ray gets out and takes its energy with it, about {lost} keV, so the count appears at {expected} keV instead of {line}. It is only seen with lines of low energy, which are absorbed near the surface. It is not another isotope.":
        "Cuando el cristal absorbe un fotón de la línea de {line} keV, uno de sus átomos ({element}) emite un rayo X. Si está cerca de la superficie, el rayo X se escapa y se lleva su energía, unos {lost} keV, así que la cuenta aparece a {expected} keV en vez de a {line}. Solo se ve con líneas de poca energía, que se absorben cerca de la superficie. No es otro isótopo.",
    "X-rays of tungsten, at 59 and 67 keV. They are usual in thoriated welding rods: the radiation of the thorium knocks electrons out of the tungsten atoms, which give these X-rays when they fill the gap. In a sample of thorium without tungsten, this peak has another origin.":
        "Rayos X del wolframio, a 59 y 67 keV. Son habituales en las varillas de soldar con torio: la radiación del torio arranca electrones de los átomos de wolframio, que emiten estos rayos X al rellenar el hueco. En una muestra de torio sin wolframio, este pico tiene otro origen.",
    "X-rays of {element}, at about {expected} keV. They come from the source itself: its nucleus becomes one of {element}, which often loses an inner electron and gives an X-ray when the gap is filled. They are easily absorbed, so they are only seen with little material between the source and the detector.":
        "Rayos X de {element}, a unos {expected} keV. Vienen de la propia fuente: su núcleo se convierte en uno de {element}, que a menudo pierde un electrón interno y emite un rayo X al rellenarse el hueco. Se absorben con facilidad, así que solo se ven con poco material entre la fuente y el detector.",
    "One decay of this source gives several photons at once. When they reach the crystal together, the detector takes them for a single one with all their energy: {lines} = {expected} keV. It grows quickly as the source gets closer, and almost disappears a few centimetres away. It is not another isotope.":
        "Una desintegración de esta fuente emite varios fotones a la vez. Cuando llegan juntos al cristal, el detector los toma por uno solo con toda su energía: {lines} = {expected} keV. Crece deprisa al acercar la fuente y casi desaparece a unos centímetros. No es otro isótopo.",
    "A positron and an electron annihilate and give two photons of 511 keV. The positrons come from sources such as Na-22 or F-18, or from photons of more than 1022 keV that turn into a pair in the material around the detector.":
        "Un positrón y un electrón se aniquilan y dan dos fotones de 511 keV. Los positrones vienen de fuentes como el Na-22 o el F-18, o de fotones de más de 1022 keV que se convierten en un par en el material que rodea al detector.",
    "X-rays of lead, at 75 and 85 keV. Lead gives them when other radiation hits it, as in a shield, and so do the natural sources that contain it. They do not tell which isotope is there.":
        "Rayos X del plomo, a 75 y 85 keV. El plomo los emite cuando le llega otra radiación, como en un blindaje, y también los dan las fuentes naturales que lo contienen. No dicen qué isótopo hay.",
    "A photon of the {line} keV line can turn into an electron and a positron inside the crystal. The positron gives two photons of 511 keV, and if one of them escapes the count appears 511 keV lower, at {expected} keV.":
        "Un fotón de la línea de {line} keV puede convertirse en un electrón y un positrón dentro del cristal. El positrón da dos fotones de 511 keV, y si uno de ellos se escapa la cuenta aparece 511 keV más abajo, a {expected} keV.",
    "USB connection error: {e}": "Error de conexión USB: {e}",
    "USB driver": "Controlador USB",
    "Windows found the Radiacode, but GammaNet cannot open it: it needs the WinUSB driver.\n\nInstall it now? GammaNet installs it as Zadig does, and Windows will ask for administrator permission. The driver changes for every program on this computer: the official Radiacode app may stop seeing it over USB (Bluetooth keeps working) until you roll the driver back in Device Manager.":
        "Windows ve el Radiacode, pero GammaNet no puede abrirlo: necesita el controlador WinUSB.\n\n¿Instalarlo "
        "ahora? GammaNet lo instala igual que Zadig, y Windows pedirá permiso de administrador. El controlador "
        "cambia para todos los programas de este ordenador: puede que la app oficial de Radiacode deje de verlo "
        "por USB (por Bluetooth sigue funcionando) hasta que vuelvas al controlador anterior desde el "
        "Administrador de dispositivos.",
    "● Installing the USB driver…": "● Instalando el controlador USB…",
    "The driver could not be installed (error {code}). What happened is in {log}.":
        "No se pudo instalar el controlador (error {code}). Lo que pasó está en {log}.",
    "No Radiacode was found over USB. Check that it is switched on and connected with a data cable, then press \"Connect USB\" again.":
        "No se encontró ningún Radiacode por USB. Comprueba que está encendido y conectado con un cable de datos, y "
        "pulsa \"Conectar USB\" de nuevo.",
    "Windows found the Radiacode, but GammaNet cannot open it: it needs the WinUSB driver, which you install once with Zadig (https://zadig.akeo.ie).\n\n"
    "1. Connect the Radiacode and open Zadig.\n"
    "2. In \"Options\", tick \"List All Devices\".\n"
    "3. Choose your RadiaCode in the list (USB ID 0483 F123).\n"
    "4. Choose \"WinUSB\" as the driver and press \"Replace Driver\" or \"Install Driver\".\n"
    "5. Unplug the Radiacode, plug it in again and press \"Connect USB\".\n\n"
    "Details: {e}":
        "Windows ve el Radiacode, pero GammaNet no puede abrirlo: necesita el controlador WinUSB, que se instala "
        "una sola vez con Zadig (https://zadig.akeo.ie).\n\n"
        "1. Conecta el Radiacode y abre Zadig.\n"
        "2. En \"Options\", marca \"List All Devices\".\n"
        "3. Elige tu RadiaCode en la lista (USB ID 0483 F123).\n"
        "4. Elige \"WinUSB\" como controlador y pulsa \"Replace Driver\" o \"Install Driver\".\n"
        "5. Desconecta el Radiacode, vuelve a conectarlo y pulsa \"Conectar USB\".\n\n"
        "Detalles: {e}",
    "The USB library (libusb) could not be loaded. Extract the whole .zip again and keep GammaNet.exe next to its \"_internal\" folder.":
        "No se pudo cargar la biblioteca USB (libusb). Vuelve a extraer todo el .zip y deja GammaNet.exe junto a "
        "su carpeta \"_internal\".",
    "The Radiacode is in use by another program. Close it (for example the official Radiacode app) and press \"Connect USB\" again.\n\nDetails: {e}":
        "Otro programa está usando el Radiacode. Ciérralo (por ejemplo, la app oficial de Radiacode) y pulsa "
        "\"Conectar USB\" de nuevo.\n\nDetalles: {e}",
    "● Connection lost. Reconnecting…": "● Conexión perdida. Reconectando…",
    "Another Radiacode is connected.": "Hay otro Radiacode conectado.",
    "The connection with the Radiacode was lost and did not come back in {n} minutes.\n\n{e}":
        "Se perdió la conexión con el Radiacode y no ha vuelto en {n} minutos.\n\n{e}",
    "The connection came back, but the Radiacode has started a new spectrum. What was measured before is still on screen. Save it before you connect again.":
        "La conexión ha vuelto, pero el Radiacode ha empezado un espectro nuevo. Lo que se había medido sigue en pantalla. Guárdalo antes de volver a conectar.",
    "Could not save settings.json: {e}": "No se pudo guardar settings.json: {e}",
    "Could not delete calibration.json: {e}": "No se pudo eliminar calibration.json: {e}",
    "Could not save calibration.json: {e}": "No se pudo guardar calibration.json: {e}",
    "The background will be used now, but it could not be saved: {e}":
        "El fondo se usará ahora, pero no se pudo guardar: {e}",
    "Could not delete the saved background: {e}": "No se pudo borrar el fondo guardado: {e}",
    "At least {n} minutes are needed for the background to be useful.":
        "Hacen falta al menos {n} minutos para que el fondo sirva.",
    "<b>Measuring the background:</b> {done} of {target}. Keep all sources away.":
        "<b>Midiendo el fondo:</b> {done} de {target}. No acerques ninguna fuente.",
    "measured on {date:%Y-%m-%d}": "medido el {date:%d/%m/%Y}",
    "duration {time}": "duración {time}",
    "{n} counts": "{n} cuentas",
    "It is more than {n} days old: it is best to measure it again.": "Tiene más de {n} días: conviene repetirlo.",
    "General": "General",
    "Language": "Idioma",
    "English": "English",
    "Español": "Español",
    "Help": "Ayuda",
    "About GammaNet": "Acerca de GammaNet",
    "☕ Support GammaNet": "☕ Apoyar GammaNet",
    "Could not open the browser. The page is:\n{url}": "No se pudo abrir el navegador. La página es:\n{url}",
    "Version {v}": "Versión {v}",
    "Isotope identification from gamma spectra.": "Identificación de isótopos a partir de espectros gamma.",
    "© 2026 {author}. Free for noncommercial use under the PolyForm Strict License 1.0.0.":
        "© 2026 {author}. Gratis para uso no comercial con la licencia PolyForm Strict 1.0.0.",
    "Unofficial project, not affiliated with or endorsed by Radiacode. It complements the official apps and does not replace them. “Radiacode” is a trademark of its owner.":
        "Proyecto no oficial, sin relación con Radiacode ni respaldado por Radiacode. "
        "Complementa a las apps oficiales y no las sustituye. "
        "«Radiacode» es una marca de su propietario.",
    "Close": "Cerrar",
    "Send feedback": "Enviar sugerencias",
    "Share a spectrum…": "Compartir espectro…",
    "Share a spectrum": "Compartir un espectro",
    "There is no spectrum to share.": "No hay ningún espectro para compartir.",
    "This spectrum is simulated. Only real measurements are useful.":
        "Este espectro es simulado. Solo sirven las medidas reales.",
    "GammaNet will save a file and open a form in the browser. You attach the file there and say what you measured. Nothing is sent until you submit the form.\n\nThe file has the spectrum, the calibration, the measurement time, the detector model and your background if you have one. It does not have the serial number or the date.":
        "GammaNet guardará un archivo y abrirá un formulario en el navegador. Allí adjuntas el archivo y dices qué "
        "has medido. No se envía nada hasta que envíes el formulario.\n\n"
        "El archivo lleva el espectro, la calibración, el tiempo de medida, el modelo del detector y tu fondo si lo tienes. "
        "No lleva el número de serie ni la fecha.",
    "Save and open the form": "Guardar y abrir el formulario",
    "Regions": "Regiones",
    "Residuals (σ)": "Residuos (σ)",
    "Centroid": "Centroide",
    "Centroid (keV)": "Centroide (keV)",
    "FWHM": "FWHM",
    "cps": "cps",
    "Line": "Línea",
    "Width (FWHM)": "Anchura (FWHM)",
    "Resolution": "Resolución",
    "Net rate": "Tasa neta",
    "Detection limit": "Límite de detección",
    "Quality of the fit (χ²/ν)": "Calidad del ajuste (χ²/ν)",
    "Energy of the centroid of the photopeak, with the calibration in use.": "Energía del centroide del fotopico, con la calibración en uso.",
    "Width of the peak at half its height.": "Anchura del pico a la mitad de su altura.",
    "Width divided by the energy. The smaller, the better the detector separates peaks.":
        "Anchura dividida entre la energía. Cuanto menor, mejor separa los picos el detector.",
    "Counts of the peak above the continuum, which is the dashed line.":
        "Cuentas del pico por encima del continuo, que es la línea discontinua.",
    "Net area divided by the measurement time.": "Área neta dividida entre el tiempo de medida.",
    "Smallest area that would be detected here 95% of the times (Currie).":
        "Área más pequeña que se detectaría aquí el 95 % de las veces (Currie).",
    "Around 1 in a good fit. Well above, the peak has another shape or there are more peaks, and the errors are larger than those shown.":
        "Alrededor de 1 en un buen ajuste. Muy por encima, el pico tiene otra forma o hay más picos, y los errores son mayores que los que se muestran.",
    "Peaks of the regions": "Picos de las regiones",
    "Automatic peak search": "Búsqueda automática de picos",
    "One region for each detected peak, instead of yours":
        "Una región por cada pico detectado, en lugar de las tuyas",
    "It cannot be fitted": "No se puede ajustar",
    "Not detected": "No detectado",
    "Unreliable fit": "Ajuste no fiable",
    "The fit cannot separate the peak from the continuum under it, so it cannot tell whether there is a peak or give its area. Try with another region.":
        "El ajuste no puede separar el pico del continuo que tiene debajo, así que no puede decir si hay un pico ni dar su área. Prueba con otra región.",
    "Background not subtracted": "Fondo sin restar",
    "Background subtracted in the areas": "Fondo restado en las áreas",
    "Fit of photopeak {n}": "Ajuste del fotopico {n}",
    "Photopeak fit": "Ajuste del fotopico",
    "Unknown line": "Línea desconocida",
    "(set)": "(fijado)",
    "poor": "deficiente",
    "Add region": "Añadir región",
    "Click on the spectrum, at the energy that you want to measure.":
        "Pulsa en el espectro, en la energía que quieras medir.",
    "Drag the edges of the orange region to change it.":
        "Arrastra los bordes de la región naranja para cambiarla.",
    "Measuring the background": "Midiendo el fondo",
    "Save the regions": "Guardar las regiones",
    "There are no fitted peaks to save.": "No hay picos ajustados que guardar.",
    "Composition": "Composición",
    "Counts per keV": "Cuentas por keV",
    "Dots: measured spectrum. Black line: sum of the components.": "Puntos: espectro medido. Línea negra: suma de los componentes.",
    "Dots: measured spectrum. White line: sum of the components.": "Puntos: espectro medido. Línea blanca: suma de los componentes.",
    "Contribution of each component": "Contribución de cada componente",
    "Component": "Componente",
    "Add radionuclide": "Añadir radionucleido",
    "Identified ones": "Los identificados",
    "Only the sources that the neural network has identified": "Solo los radionucleidos que ha identificado la red neuronal",
    "Counts explained": "Cuentas explicadas",
    "Fraction of the counts that the model reproduces at their energy.": "Fracción de las cuentas que el modelo reproduce en su energía.",
    "Fitted to the whole spectrum.": "Ajustada con el espectro completo.",
    "Fractions of the counts above 45 keV. They are not activities.": "Fracciones de las cuentas por encima de 45 keV. No son actividades.",
    "To know what the sample adds, measure your background or load it from a file, in Analysis.": "Para saber qué añade la muestra, mide tu fondo o cárgalo de un archivo, en Análisis.",
    "The composition appears when there are some more.": "La composición aparece cuando haya algunas más.",
    "{energy} keV ({percent}%)": "{energy} keV ({percent}%)",
    "No significant residuals.": "Sin residuos significativos.",
    "Save the composition": "Guardar la composición",
    "There is no composition to save.": "No hay ninguna composición que guardar.",
    "Activity": "Actividad",
    "Per kg": "Por kg",
    "Calibrated with: {sources}.": "Calibrada con: {sources}.",
    "Certificate": "Certificado",
    "Calibrate a geometry…": "Calibrar una geometría…",
    "Calibrate a geometry": "Calibrar una geometría",
    "Calibrate…": "Calibrar…",
    "Reference source": "Fuente de referencia",
    "The time of the measurement is missing": "Falta el tiempo de medida",
    "This file does not say how long it was measured.": "Este archivo no dice cuánto tiempo se midió.",
    "g of potassium chloride (KCl)": "g de cloruro de potasio (KCl)",
    "g of potassium": "g de potasio",
    "None of its lines is clear enough. Measure for longer or nearer.": "Ninguna de sus líneas se ve con claridad. Mide más tiempo o más cerca.",
    "Calibrate the efficiency with a reference source": "Calibra la eficiencia con una fuente de referencia",
    "The becquerels depend on the distance and on the container, so they have to be compared with something known. Potassium chloride is enough: it has 16.6 Bq of K-40 per gram. Measure it, and calibrate with its spectrum.": "Los becquerelios dependen de la distancia y del recipiente, así que hay que compararlos con algo conocido. Basta con cloruro de potasio: tiene 16,6 Bq de K-40 por gramo. Mídelo y calibra con su espectro.",
    "That geometry already exists: this source is added to it, or takes the place of the one that it had.": "Esa geometría ya existe: esta fuente se añade a ella, o sustituye a la que tenía del mismo tipo.",
    "It is of another detector: give this one another name.": "Es de otro detector: pon otro nombre a esta.",
    "Its uncertainty": "Su incertidumbre",
    "Amount": "Cantidad",
    "Geometry": "Geometría",
    "There are no activities to save.": "No hay actividades que guardar.",
    "Save the activities": "Guardar las actividades",
    "The spectrum on screen has to be that of a source of known activity. Then measure your samples in the same place, in the same container and filled to the same height.": "El espectro en pantalla tiene que ser el de una fuente de actividad conocida. Después, mide tus muestras en el mismo sitio, en el mismo recipiente y lleno hasta la misma altura.",
    "For example: 100 ml jar, touching the detector": "Por ejemplo: bote de 100 ml, tocando el detector",
    "It is the activity on this date:": "Es la actividad en esta fecha:",
    "Net cps": "Cps netas",
    "Efficiency": "Eficiencia",
    "Efficiency (%)": "Eficiencia (%)",
    "Save the geometry": "Guardar la geometría",
    "Write how much there is.": "Escribe cuánta hay.",
    "So many counts are not possible with that activity. Check the source, the amount and the unit.": "Con esa actividad no puede haber tantas cuentas. Revisa la fuente, la cantidad y la unidad.",
    "{activity} when it was measured.": "{activity} cuando se midió.",
    "The activity is that of the first isotope of the series, with all the others in equilibrium with it.": "La actividad es la del primer isótopo de la serie, con todos los demás en equilibrio con él.",
    "Dots: measured with your reference sources. Line and band: efficiency at the other energies, and its error.": "Puntos: medidos con tus fuentes de referencia. Línea y banda: eficiencia en las demás energías, y su error.",
    "Lines used": "Líneas usadas",
    "With the reference source whose spectrum is on screen: a new geometry or another point of this one": "Con la fuente de referencia cuyo espectro está en pantalla: una geometría nueva u otro punto de esta",
    "Delete…": "Borrar…",
    "Delete the geometry": "Borrar la geometría",
    "Delete the geometry «{name}»? Its calibration cannot be recovered.": "¿Borrar la geometría «{name}»? Su calibración no se puede recuperar.",
    "Activity of the sample": "Actividad de la muestra",
    "Mass of the sample": "Masa de la muestra",
    "not weighed": "sin pesar",
    "The error is one standard deviation. It is only true for samples measured like the reference source. In a series, all its isotopes are taken as being in equilibrium. It is an estimate, not the result of a certified laboratory.": "El error es de una desviación estándar. Solo vale para muestras medidas con la misma geometría que la fuente de referencia. En una serie, se supone que todos sus isótopos están en equilibrio. Es una estimación, no el resultado de un laboratorio certificado.",
    "This geometry was calibrated with another detector: the activities are not reliable.": "Esta geometría se calibró con otro detector: las actividades no son fiables.",
    "The lines of {sources} do not agree with each other. The sample may absorb more than the reference source, not be in equilibrium, or have something else.": "Las líneas de {sources} no coinciden entre sí. Puede que la muestra absorba más que la fuente de referencia, que no esté en equilibrio o que tenga algo más.",
    "Without a line to measure its activity: {sources}.": "Sin una línea con la que medir su actividad: {sources}.",
    "interference": "interferencia",
    "Interference: the lines of the other radionuclides overlap those of {sources}.": "Interferencia: las líneas de los demás radionucleidos solapan las de {sources}.",
    "In control: the last measurement is within 2σ of the mean.": "Bajo control: la última medida está a menos de 2σ de la media.",
    "Time to reach a detection limit of": "Tiempo para un límite de detección de",
    "how many Bq?": "¿cuántos Bq?",
    "For the source chosen in the table, with this same background, if yours was measured for at least that long.": "Para la fuente elegida en la tabla, con este mismo fondo y si el tuyo se midió al menos ese tiempo.",
    "Batch analysis": "Análisis por lotes",
    "The line of {source} at {energy} keV is not clear enough. Measure for longer or nearer.": "La línea de {source} a {energy} keV no se ve con claridad. Mide más tiempo o más cerca.",
    "Half-life: {time}.": "Periodo de semidesintegración: {time}.",
    "Excess: another radionuclide": "Exceso: otro radionucleido",
    "energy": "energía",
    "resolution": "resolución",
    "Absent": "Ausente",
    "Interference": "Con interferencia",
    "Detected": "Detectada",
    "Below the detection limit": "Bajo el límite de detección",
    "Something has changed: {which}. Check the place of the source, the temperature and the calibration.": "Algo ha cambiado: {which}. Revisa la posición de la fuente, la temperatura y la calibración.",
    "Used in medicine.": "Se usa en medicina.",
    "Natural.": "Natural.",
    "Measure the same source now and then, in the same place, and add each spectrum here. GammaNet follows its energy, its resolution and its counts, and tells you when something changes. Cs-137 is the usual one, but any with a clear peak will do.": "Mide la misma fuente de vez en cuando, en el mismo sitio, y añade aquí cada espectro. GammaNet sigue su energía, su resolución y sus cuentas, y te avisa cuando algo cambia. Lo habitual es usar Cs-137, pero vale cualquiera con un pico claro.",
    "{n} more measurements are needed to know what is normal.": "Hacen falta {n} medidas más para saber qué es lo normal.",
    "Gamma lines in the spectrum": "Líneas gamma en el espectro",
    "Choose a folder…": "Elegir una carpeta…",
    "Choose files…": "Elegir archivos…",
    "Empty the table": "Vaciar la tabla",
    "Click on a peak to find what it can be. The height of each line is its intensity.": "Haz clic en un pico para buscar qué puede ser. La altura de cada línea es su intensidad.",
    "There are no spectra to save.": "No hay espectros que guardar.",
    "{n} million years": "{n} millones de años",
    "The background of each spectrum is the one saved in its file or, if there is none, the stored one of its detector. The activity needs a geometry of that detector, chosen in Activity. Double-click opens a spectrum.": "El fondo de cada espectro es el guardado en su archivo o, si no hay, el que tienes guardado de su detector. La actividad necesita una geometría de ese detector, elegida en Actividad. Con doble clic se abre un espectro.",
    "There are no spectra in that folder.": "No hay espectros en esa carpeta.",
    "Line: mean of the measurements. Green up to 2 sigmas, yellow up to 3. The counts are corrected for the decay of the source.": "Línea: media de las medidas. Verde hasta 2 sigmas, amarillo hasta 3. Las cuentas llevan corregido el decaimiento de la fuente.",
    "They are from different detectors, so they cannot be added up.": "Son de detectores distintos, así que no se pueden sumar.",
    "Save the table": "Guardar la tabla",
    "Library": "Biblioteca",
    "One spectrum with the counts and the time of all: weak lines are seen better": "Un espectro con las cuentas y el tiempo de todos: las líneas débiles se ven mejor",
    "Batch analysis of spectra": "Análisis de espectros por lotes",
    "This spectrum was already added.": "Este espectro ya estaba añadido.",
    "One of them does not say how long it was measured, so they cannot be added up.": "Uno de ellos no dice cuánto tiempo se midió, así que no se pueden sumar.",
    "Choose several files, or a folder, and GammaNet identifies the sources of each one, with its peaks and its activity, in a single table.": "Elige varios archivos, o una carpeta, y GammaNet identifica las fuentes de cada uno, con sus picos y su actividad, en una sola tabla.",
    "Save the quality control": "Guardar el control de calidad",
    "Open": "Abrir",
    "Made by neutrons, and used in industry and in calibration sources.": "Se produce con neutrones, y se usa en la industria y en fuentes de calibración.",
    "Quality control": "Control de calidad",
    "Check source": "Fuente de control",
    "Made for industry, detectors and calibration.": "Se produce para la industria, detectores y calibración.",
    "Add up spectra": "Sumar espectros",
    "Add up the chosen ones": "Sumar los elegidos",
    "Remove the measurement of {date} from the quality control?": "¿Quitar la medida del {date} del control de calidad?",
    "There are no measurements to save.": "No hay medidas que guardar.",
    "{n} files could not be read": "{n} archivos no se pudieron leer",
    "Add the spectrum on screen": "Añadir el espectro en pantalla",
    "Nuclides": "Nucleidos",
    "Energy (keV) or radionuclide": "Energía (keV) o radionucleido",
    "{n} spectra": "{n} espectros",
    "{n} of the {total} detectable lines": "{n} de las {total} líneas detectables",
    "Sum of {n} spectra": "Suma de {n} espectros",
    "Slow drift: {which}. The last {n} are on the same side of the mean.": "Deriva lenta: {which}. Las últimas {n} están al mismo lado de la media.",
    "From nuclear fission: accidents, tests and reactors.": "De la fisión nuclear: accidentes, pruebas y reactores.",
    "Always measure the same source, in the same place and for about the same time. The energy also changes with the temperature: let the detector settle first.": "Mide siempre la misma fuente, en el mismo sitio y más o menos el mismo tiempo. La energía también cambia con la temperatura: deja antes que el detector se estabilice.",
    "GammaNet has not identified a source with a line to follow in this spectrum.": "GammaNet no ha identificado en este espectro ninguna fuente con una línea que seguir.",
    "It is not an isotope: many sources and shields give it.": "No es un isótopo: lo dan muchas fuentes y blindajes.",
    "Unknown detector": "Detector desconocido",
    "Stability of the detector": "Estabilidad del detector",
    "Decay after": "Decaimiento tras",
    "{percent}% is left": "queda el {percent}%",
    "It only has one line: another isotope with one nearby can be mistaken for it.": "Solo tiene una línea: se puede confundir con otro isótopo que tenga una cerca.",
    "The intensities are relative to the main line of each isotope. The expected counts come from the simulation of your detector, without a shield.": "Las intensidades son relativas a la línea principal de cada isótopo. Las cuentas esperadas salen de la simulación de tu detector, sin blindaje.",
    "A bit far from the usual: {which}. One in 20 is, by chance. Repeat it.": "Algo lejos de lo habitual: {which}. Una de cada 20 lo está por azar. Repítela.",
    "Of the series of {isotope}: with its parents, it lasts as long as they do.": "De la serie del {isotope}: junto a sus padres, dura tanto como ellos.",
    "Measurement number": "Número de medida",
    "Analysing {n} of {total}…": "Analizando {n} de {total}…",
    "No.": "N.º",
    "Date": "Fecha",
    "Energy": "Energía",
    "Resol.": "Resol.",
    "Cps": "Cps",
    "Intensity": "Intensidad",
    "Net counts": "Cuentas netas",
    "Expected": "Esperadas",
    "Over background": "Sobre el fondo",
    "Peaks (keV)": "Picos (keV)",
    "hours": "horas",
    "days": "días",
    "years": "años",
    "h": "h",
    "min": "min",
    "Resolution (%)": "Resolución (%)",
    "Include the composition, the activity and the lines of each isotope": "Incluir la composición, la actividad y las líneas de cada isótopo",
    "Lines (keV)": "Líneas (keV)",
    "Geometry: {name}.": "Geometría: {name}.",
    "Mass of the sample: {grams} g.": "Masa de la muestra: {grams} g.",
    "The error is one standard deviation. It is an estimate, not the result of a certified laboratory.":
        "El error es una desviación típica. Es una estimación, no el resultado de un laboratorio acreditado.",
    "The model explains {percent}% of the counts.": "El modelo explica el {percent} % de las cuentas.",
    "Excess over the model near {places}.": "Exceso sobre el modelo cerca de {places}.",
    "Gamma lines of the identified radionuclides": "Líneas gamma de los radionucleidos identificados",
    "Expected counts: from the simulated efficiency of the unshielded detector, normalised to the main line of each radionuclide.": "Cuentas esperadas: con la eficiencia simulada del detector sin blindaje, normalizadas a la línea principal de cada radionucleido.",
    "Shielding and dose": "Blindajes y dosis",
    "Lead": "Plomo", "Tungsten": "Wolframio", "Steel": "Acero", "Copper": "Cobre", "Aluminium": "Aluminio",
    "Concrete": "Hormigón", "Glass": "Vidrio", "Acrylic": "Metacrilato", "Water": "Agua",
    "Dose rate (µSv/h)": "Tasa de dosis (µSv/h)",
    "Attenuation by material": "Atenuación por material",
    "Material": "Material",
    "Half-value layer": "Capa hemirreductora",
    "Tenth-value layer": "Capa decimorreductora",
    "For the target": "Para el objetivo",
    "Areal density": "Densidad superficial",
    "Source and shield": "Fuente y blindaje",
    "Distance": "Distancia",
    "Thickness": "Espesor",
    "Target": "Objetivo",
    "Use the measured activity": "Usar la actividad medida",
    "Unshielded": "Sin blindaje",
    "Transmission": "Transmisión",
    "Relative to the natural background": "Relativa al fondo natural",
    "Time to reach 1 mSv": "Tiempo para alcanzar 1 mSv",
    "The shield does not fit: it is thicker than the distance.": "El blindaje no cabe: es más grueso que la distancia.",
    "It is the dose of the gamma and X-rays of a small source, H*(10), without the natural one. The shield is around the "
    "source. Betas are not counted: next to the skin, a bare source can give much more. 1 mSv is the yearly limit "
    "for the public. It is an estimate to learn and to compare, not to decide how to protect somebody.":
        "Es la dosis de los rayos gamma y X de una fuente pequeña, H*(10), sin contar la natural. El blindaje rodea la fuente. "
        "Las betas no se cuentan: junto a la piel, una fuente destapada puede dar mucha más. 1 mSv es el límite anual para el "
        "público. Es una estimación para aprender y comparar, no para decidir cómo proteger a alguien.",
    "{source} behind {material}": "{source} detrás de {material}",
    "{n} times": "{n} veces",
    "less than a twentieth": "menos de la vigésima parte",
    "more than a year": "más de un año",
    "Typical natural background": "Fondo natural típico",
    "none": "nada",
    "Analysis": "Análisis",
    "Spectrum and acquisition": "Espectro y adquisición",
    "Sample / background": "Muestra / fondo",
    "Count rate of the spectrum over that of your background.": "Tasa de cuentas del espectro entre la de tu fondo.",
    "χ²/ν": "χ²/ν",
    "Of the decomposition, by bin. Around 1 or less in a good fit: it includes the error of the simulated shapes.": "De la descomposición, por intervalo. En torno a 1 o menos en un buen ajuste: incluye el error de las formas simuladas.",
    "Spectral decomposition": "Descomposición espectral",
    "Quality of the acquisition": "Calidad de la adquisición",
    "Quantification": "Cuantificación",
    "Radionuclide": "Radionucleido",
    "Prob.": "Prob.",
    "Fraction": "Fracción",
    "Ambient dose equivalent rate, H*(10)": "Tasa de dosis equivalente ambiental, H*(10)",
    "The analysis starts when the background has been measured.": "El análisis empieza cuando termina la medida del fondo.",
    "Natural": "Natural",
    "Fission product": "Producto de fisión",
    "Activation product": "Producto de activación",
    "Medical use": "Uso médico",
    "Industrial or calibration source": "Fuente industrial o de calibración",
    "Background not available": "Fondo no disponible",
    "Without a background spectrum the natural contribution cannot be subtracted, and neither the decomposition nor the activity can be calculated.": "Sin un espectro de fondo no se puede restar la contribución natural, ni calcular la descomposición ni la actividad.",
    "Insufficient statistics": "Estadística insuficiente",
    "{n} more counts are needed for a reliable identification.": "Faltan {n} cuentas para una identificación fiable.",
    "Emitter not identified": "Emisor sin identificar",
    "Significant residuals": "Residuos significativos",
    "Excess over the model near {places}: there may be another radionuclide, or a matrix or shield unlike the simulated ones.": "Exceso sobre el modelo cerca de {places}: puede haber otro radionucleido, o una matriz o un blindaje distintos de los simulados.",
    "The model does not reproduce the shape of the spectrum: the matrix or the shield may be unlike the simulated ones.": "El modelo no reproduce la forma del espectro: la matriz o el blindaje pueden ser distintos de los simulados.",
    "Identification not conclusive": "Identificación no concluyente",
    "Without enough confirmation: {names}. Check its photopeaks or increase the live time.": "Sin confirmación suficiente: {names}. Comprueba sus fotopicos o aumenta el tiempo de medida.",
    "Compatible with the background": "Compatible con el fondo",
    "No significant excess over the background spectrum.": "Sin exceso significativo sobre el espectro de fondo.",
    "No radionuclide identified": "Ningún radionucleido identificado",
    "Acceptable fit": "Ajuste aceptable",
    "No significant residuals (> 4σ) between 45 and {last} keV. The statistics are enough for the identification.": "Sin residuos significativos (> 4σ) entre 45 y {last} keV. La estadística es suficiente para la identificación.",
    "Photopeak fits": "Ajuste de los fotopicos",
    "{name}: photopeaks observed": "{name}: fotopicos observados",
    "{n} of {total}": "{n} de {total}",
    "Net area at {energy} keV": "Área neta a {energy} keV",
    "Unassigned peaks": "Picos sin asignar",
    "not available": "no disponible",
    "scale factor {factor}": "factor de escala {factor}",
    "Resolution at 662 keV (FWHM)": "Resolución a 662 keV (FWHM)",
    "At {cm} cm, unshielded": "A {cm} cm, sin blindaje",
    "requires the activity": "requiere la actividad",
    "Relative to the natural background (0.1 µSv/h)": "Relativa al fondo natural (0,1 µSv/h)",
    "Detailed analysis": "Análisis detallado",
    "Isotope ratios": "Relaciones isotópicas",
    "Thorium: Th-228 / Ra-228": "Torio: Th-228 / Ra-228",
    "Purified uranium: U-235 / U-238": "Uranio purificado: U-235 / U-238",
    "more than {years} years": "más de {years} años",
    "less than {years} years": "menos de {years} años",
    "{first}–{last} years": "{first}–{last} años",
    "any": "cualquiera",
    "Years since the purification": "Años desde la purificación",
    "Th-228 / Ra-228": "Th-228 / Ra-228",
    "Other radionuclides": "Otros radionucleidos",
    "Poor fit": "Ajuste deficiente",
    "Activity ratio {pair}": "Relación de actividades {pair}",
    "Time since the last chemical purification (2σ)": "Tiempo desde la última purificación química (2σ)",
    "Not consistent": "No coherente",
    "Model age": "Edad según el modelo",
    "Not consistent with purified thorium": "No coherente con torio purificado",
    "After the purification, Ra-228 grows back with its half-life of 5.75 years, while Th-228 first decays and then follows it. Two ages can give the same ratio.": "Tras la purificación, el Ra-228 vuelve a crecer con su periodo de 5,75 años, mientras que el Th-228 primero decae y después lo sigue. Dos edades pueden dar la misma relación.",
    "No age gives this ratio: the thorium may come from a mineral, or have lost or gained radium.": "Ninguna edad da esta relación: el torio puede venir de un mineral, o haber perdido o ganado radio.",
    "It is assumed that the thorium was in equilibrium when it was purified, and that nothing has been added or taken away since.": "Se supone que el torio estaba en equilibrio cuando se purificó y que desde entonces no se ha añadido ni quitado nada.",
    "U-235 abundance (by mass)": "Abundancia de U-235 (en masa)",
    "Natural uranium": "Uranio natural",
    "Compatible with natural uranium": "Compatible con uranio natural",
    "Compatible with depleted uranium": "Compatible con uranio empobrecido",
    "Compatible with enriched uranium": "Compatible con uranio enriquecido",
    "At two standard deviations. It is not a certified assay: the self-absorption of the sample changes the result.": "A dos desviaciones típicas. No es un ensayo certificado: la autoabsorción de la muestra cambia el resultado.",
    "It is only valid for uranium without radium, whose 186 keV line overlaps the one of U-235.": "Solo es válido para uranio sin radio, cuya línea de 186 keV se solapa con la del U-235.",
    "The model does not reproduce the spectrum well, so the real error is larger than the one shown.": "El modelo no reproduce bien el espectro, así que el error real es mayor que el indicado.",
    "No thorium or purified uranium identified": "Sin torio ni uranio purificado identificados",
    "This page dates thorium from Th-228 / Ra-228 and estimates the enrichment of uranium without radium from U-235 / U-238.": "Esta página data el torio con la relación Th-228 / Ra-228 y estima el enriquecimiento del uranio sin radio con U-235 / U-238.",
    "The ratio is calculated when there are more counts above the background.": "La relación se calcula cuando hay más cuentas por encima del fondo.",
    "Corrected for true coincidence summing: up to {percent}%.": "Con corrección por suma en coincidencia: hasta el {percent}%.",
    "Switch to dark mode": "Cambiar al modo oscuro",
    "Switch to light mode": "Cambiar al modo claro",
    "Refined peaks": "Picos afinados",
    "Peaks found: {n}": "Picos encontrados: {n}",
    "Peaks of the network: {n}": "Picos de la red: {n}",
    "Score": "Nota",
    "Also in the fit": "También en el ajuste",
    "Only the network": "Solo la red",
    "Possible single peak": "Posible pico único",
    "Possible single peak: the identified sources have only one line there, and one peak explains the counts as well as two. A weak line hidden beside a known one can look the same.":
        "Posible pico único: las fuentes identificadas solo tienen una línea ahí, y un pico explica las cuentas igual de bien que dos. Una línea débil escondida junto a una conocida puede verse igual.",
    "In the background": "En el fondo",
    "The triangles at the top of the plot are the peaks of a second network, which can also see some that do not exist: be careful with those that only it sees. Its counts are approximate, and its score is not a measured probability.":
        "Los triángulos de arriba de la gráfica son los picos de una segunda red, que también puede ver algunos que no existen: desconfía de los que solo ve ella. Sus cuentas son aproximadas y su nota no es una probabilidad medida.",
    "Overlapped": "Solapado",
    "Save": "Guardar",
    "Too few counts": "Muy pocas cuentas",
    "Usual resolution of the model: {percent}% at 662 keV. Measure yours to separate closer peaks.": "Resolución habitual del modelo: {percent}% a 662 keV. Mide la tuya para separar picos más juntos.",
    "Resolution of your detector: {percent}% at 662 keV, measured with {sources} on {date}.": "Resolución de tu detector: {percent}% a 662 keV, medida con {sources} el {date}.",
    "The line is the measured spectrum. The shape under it is the same spectrum as a detector that separated peaks 5 times better would see it.": "La línea es el espectro medido. La figura de debajo es el mismo espectro como lo vería un detector que separase los picos 5 veces mejor.",
    "The errors are one sigma, and include what is not known of the resolution, but not the calibration of the energies. The peaks marked as overlapped share their counts with a neighbour.": "Los errores son de una sigma e incluyen lo que no se sabe de la resolución, pero no la calibración de las energías. Los picos marcados como solapados reparten sus cuentas con un vecino.",
    "With many counts, a hump of scattered photons can still look like a weak peak: do not identify anything by a single one that has no known line.": "Con muchas cuentas, una joroba de fotones dispersados aún puede parecer un pico débil: no identifiques nada por uno solo que no tenga una línea conocida.",
    "Measure the resolution…": "Medir la resolución…",
    "The peaks are refined when the spectrum has more counts.": "Los picos se afinan cuando el espectro tiene más cuentas.",
    "Resolution of the detector": "Resolución del detector",
    "Choose the source of the spectrum on screen. There should be no other one in it, except the background:": "Elige la fuente del espectro en pantalla. No debería haber ninguna otra, salvo el fondo:",
    "The peaks of this source are not clear enough. Measure for longer or nearer.": "Los picos de esta fuente no son lo bastante claros. Mide más tiempo o más cerca.",
    "{percent} ± {error}% at 662 keV": "{percent} ± {error}% a 662 keV",
    "It is far from the usual one of the model, {percent}%: check that the source is the right one.": "Está lejos de la habitual del modelo, {percent}%: comprueba que la fuente sea la correcta.",
    "The usual one of the model is {percent}%. It is saved for this detector only.": "La habitual del modelo es {percent}%. Se guarda solo para este detector.",
    "Save the refined peaks": "Guardar los picos afinados",
    "There are no refined peaks to save.": "No hay picos afinados que guardar.",
    "It needs a spectrum with the serial number of the detector: one measured now, or a .xml of a Radiacode.": "Hace falta un espectro con el número de serie del detector: uno medido ahora o un .xml de un Radiacode.",
    "PDF report…": "Informe PDF…",
    "PDF report": "Informe PDF",
    "There is no spectrum for the report.": "No hay ningún espectro para el informe.",
    "Wait until the background has been measured.": "Espera a que se termine de medir el fondo.",
    "Not subtracted": "No restado",
    "Subtracted": "Restado",
    "Measured": "Medido",
    "Detector": "Detector",
    "Mean count rate": "Tasa media",
    "Of the file": "La del archivo",
    "Of the Radiacode": "La del Radiacode",
    "With a source, in GammaNet": "Con una fuente, en GammaNet",
    "Page {n} of {total}": "Página {n} de {total}",
    "Gamma spectrometry report": "Informe de espectrometría gamma",
    "Result": "Resultado",
    "Serial number": "Número de serie",
    "Counts per channel, logarithmic scale. Energy in keV.": "Cuentas por canal, en escala logarítmica. Energía en keV.",
    "Grey: background, scaled to the same time.": "En gris, el fondo, escalado al mismo tiempo.",
    "Net rate (cps)": "Tasa neta (cps)",
    "Peaks": "Picos",
    "No peaks were detected.": "No se ha detectado ningún pico.",
    "Fits": "Ajustes",
    "How to read it": "Cómo leerlo",
    "The result comes from a neural network that receives the whole spectrum. The peaks confirm it or lower its confidence. It can be wrong, and it does not replace the analysis of a laboratory.": "El resultado lo da una red neuronal que recibe el espectro completo. Los picos lo confirman o bajan su confianza. Puede equivocarse y no sustituye al análisis de un laboratorio.",
    'Each peak is a Gaussian over a smooth continuum. The errors are statistical, one sigma. A peak is detected if its net area is at least 3 times its error; otherwise the table gives the detection limit with "<" (Currie, 95%).': "Cada pico es una gaussiana sobre un continuo suave. Los errores son estadísticos, de una sigma. Un pico se da por detectado si su área neta es al menos 3 veces su error; si no, la tabla da el límite de detección con «<» (Currie, 95 %).",
    "χ²/ν is around 1 in a good fit. Above {limit}, the peak has another shape or hides more peaks, and its real errors are larger.": "χ²/ν ronda 1 en un buen ajuste. Por encima de {limit}, el pico tiene otra forma u oculta más picos, y sus errores reales son mayores.",
    "The background is subtracted from the areas, with its error.": "El fondo está restado de las áreas, con su error.",
    "The background is not subtracted: part of the areas may come from it.": "El fondo no está restado: parte de las áreas puede venir de él.",
    "The net rate is not an activity: it depends on the detector, the distance and the geometry.": "La tasa neta no es una actividad: depende del detector, la distancia y la geometría.",
    "For example: where it comes from, distance to the detector, shielding…": "Por ejemplo: de dónde viene, distancia al detector, blindaje…",
    "Title": "Título",
    "Notes (optional)": "Notas (opcional)",
    "Include the fit of each region": "Incluir el ajuste de cada región",
    "Include the serial number of the Radiacode": "Incluir el número de serie del Radiacode",
}
