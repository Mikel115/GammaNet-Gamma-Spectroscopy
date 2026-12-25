"""Open GammaNet:  python main.py"""
import sys


def main() -> int:
    if "--finish-update" in sys.argv:  # updater.FINISH_ARG, before the slow imports
        from gammanet import updater
        return updater.finish_install(sys.argv[sys.argv.index(updater.FINISH_ARG) + 1:])

    if sys.platform == "win32":
        # Without its own ID, the taskbar shows the Python icon
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("GammaNet")
    from PySide6.QtWidgets import QApplication
    app = QApplication(sys.argv)
    from gammanet import theme
    from gammanet.paths import ICON_LOGO_PATH, LOGO_PATH
    from gammanet.splash import Splash, saved_dark
    theme.use(saved_dark())
    loading = Splash(ICON_LOGO_PATH if theme.is_dark else LOGO_PATH)
    loading.show()
    loading.import_slow_modules()  # gammanet.app finds them already loaded
    from gammanet.app import run
    return run(app, loading)


if __name__ == "__main__":
    sys.exit(main())
