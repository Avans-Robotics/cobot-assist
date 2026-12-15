"""Launch the plate2dxf desktop GUI (entry point: ``plate2dxf-gui``)."""

from __future__ import annotations

import sys


def main(argv: list[str] | None = None) -> int:
    # Imported here so `plate2dxf.app` (and the controller) stay importable without Qt.
    try:
        from PySide6 import QtWidgets
    except ImportError as exc:  # pragma: no cover - depends on the gui extra
        sys.stderr.write(
            "PySide6 is not installed. Install the GUI extra:\n"
            "    pip install -e \".[gui]\"\n"
        )
        raise SystemExit(1) from exc

    from .main_window import MainWindow

    app = QtWidgets.QApplication(argv if argv is not None else sys.argv)
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
