"""plate2dxf — capture a flat plate, detect its outline + holes, export a 2D DXF.

See docs/requirements.md for the requirements and CONTRIBUTING.md for the repo map.
The pipeline operates on plain images (numpy BGR arrays); capture hardware is an
optional, swappable backend so the whole pipeline is testable without a camera.
"""

__version__ = "0.1.0"
