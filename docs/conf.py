"""Sphinx configuration for the CytoDxRx documentation.

The site follows the cytomining projects: the furo theme (as pycytominer), markdown
pages and notebooks through myst-nb, and an API reference built from the docstrings
with defaults shown as written (as CytoTable and coSMicQC).
"""

from datetime import date

import cytodxrx

project = "CytoDxRx"
author = "Gregory P. Way"
project_copyright = f"{date.today().year}, Way Science"
version = cytodxrx.__version__
release = version

extensions = [
    # renders markdown pages and the committed, already-run example notebooks
    "myst_nb",
    # builds the API reference from docstrings
    "sphinx.ext.autodoc",
    # reads numpy-style docstrings
    "sphinx.ext.napoleon",
    # links each documented object to its source code
    "sphinx.ext.viewcode",
    "sphinx_copybutton",
]
# notebooks are run before they are committed, so the docs build does not run them
nb_execution_mode = "off"
napoleon_numpy_docstring = True
napoleon_google_docstring = False
# show default arguments as they are written in the code
autodoc_preserve_defaults = True
autodoc_member_order = "bysource"
myst_enable_extensions = ["colon_fence", "dollarmath", "amsmath"]
myst_heading_anchors = 3

exclude_patterns = ["_build", "_autosummary", "**.ipynb_checkpoints"]
html_theme = "furo"
html_title = "CytoDxRx"
# The logo, for light and dark themes, from the repository's logo folder.
html_static_path = ["_static", "../logo"]
html_css_files = ["overview_carousel.css"]
html_js_files = ["overview_carousel.js"]
html_theme_options = {
    "light_logo": "with-text-for-light-bg.svg",
    "dark_logo": "with-text-for-dark-bg.svg",
    "sidebar_hide_name": True,
}
