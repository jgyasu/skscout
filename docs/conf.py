"""Configuration of the documentation."""

from importlib.metadata import version as get_version

project = "skscout"
author = "Jigyasu"
copyright = "2026, skscout developers"
version = release = get_version("skscout")

extensions = [
    "myst_nb",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.intersphinx",
    "sphinx.ext.napoleon",
    "sphinx_copybutton",
]

templates_path = ["_templates"]
exclude_patterns = ["_build", "_templates"]

# The docstrings describe parameters by words such as "int, splitter or iterable".
autodoc_typehints = "none"
autodoc_member_order = "bysource"
napoleon_google_docstring = False

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "sklearn": ("https://scikit-learn.org/stable", None),
}

myst_heading_anchors = 3

# The notebooks call an LLM, so the docs show their saved outputs.
nb_execution_mode = "off"
nb_merge_streams = True

html_theme = "furo"
html_title = "skscout"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_logo = html_favicon = "_static/skscout.png"
