"""What the documents promise exists: the names they import, the command they document and the number they quote.

The documents of this fork were written for the original package (``pip install transitleastsquares``, ``from transitleastsquares
import ...``, a ``transitleastsquares`` command): none of that exists here. These tests fail when a document shows an import, a
command or an option that the package does not have.
"""
import importlib
import pathlib
import re
import subprocess
import sys

import pytest

pytestmark = pytest.mark.smoke

ROOT = pathlib.Path(__file__).resolve().parents[2]
# the changelog is history: it may quote what used to be written
DOCUMENTS = [ROOT / "README.md"] + sorted(path for path in (ROOT / "docs" / "source").glob("*.rst") if path.name != "Changelog.rst")
IMPORT = re.compile(r"^\s*(?:from\s+(foldedleastsquares[\w.]*)\s+import\s+([\w, ]+)|import\s+(foldedleastsquares[\w.]*))\s*$")


def documented_imports():
    found = []
    for document in DOCUMENTS:
        for number, line in enumerate(document.read_text(encoding="utf-8").splitlines(), 1):
            match = IMPORT.match(line)
            if match:
                module, names, plain = match.groups()
                found.append((document.name, number, module or plain, [n.strip() for n in (names or "").split(",") if n.strip()]))
    return found


def test_there_are_documented_imports_to_check():
    assert documented_imports()


@pytest.mark.parametrize("document, number, module, names", documented_imports(),
                         ids=lambda value: str(value) if not isinstance(value, list) else ",".join(value))
def test_every_documented_import_exists(document, number, module, names):
    imported = importlib.import_module(module)
    for name in names:
        assert hasattr(imported, name), f"{document}:{number} imports {name} from {module} and it is not there"


@pytest.mark.parametrize("document", DOCUMENTS, ids=lambda path: path.name)
def test_the_documents_do_not_name_the_original_package_as_the_one_to_install_or_import(document):
    text = document.read_text(encoding="utf-8")
    for stale in ("pip install transitleastsquares", "pip3 install transitleastsquares", "from transitleastsquares import",
                  "import transitleastsquares"):
        assert stale not in text, f"{document.name} still says '{stale}': this package is foldedleastsquares"


def test_the_documented_command_answers_help_with_the_documented_options():
    command = (ROOT / "docs" / "source" / "Command.rst").read_text(encoding="utf-8")
    assert "python -m foldedleastsquares.command_line" in command
    help_text = subprocess.run([sys.executable, "-m", "foldedleastsquares.command_line", "--help"], capture_output=True,
                               text=True, timeout=300, cwd=str(ROOT))
    assert help_text.returncode == 0, help_text.stderr[-500:]
    syntax = command.split("Syntax:")[1].split("Minimum example")[0]
    options = re.findall(r"\[(--?[a-z]+)", syntax) + re.findall(r"--[a-z]+(?==)", command)  # [-h] [-o OUTPUT] ... and --config=, --output=
    assert options, "the document shows no options to check"
    for option in options:
        assert option in help_text.stdout, f"the document shows {option} and --help does not have it"


def test_the_number_of_periods_that_the_document_quotes_is_the_real_one():
    from foldedleastsquares import DefaultTransitTemplateGenerator
    text = (ROOT / "docs" / "source" / "Python interface.rst").read_text(encoding="utf-8")
    quoted = int(re.search(r"returns a period grid with (\d+) values", text).group(1))
    periods = DefaultTransitTemplateGenerator().period_grid(R_star=1, M_star=1, time_span=400)
    assert quoted == len(periods), f"the document says {quoted} values and the grid has {len(periods)}"
