"""Start the checkout without importing another installation of the engine."""
import os
from pathlib import Path
import sys


def use_checkout():
    root = Path(__file__).resolve().parent
    if not ((3, 11) <= sys.version_info[:2] < (3, 14)):
        raise SystemExit("Physiogazing requires Python 3.11–3.13.")
    if sys.flags.no_site:
        # Without site, Python 3.11/12/13 may report the base interpreter's
        # prefix even for a venv. Resolve its own package directory explicitly.
        if os.name == "nt":
            prefix = Path(sys.executable).parent
            if (prefix.parent / "pyvenv.cfg").is_file():
                prefix = prefix.parent
            packages = prefix / "Lib" / "site-packages"
        else:
            import sysconfig
            prefix = Path(sys.executable).parent.parent
            packages = Path(sysconfig.get_path("purelib", vars={"base": str(prefix)}))
        sys.path.append(str(packages))
    sys.path.insert(0, str(root))
    from importlib.util import find_spec
    for name in ("nova_desktop", "nova_services", "nova_research", "respbelt"):
        spec = find_spec(name)
        if not spec or not spec.origin or Path(spec.origin).resolve() != root / name / "__init__.py":
            raise SystemExit(f"Missing or mismatched {name}. Restore the complete desktop folder.")


def main():
    use_checkout()
    if sys.argv[1:2] == ["--test"]:
        os.environ["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
        import pytest
        import tempfile
        root = Path(__file__).resolve().parent
        os.chdir(root)
        with tempfile.TemporaryDirectory(prefix="physiogazing-pytest-") as scratch:
            return pytest.main([
                "--confcutdir=.", "-p", "no:cacheprovider",
                "--basetemp", str(Path(scratch) / "tests"), *sys.argv[2:]
            ])
    from nova_desktop.main import main as launch
    return launch()


if __name__ == "__main__":
    raise SystemExit(main())
