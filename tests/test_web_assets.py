"""Static checks on the browser demo.

A broken relative path or a renamed export fails silently in a browser: the page
loads, one module 404s, and the console message is never seen. These checks run
in CI, where there is no browser, and catch the failures that would otherwise
only show up live.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

WEB = Path(__file__).resolve().parents[1] / "web"
INDEX = WEB / "index.html"

pytestmark = pytest.mark.skipif(not INDEX.exists(), reason="no web/ directory")


def _js_files() -> list[Path]:
    return sorted((WEB / "js").glob("*.js"))


def test_every_local_asset_referenced_by_the_page_exists():
    html = INDEX.read_text(encoding="utf-8")
    references = re.findall(r'(?:href|src)="([^"]+)"', html)
    missing = []
    for reference in references:
        if reference.startswith(("http://", "https://", "//", "#", "data:", "mailto:")):
            continue
        target = WEB / reference.split("?")[0].split("#")[0]
        # The model bundle is a build artefact, not a source.
        if reference.startswith("model/"):
            continue
        if not target.exists():
            missing.append(reference)
    assert not missing, f"index.html references missing files: {missing}"


def test_relative_module_imports_resolve():
    missing = []
    for path in _js_files():
        for specifier in re.findall(r'^\s*import[^"\']*["\']([^"\']+)["\']', path.read_text(encoding="utf-8"), re.M):
            if not specifier.startswith("."):
                continue  # bare specifiers come from the import map
            if not (path.parent / specifier).resolve().exists():
                missing.append(f"{path.name} -> {specifier}")
    assert not missing, f"unresolved relative imports: {missing}"


def test_bare_specifiers_are_declared_in_the_import_map():
    html = INDEX.read_text(encoding="utf-8")
    block = re.search(r'<script type="importmap">(.*?)</script>', html, re.S)
    assert block, "index.html has no import map"
    mapping = json.loads(block.group(1))["imports"]

    unmapped = []
    for path in _js_files():
        for specifier in re.findall(r'^\s*import[^"\']*["\']([^"\']+)["\']', path.read_text(encoding="utf-8"), re.M):
            if specifier.startswith("."):
                continue
            if specifier in mapping:
                continue
            if any(specifier.startswith(prefix) for prefix in mapping if prefix.endswith("/")):
                continue
            unmapped.append(f"{path.name} -> {specifier}")
    assert not unmapped, f"bare imports missing from the import map: {unmapped}"


def test_app_only_imports_names_the_modules_export():
    """A renamed export would otherwise be a runtime TypeError in the browser."""
    exports: dict[str, set[str]] = {}
    for path in _js_files():
        text = path.read_text(encoding="utf-8")
        names = set(re.findall(r"^export\s+(?:async\s+)?(?:class|function|const|let)\s+(\w+)", text, re.M))
        for group in re.findall(r"^export\s*\{([^}]*)\}", text, re.M):
            names.update(part.strip().split(" as ")[-1].strip() for part in group.split(",") if part.strip())
        exports[path.name] = names

    problems = []
    for path in _js_files():
        text = path.read_text(encoding="utf-8")
        for imported, specifier in re.findall(
            r'^\s*import\s*\{([^}]*)\}\s*from\s*["\'](\.[^"\']+)["\']', text, re.M
        ):
            module = Path(specifier).name
            if module not in exports:
                continue
            for name in (part.strip().split(" as ")[0].strip() for part in imported.split(",")):
                if name and name not in exports[module]:
                    problems.append(f"{path.name} imports {name!r} from {module}, which does not export it")
    assert not problems, problems


def test_element_ids_used_by_the_app_exist_in_the_page():
    """`$("foo")` returning null is the most common way this UI breaks."""
    html = INDEX.read_text(encoding="utf-8")
    present = set(re.findall(r'id="([^"]+)"', html))
    app = (WEB / "js" / "app.js").read_text(encoding="utf-8")
    used = set(re.findall(r'\$\("([^"]+)"\)', app))
    used |= set(re.findall(r'getElementById\("([^"]+)"\)', app))
    missing = sorted(used - present)
    assert not missing, f"app.js looks up ids that the page does not define: {missing}"


def test_stylesheet_defines_every_class_the_app_toggles():
    """Catches a class renamed in the CSS but not in the JavaScript."""
    css = (WEB / "css" / "style.css").read_text(encoding="utf-8")
    defined = set(re.findall(r"\.([a-zA-Z][\w-]*)", css))
    app = (WEB / "js" / "app.js").read_text(encoding="utf-8")
    toggled = set(re.findall(r'classList\.(?:add|toggle|remove)\("([^"]+)"', app))
    toggled |= set(re.findall(r'className = "([^" ]+)"', app))
    missing = sorted(name for name in toggled if name not in defined)
    assert not missing, f"classes used by app.js but absent from style.css: {missing}"
