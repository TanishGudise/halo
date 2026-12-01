"""What a repository tree looks like to the generator: package paths, test files, runtime dependencies."""

import configparser
import re
import tomllib
from collections.abc import Callable, Mapping

# Directory names that hold tests; a file under one of them, or named like a pytest module, is a test file.
TEST_DIR_NAMES = frozenset({"tests", "test", "testing"})
# Root files that change how pytest collects or configures a run; the workspace carries them.
PYTEST_CONFIG_FILES = ("pyproject.toml", "setup.cfg", "tox.ini", "pytest.ini", ".pytest.ini", "conftest.py")
_NOT_PACKAGES = frozenset(
    {
        "docs",
        "doc",
        "examples",
        "example",
        "benchmarks",
        "benchmark",
        "bench",
        "scripts",
        "tools",
        "tasks",
        "ci",
        "bin",
        "build",
        "dist",
        "site",
        "vendor",
        "contrib",
        "demo",
        "demos",
        "fuzz",
        "fuzzing",
        "stubs",
        "typings",
        *TEST_DIR_NAMES,
    }
)
_NOT_MODULES = frozenset({"setup.py", "conftest.py", "noxfile.py", "tasks.py", "fabfile.py", "dodo.py", "runtests.py"})

# The environment that markers are evaluated against: the Halo image's interpreter.
MARKER_ENV = {
    "python_version": "3.12",
    "python_full_version": "3.12.3",
    "sys_platform": "linux",
    "platform_system": "Linux",
    "os_name": "posix",
    "implementation_name": "cpython",
    "platform_python_implementation": "CPython",
    "platform_machine": "x86_64",
    "extra": "",
}


def is_test_path(path: str) -> bool:
    parts = path.split("/")
    name = parts[-1]
    return (
        any(p in TEST_DIR_NAMES for p in parts[:-1])
        or name == "conftest.py"
        or (name.endswith(".py") and (name.startswith("test_") or name.endswith("_test.py")))
    )


def in_test_dir(path: str) -> bool:
    return any(p in TEST_DIR_NAMES for p in path.split("/")[:-1])


def version_file(pyproject_text: str | None) -> str | None:
    """The version module a VCS-versioning build hook writes at build time, if the project uses one."""
    if not pyproject_text:
        return None
    try:
        tool = tomllib.loads(pyproject_text).get("tool", {})
    except tomllib.TOMLDecodeError:
        return None
    hatch = tool.get("hatch", {})
    scm = tool.get("setuptools_scm", {})
    pdm = tool.get("pdm", {}).get("version", {})
    for value in (
        hatch.get("build", {}).get("hooks", {}).get("vcs", {}).get("version-file"),
        hatch.get("build", {}).get("targets", {}).get("wheel", {}).get("hooks", {}).get("vcs", {}).get("version-file"),
        scm.get("version_file"),
        scm.get("write_to"),
        pdm.get("write_to") if pdm.get("source") == "scm" else None,
    ):
        if isinstance(value, str) and value.endswith(".py"):
            return value
    return None


VERSION_STUB = '__version__ = version = "0.0.0"\n__version_tuple__ = version_tuple = (0, 0, 0)\n'


def is_test_module(path: str) -> bool:
    name = path.rsplit("/", 1)[-1]
    return name.endswith(".py") and (name.startswith("test_") or name.endswith("_test.py"))


def normalize_name(name: str) -> str:
    return re.sub(r"[-_.]+", "_", name).lower()


def _version_tuple(v: str) -> tuple[int, ...]:
    return tuple(int(x) for x in re.findall(r"\d+", v)[:3])


def _compare(left: str, op: str, right: str, var: str) -> bool:
    if var in ("python_version", "python_full_version") and op in ("<", "<=", ">", ">=", "==", "!=", "~="):
        a, b = _version_tuple(left), _version_tuple(right)
        if op == "~=":
            return a >= b and a[: len(b) - 1] == b[: len(b) - 1]
        return {"<": a < b, "<=": a <= b, ">": a > b, ">=": a >= b, "==": a == b, "!=": a != b}[op]
    if op == "==":
        return left == right
    if op == "!=":
        return left != right
    if op == "in":
        return left in right
    if op == "not in":
        return left not in right
    return True


_TOKEN = re.compile(r"""\s*(\(|\)|and\b|or\b|not in\b|in\b|[<>=!~]=|[<>]|===|'[^']*'|"[^"]*"|[A-Za-z_.]+)""")


def marker_applies(marker: str) -> bool:
    """Evaluate a PEP 508 marker against ``MARKER_ENV``; anything unparseable counts as applying."""
    tokens = []
    pos = 0
    marker = marker.strip()
    while pos < len(marker):
        m = _TOKEN.match(marker, pos)
        if not m:
            return True
        tokens.append(m.group(1))
        pos = m.end()
        while pos < len(marker) and marker[pos].isspace():
            pos += 1
    idx = 0

    def value(tok: str) -> tuple[str, str | None]:
        if tok[0] in "'\"":
            return tok[1:-1], None
        return MARKER_ENV.get(tok, ""), tok

    def atom() -> bool:
        nonlocal idx
        if tokens[idx] == "(":
            idx += 1
            v = expr()
            idx += 1
            return v
        left, lvar = value(tokens[idx])
        op = tokens[idx + 1]
        right, rvar = value(tokens[idx + 2])
        idx += 3
        return _compare(left, op, right, lvar or rvar or "")

    def conj() -> bool:
        nonlocal idx
        v = atom()
        while idx < len(tokens) and tokens[idx] == "and":
            idx += 1
            v = atom() and v
        return v

    def expr() -> bool:
        nonlocal idx
        v = conj()
        while idx < len(tokens) and tokens[idx] == "or":
            idx += 1
            v = conj() or v
        return v

    try:
        return expr()
    except (IndexError, KeyError, ValueError):
        return True


def _requirement_name(req: str) -> str:
    m = re.match(r"\s*([A-Za-z0-9][A-Za-z0-9._-]*)", req)
    return normalize_name(m.group(1)) if m else req.strip()


def required_deps(requirements: list[str]) -> list[str]:
    """Names of requirements that apply on the Halo image's interpreter."""
    out = []
    for req in requirements:
        req = req.strip()
        if not req or req.startswith("#"):
            continue
        spec, _, marker = req.partition(";")
        if marker and not marker_applies(marker):
            continue
        out.append(_requirement_name(spec))
    return sorted(set(out))


def runtime_requirements(read: Callable[[str], bytes | None]) -> tuple[list[str], str]:
    """Return (requirement strings, where they came from) for a tree read through ``read``."""
    raw = read("pyproject.toml")
    if raw is not None:
        try:
            data = tomllib.loads(raw.decode("utf-8", errors="replace"))
        except tomllib.TOMLDecodeError:
            data = {}
        project = data.get("project", {})
        if "dependencies" in project:
            return list(project["dependencies"]), "pyproject.toml [project].dependencies"
        poetry = data.get("tool", {}).get("poetry", {}).get("dependencies")
        if isinstance(poetry, dict):
            return [k for k in poetry if k.lower() != "python"], "pyproject.toml [tool.poetry.dependencies]"
        if project and "dependencies" not in project.get("dynamic", ["dependencies"]):
            return [], "pyproject.toml [project] (no dependencies key)"
    raw = read("setup.cfg")
    if raw is not None:
        cfg = configparser.ConfigParser(interpolation=None)
        try:
            cfg.read_string(raw.decode("utf-8", errors="replace"))
            if cfg.has_option("options", "install_requires"):
                return cfg.get("options", "install_requires").splitlines(), "setup.cfg install_requires"
        except configparser.Error:
            pass
    raw = read("setup.py")
    if raw is not None:
        m = re.search(r"install_requires\s*=\s*\[([^\]]*)\]", raw.decode("utf-8", errors="replace"))
        if m:
            return re.findall(r"""['"]([^'"]+)['"]""", m.group(1)), "setup.py install_requires"
        if "install_requires" in raw.decode("utf-8", errors="replace"):
            return ["<unparsed setup.py install_requires>"], "setup.py install_requires (unparsed)"
    raw = read("requirements.txt")
    if raw is not None:
        return raw.decode("utf-8", errors="replace").splitlines(), "requirements.txt"
    return [], "none declared"


def project_name(read: Callable[[str], bytes | None]) -> str | None:
    raw = read("pyproject.toml")
    if raw is not None:
        try:
            data = tomllib.loads(raw.decode("utf-8", errors="replace"))
        except tomllib.TOMLDecodeError:
            data = {}
        name = data.get("project", {}).get("name") or data.get("tool", {}).get("poetry", {}).get("name")
        if name:
            return name
    raw = read("setup.cfg")
    if raw is not None:
        m = re.search(r"^name\s*=\s*(\S+)", raw.decode("utf-8", errors="replace"), re.MULTILINE)
        if m:
            return m.group(1)
    raw = read("setup.py")
    if raw is not None:
        m = re.search(r"""\bname\s*=\s*['"]([^'"]+)['"]""", raw.decode("utf-8", errors="replace"))
        if m:
            return m.group(1)
    return None


def propose_packages(paths: Mapping[str, object], name: str | None) -> tuple[list[str], str]:
    """Guess (package paths, pythonpath) from a tree's file list; the pool file records the reviewed answer."""
    variants = set()
    if name:
        n = normalize_name(name)
        variants |= {n, n.removeprefix("python_"), n.removeprefix("py"), n.removesuffix("_python"), n.replace("_", "")}
    src_pkgs = sorted(
        {
            p.split("/")[1]
            for p in paths
            if p.startswith("src/") and p.count("/") >= 2 and p.split("/")[2] == "__init__.py"
        }
    )
    src_pkgs = [p for p in src_pkgs if p not in _NOT_PACKAGES]
    src_mods = sorted(
        p.split("/")[1] for p in paths if p.startswith("src/") and p.count("/") == 1 and p.endswith(".py")
    )
    if src_pkgs or src_mods:
        chosen = [f"src/{p}" for p in src_pkgs] + [
            f"src/{m}" for m in src_mods if m not in _NOT_MODULES and m != "__init__.py" and not m.startswith("test")
        ]
        return chosen, "src"
    top_pkgs = sorted({p.split("/")[0] for p in paths if p.count("/") == 1 and p.endswith("/__init__.py")})
    top_pkgs = [p for p in top_pkgs if p not in _NOT_PACKAGES and not p.startswith(".")]
    matching = [p for p in top_pkgs if normalize_name(p) in variants or normalize_name(p).replace("_", "") in variants]
    if matching:
        return matching, "."
    top_mods = [p for p in paths if "/" not in p and p.endswith(".py") and p not in _NOT_MODULES]
    mods = [
        m
        for m in top_mods
        if normalize_name(m[:-3]) in variants or normalize_name(m[:-3]).replace("_", "") in variants
    ]
    if mods:
        return mods, "."
    if len(top_pkgs) == 1:
        return top_pkgs, "."
    return [], "."


def under(path: str, roots: list[str]) -> bool:
    return any(path == r or path.startswith(r.rstrip("/") + "/") for r in roots)


# Core pytest ini keys a task's generated pytest.ini keeps; plugin keys (asyncio_mode, timeout, ...) would warn as
# unknown, which a project's ``filterwarnings = error`` turns into a crash on the graders' plugin-free pytest.
PYTEST_CORE_KEYS = frozenset(
    {
        "markers", "testpaths", "python_files", "python_classes", "python_functions", "filterwarnings",
        "norecursedirs", "xfail_strict", "empty_parameter_set_mark", "doctest_optionflags", "doctest_encoding",
        "console_output_style", "log_level", "log_format", "log_date_format", "log_auto_indent", "log_cli",
        "log_cli_level", "log_cli_format", "log_cli_date_format", "usefixtures", "consider_namespace_packages",
        "pythonpath", "tmp_path_retention_count", "tmp_path_retention_policy", "enable_assertion_pass_hook",
        "faulthandler_timeout", "verbosity_assertions", "verbosity_test_cases", "verbosity_subtests",
        "truncation_limit_lines", "truncation_limit_chars", "strict", "strict_config", "strict_markers",
        "strict_xfail", "strict_parametrization_ids", "minversion", "collect_imported_tests",
        "junit_family", "junit_suite_name", "junit_logging", "junit_log_passing_tests",
        "junit_duration_report",
    }
)  # fmt: skip
# Modules pytest itself imports before any test: a package of the same name in the workspace could never be the one
# the tests see, so its repository cannot make tasks.
PYTEST_OWN_MODULES = frozenset({"pytest", "_pytest", "pluggy", "iniconfig", "packaging", "pygments", "py"})


def _ini_section(text: str, section: str) -> dict[str, str] | None:
    cfg = configparser.ConfigParser(interpolation=None)
    try:
        cfg.read_string(text)
    except configparser.Error:
        return None
    return dict(cfg[section]) if cfg.has_section(section) else None


def project_pytest_options(config: Mapping[str, str]) -> dict[str, object]:
    """The ini options pytest would read from the root config files, in pytest's own order of precedence."""
    for name in ("pytest.ini", ".pytest.ini"):
        if name in config:
            return _ini_section(config[name], "pytest") or {}
    if "pyproject.toml" in config:
        try:
            tool = tomllib.loads(config["pyproject.toml"]).get("tool", {})
        except tomllib.TOMLDecodeError:
            tool = {}
        table = tool.get("pytest")
        if isinstance(table, dict):
            if isinstance(table.get("ini_options"), dict):
                return dict(table["ini_options"])
            return {k: v for k, v in table.items() if not isinstance(v, dict)}
    if "tox.ini" in config:
        found = _ini_section(config["tox.ini"], "pytest")
        if found is not None:
            return found
    if "setup.cfg" in config:
        found = _ini_section(config["setup.cfg"], "tool:pytest")
        if found is not None:
            return found
    return {}


def _ini_lines(value: object) -> list[str]:
    if isinstance(value, bool):
        return ["true" if value else "false"]
    if isinstance(value, list | tuple):
        return [str(v) for v in value]
    return [ln for ln in str(value).splitlines() if ln.strip()] or [""]


def generated_pytest_ini(config: Mapping[str, str], pythonpath: str) -> str:
    """A root ``pytest.ini`` that makes the graders' fixed invocation run the project's tests as upstream meant.

    The graders run ``python -I`` with plugin autoload off and no ``PYTHONPATH``, and read only the files a task
    carries. So the project's core pytest settings are kept, ``addopts`` and ``required_plugins`` are dropped (they
    name plugins the graders do not load), and the package's source directory goes on ``pythonpath``.
    """
    options = project_pytest_options(config)
    kept = {k: v for k, v in options.items() if k in PYTEST_CORE_KEYS}
    paths = _ini_lines(kept.get("pythonpath", "")) if "pythonpath" in kept else []
    paths = [p for part in paths for p in part.split()]
    if pythonpath != "." and pythonpath not in paths:
        paths.append(pythonpath)
    if paths:
        kept["pythonpath"] = paths
    else:
        kept.pop("pythonpath", None)
    out = [
        "# Generated for this task from the project's pytest settings: addopts, plugin requirements and plugin",
        "# options are dropped, and the package's source directory is on pythonpath.",
        "[pytest]",
    ]
    for key in sorted(kept):
        lines = _ini_lines(kept[key])
        if len(lines) == 1 and not isinstance(kept[key], list | tuple):
            out.append(f"{key} = {lines[0]}")
        else:
            out.append(f"{key} =")
            out += [f"    {ln.strip()}" for ln in lines]
    return "\n".join(out) + "\n"
