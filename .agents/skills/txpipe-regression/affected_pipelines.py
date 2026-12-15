#!/usr/bin/env python
"""
Work out which TXPipe regression-test pipelines (as known to
bin/run_regression_tests.sh) are affected by a set of code changes.

Usage:
    python affected_pipelines.py                 # changes vs merge-base with master, incl. working tree + untracked
    python affected_pipelines.py HEAD~5          # changes since HEAD~5, incl. working tree
    python affected_pipelines.py HEAD~5..HEAD    # committed changes in a range only
    python affected_pipelines.py --base main     # use a different base branch for the default
    python affected_pipelines.py --files txpipe/maps/convergence.py   # "what if I changed this?"

Prints the explanation to stderr and the space-separated pipeline names to
stdout, so it can be used as:

    bin/run_regression_tests.sh $(python .agents/skills/txpipe-regression/affected_pipelines.py)

If nothing relevant changed, nothing is printed to stdout -- so be careful not
to run the line above in that case, as run_regression_tests.sh with no
arguments runs *every* pipeline.

The approach is deliberately simple and conservative:
  * Changes to core files (base_stage.py, data_types.py, txpipe/__init__.py,
    txpipe/utils/, environment / install files, the regression script itself)
    select every pipeline.
  * For any other changed module under txpipe/, every module that transitively
    imports it (static analysis of import statements) is considered affected,
    and every class defined in an affected module is a candidate stage.
  * A pipeline is selected if any of its stages (matching on `classname:` if
    given, else `name:`) is one of those candidate stages.
  * Changes to files in a pipeline's example directory, its config file, or a
    script used in its prep command also select it.
"""
import argparse
import ast
import os
import shlex
import subprocess
import sys

import yaml

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
REGRESSION_SCRIPT = "bin/run_regression_tests.sh"

# Changes to any of these mean "run everything"
CORE_PREFIXES = [
    "txpipe/base_stage.py",
    "txpipe/data_types.py",
    "txpipe/__init__.py",
    "txpipe/__main__.py",
    "txpipe/metadata.py",
    "txpipe/utils/",
    "bin/run_regression_tests.sh",
    "bin/install.sh",
    "bin/environment",
    "setup.py",
    "setup.cfg",
    "pyproject.toml",
]

# Files under txpipe/ that never affect pipeline runs
IGNORE_PREFIXES = ["txpipe/test/", "txpipe/ui/"]


def log(*args):
    print(*args, file=sys.stderr)


def git(*args):
    return subprocess.check_output(["git", *args], cwd=REPO, text=True)


def changed_files(rev, base):
    if rev is None:
        rev = git("merge-base", base, "HEAD").strip()
    files = set(git("diff", "--name-only", rev).splitlines())
    if ".." not in rev:
        # comparing against the working tree, so include untracked files too
        files |= set(git("ls-files", "--others", "--exclude-standard").splitlines())
    return sorted(files)


def read_regression_pipelines():
    """Parse the add_pipeline lines of the regression script.

    Returns a list of dicts with name, yml and prep keys.
    """
    with open(os.path.join(REPO, REGRESSION_SCRIPT)) as f:
        text = f.read().replace("\\\n", " ")
    pipelines = []
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("add_pipeline "):
            continue
        parts = shlex.split(line)
        pipelines.append(
            {
                "name": parts[1],
                "yml": parts[2],
                "prep": parts[6] if len(parts) > 6 else "",
            }
        )
    return pipelines


def pipeline_stage_names(yml_path):
    """The class names that a pipeline uses (classname if given, else name)."""
    with open(os.path.join(REPO, yml_path)) as f:
        info = yaml.safe_load(f)
    names = set()
    for stage in info.get("stages", []):
        names.add(stage.get("classname", stage["name"]))
        names.add(stage["name"])
    return names, info.get("config")


def module_path_to_name(path):
    mod = path[:-3].replace("/", ".")
    if mod.endswith(".__init__"):
        mod = mod[: -len(".__init__")]
    return mod


def all_txpipe_modules():
    """Map module name -> repo-relative path for every .py file under txpipe/."""
    mods = {}
    for root, dirs, files in os.walk(os.path.join(REPO, "txpipe")):
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        for fn in files:
            if fn.endswith(".py"):
                rel = os.path.relpath(os.path.join(root, fn), REPO)
                mods[module_path_to_name(rel)] = rel
    return mods


def parse_module(path, modname, known):
    """Return (imported txpipe module names, {class name: stage name}) for a file."""
    with open(os.path.join(REPO, path)) as f:
        try:
            tree = ast.parse(f.read(), filename=path)
        except SyntaxError as e:
            log(f"warning: could not parse {path}: {e}")
            return set(), {}

    is_pkg = path.endswith("__init__.py")
    package = modname if is_pkg else modname.rsplit(".", 1)[0]

    def resolve(level, module):
        if level == 0:
            return module or ""
        base = package.split(".")
        if level > 1:
            base = base[: -(level - 1)]
        return ".".join(base + ([module] if module else []))

    imports = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            target = resolve(node.level, node.module)
            imports.add(target)
            # "from pkg import submodule" imports the submodule too
            for alias in node.names:
                imports.add(f"{target}.{alias.name}")

    # Keep only txpipe modules. Parent packages are deliberately not added
    # (even though Python executes them on import), since that would make
    # nearly everything depend on everything. Package __init__ files that are
    # imported by name do count, since they usually re-export submodules.
    deps = {imp for imp in imports if imp in known}
    deps.discard(modname)
    # The top-level package __init__ imports everything; don't let it propagate.
    deps.discard("txpipe")

    classes = {}
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            stage_name = node.name
            for item in node.body:
                if (
                    isinstance(item, ast.Assign)
                    and len(item.targets) == 1
                    and isinstance(item.targets[0], ast.Name)
                    and item.targets[0].id == "name"
                    and isinstance(item.value, ast.Constant)
                    and isinstance(item.value.value, str)
                ):
                    stage_name = item.value.value
            classes[node.name] = stage_name
    return deps, classes


def affected_stage_names(changed_modules, verbose):
    known = all_txpipe_modules()
    importers = {m: set() for m in known}
    classes = {}
    for mod, path in known.items():
        deps, cls = parse_module(path, mod, known)
        classes[mod] = cls
        for d in deps:
            importers[d].add(mod)

    # Transitive closure of "is imported by"
    affected = set()
    todo = [m for m in changed_modules if m in known]
    while todo:
        m = todo.pop()
        if m in affected:
            continue
        affected.add(m)
        todo.extend(importers[m] - affected)

    names = set()
    for m in sorted(affected):
        for cls, stage_name in classes[m].items():
            names.add(cls)
            names.add(stage_name)
    if verbose:
        log(f"Affected modules ({len(affected)}):")
        for m in sorted(affected):
            log(f"    {m}")
    return names


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("rev", nargs="?", default=None, help="git revision or A..B range (default: merge-base with --base, vs working tree)")
    parser.add_argument("--base", default="master", help="base branch for the default comparison (default: master)")
    parser.add_argument("--files", nargs="+", help="treat these repo-relative paths as the changed files, instead of asking git")
    parser.add_argument("-v", "--verbose", action="store_true", help="list affected modules and matching stages")
    args = parser.parse_args()

    files = args.files if args.files else changed_files(args.rev, args.base)
    pipelines = read_regression_pipelines()
    all_names = [p["name"] for p in pipelines]

    log(f"Changed files: {len(files)}")
    for f in files:
        log(f"    {f}")

    core = [f for f in files if any(f.startswith(p) for p in CORE_PREFIXES)]
    if core:
        log(f"Core files changed ({', '.join(core)}): selecting all pipelines")
        print(" ".join(all_names))
        return

    changed_modules = [
        module_path_to_name(f)
        for f in files
        if f.startswith("txpipe/")
        and f.endswith(".py")
        and not any(f.startswith(p) for p in IGNORE_PREFIXES)
    ]
    stage_names = affected_stage_names(changed_modules, args.verbose) if changed_modules else set()

    selected = []
    for p in pipelines:
        uses, config = pipeline_stage_names(p["yml"])
        example_dir = os.path.dirname(p["yml"]) + "/"
        reasons = []
        hits = sorted(uses & stage_names)
        if hits:
            reasons.append("stages " + ", ".join(hits))
        direct = [
            f for f in files
            if f.startswith(example_dir) or f == config or (f.startswith("bin/") and f in p["prep"])
        ]
        if direct:
            reasons.append("files " + ", ".join(direct))
        if reasons:
            selected.append(p["name"])
            log(f"{p['name']}: " + "; ".join(reasons))

    if not selected:
        log("No regression pipelines affected.")
    print(" ".join(selected))


if __name__ == "__main__":
    main()
