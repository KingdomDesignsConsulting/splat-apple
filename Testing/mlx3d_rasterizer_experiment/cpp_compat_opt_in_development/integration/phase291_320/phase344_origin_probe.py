"""Venv-local observer for a literal installed CLI. Report only portable provenance."""
import atexit
import hashlib
import json
import os
from pathlib import Path
import sys
import sysconfig


def observe():
    """Fail the observed child if any project import resolves outside its venv."""
    target = os.environ.get("PHASE344_ORIGIN_RECORD")
    if not target:
        return
    site = Path(sysconfig.get_paths()["purelib"]).resolve()
    checkout = Path(os.environ["PHASE344_EXCLUDED_CHECKOUT"]).resolve()
    main = sys.modules["__main__"].__spec__
    stdlib = Path(sysconfig.get_path("stdlib")).resolve()
    allowed = {site:"venv-site",stdlib:"base-stdlib",stdlib/"lib-dynload":"stdlib-extension",
               stdlib.parent/f"python{sys.version_info.major}{sys.version_info.minor}.zip":"stdlib-zip"}
    path_kinds = [allowed.get(Path(entry).resolve(), "unexpected") for entry in sys.path]
    files = {}
    from_checkout = []
    errors = []
    if not sys.flags.isolated or not site.is_relative_to(Path(sys.prefix).resolve()) or sys.prefix==sys.base_prefix:
        errors.append("Interpreter isolation")
    if "unexpected" in path_kinds:
        errors.append("Nonstandard interpreter search path")
    if any(not entry or Path(entry).resolve().is_relative_to(checkout) for entry in sys.path):
        errors.append("Search path includes checkout or working directory")
    for name,mod in tuple(sys.modules.items()):
        source = getattr(mod,"__file__",None)
        if not source:
            continue
        path = Path(source).resolve()
        if not path.is_relative_to(site) and (not path.is_relative_to(stdlib) or path.is_relative_to(stdlib/"site-packages")):
            errors.append("Module outside venv and base stdlib: "+name)
        if path.is_relative_to(checkout):
            from_checkout.append(name)
        if name=="__main__" and main:
            name=main.name
        if name=="mlx_gs" or name.startswith("mlx_gs."):
            if not path.is_relative_to(site/"mlx_gs"):
                errors.append("Project module outside installation: "+name)
            else:
                files[str(path.relative_to(site/"mlx_gs"))]=hashlib.sha256(path.read_bytes()).hexdigest()
    if from_checkout:
        errors.append("Module loaded from checkout")
    record=dict(isolated=bool(sys.flags.isolated),venv=sys.prefix!=sys.base_prefix,
                main=main.name if main else None,project_files=files,checkout_imports=sorted(from_checkout),
                path_excludes_checkout=not any(not p or Path(p).resolve().is_relative_to(checkout) for p in sys.path),
                search_path_classes=path_kinds,errors=errors)
    with Path(target).open("x") as handle:
        json.dump(record,handle,sort_keys=True,allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    if errors:
        os._exit(86)


if os.environ.get("PHASE344_ORIGIN_RECORD"):
    atexit.register(observe)
