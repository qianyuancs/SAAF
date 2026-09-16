"""Load the archived TCL implementation without changing detector imports."""
from contextlib import contextmanager
import importlib.util
import os
from pathlib import Path
import sys

TCL_ROOT=Path(__file__).resolve().parents[1]/"third_party/tcl"


def activate():
    for name in ("models","datasets","utils","sclip","us"):
        existing=sys.modules.get(name)
        if existing is not None:
            location=getattr(existing,"__file__",None)
            if location and TCL_ROOT.resolve() not in Path(location).resolve().parents:
                raise RuntimeError(f"Module {name} was already loaded from outside the TCL backend. Run this command in a fresh Python process.")
    for path in (TCL_ROOT,TCL_ROOT/"tdbi_tcl_dg_change_localization_impl"):
        if str(path) not in sys.path:
            sys.path.insert(0,str(path))


def inference_module():
    activate()
    path=TCL_ROOT/"tdbi_tcl_dg_change_localization_impl/tools/infer_dg_change.py"
    spec=importlib.util.spec_from_file_location("saaf_tcl_inference",path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@contextmanager
def working_directory(path):
    previous=Path.cwd()
    try:
        os.chdir(path)
        yield
    finally:
        os.chdir(previous)
