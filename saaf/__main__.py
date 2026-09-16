"""Command dispatcher; heavy model imports occur only after selecting a command."""
import argparse
import importlib
import runpy
import sys
from pathlib import Path

COMMANDS={"train":"Train the detector from teacher scores",
          "evaluate":"Evaluate a detector or saved teacher scores",
          "predict":"Predict without reference masks",
          "pseudo":"Generate offline teacher scores",
          "text-table":"Export frozen class-name text features",
          "adapt":"Adapt TCL on separate image-text samples",
          "build-webdataset":"Build TCL adaptation shards from generated image pairs"}


def main():
    parser=argparse.ArgumentParser(description="SAAF: caption-guided remote sensing change detection")
    parser.add_argument("command",choices=COMMANDS,help="; ".join(f"{k}: {v}" for k,v in COMMANDS.items()))
    if len(sys.argv)<2 or sys.argv[1] in {"-h","--help"}:
        parser.print_help()
        return
    command=sys.argv[1]
    if command not in COMMANDS:
        parser.error("Unknown command: "+command)
    rest=sys.argv[2:]
    if command=="build-webdataset":
        path=Path(__file__).resolve().parents[1]/"third_party/tcl/tdbi_tcl_domain_adapt_impl/tools/make_tdbi_tcl_webdataset.py"
        sys.argv=[str(path),*rest]
        runpy.run_path(str(path),run_name="__main__")
        return
    if command=="predict":
        command="evaluate"
        rest.append("--predict-only")
    module=importlib.import_module("saaf."+command.replace("-","_"))
    module.main(rest)


if __name__=="__main__":
    main()
