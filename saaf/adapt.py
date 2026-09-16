"""Launch the preserved TCL adaptation loop with explicit data and initialization."""
import argparse
from pathlib import Path
import subprocess
import sys
from .tcl_backend import TCL_ROOT


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--webdataset",required=True)
    parser.add_argument("--num-image-text-pairs",type=int,required=True,
                        help="Use the actual WebDataset sample count, not bi-temporal pair count")
    parser.add_argument("--initial-checkpoint",required=True,help="Original TCL checkpoint")
    parser.add_argument("--output",required=True)
    parser.add_argument("--gpus",type=int,default=1)
    parser.add_argument("--smoke-test",action="store_true",
                        help="Use 3 update steps, batch size 2 and no loader workers; not a paper training run")
    args=parser.parse_args(argv)
    dataset=Path(args.webdataset).resolve(strict=True)
    if not any(dataset.glob("tdbi-train-*.tar")):
        raise FileNotFoundError("No tdbi-train-*.tar WebDataset shards")
    if args.num_image_text_pairs<=0 or args.gpus<=0:
        parser.error("Counts must be positive")
    checkpoint=Path(args.initial_checkpoint).resolve(strict=True)
    if args.smoke_test:
        from .checkpoints import load_checkpoint
        state = load_checkpoint(checkpoint)
        if all(key in state for key in ("optimizer","lr_scheduler","step")):
            parser.error("--smoke-test requires a model-only checkpoint, without saved training state")
        del state
    output=Path(args.output).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Use a new adaptation output directory: {output}")
    command=[sys.executable,"-m","torch.distributed.run","--standalone",f"--nproc_per_node={args.gpus}",
             str(TCL_ROOT/"main.py"),"--cfg",str(TCL_ROOT/"tdbi_tcl_domain_adapt_impl/configs/tcl_tdbi.yml"),
             "--resume",str(checkpoint),"--output",str(output),"--opts",
             "data.dataset.meta.tdbi.path="+str(dataset),
             "data.dataset.meta.tdbi.length="+str(args.num_image_text_pairs),"evaluate.task=[]"]
    if args.smoke_test:
        # The upstream loop includes step 0 and saves at step 2: three updates.
        # Use a model-only initialization checkpoint to avoid restoring an old step.
        command.extend(["train.total_steps=2","train.warmup_steps=1",
                        "evaluate.eval_freq=2","data.batch_size=2","data.num_workers=0",
                        "print_freq=1"])
    subprocess.run(command,cwd=TCL_ROOT,check=True)


if __name__=="__main__":
    main()
