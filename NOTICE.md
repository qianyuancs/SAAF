# Source attribution

The SAAF detector and training objective were reorganized from the authors' experiment code supplied on 2026-09-15. `docs/provenance/source_map.json` records the source snapshot. The backbone retains original state-dictionary keys, including parameters that are unused in the forward pass, to load historical checkpoints strictly.

`third_party/tcl` contains the supplied TCL implementation, copyright Kakao Brain, under its included MIT license. Original NVIDIA/GroupViT and Microsoft attribution headers are retained. The `sclip` implementation derives from OpenAI CLIP; its MIT license is included separately. See [TCL](https://github.com/kakaobrain/tcl) and [CLIP](https://github.com/openai/CLIP).

The previously published generation project is preserved under `data_generation/legacy`. Its files and historical dependency list are carried over from `qianyuancs/SAAF` commit `dc87bba277760ebdd70f290b8e3cc4180f3868a1`. This archive is not covered by a new claim of ownership over its third-party components. Its HySCDG and diffusion dependencies retain their own terms. Do not interpret this archive as a newly validated reproduction of Flair-RSGen construction.

Dataset and model-weight distribution terms are independent of the source-code license. No training imagery, detector weights or API credentials are bundled.

The TCL adaptation entry point also avoids averaging an empty list of benchmark metrics when no benchmark tasks are configured. This does not alter the training objective.
