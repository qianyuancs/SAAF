# Environment audit

The existing tdbi environment passed the SAAF runtime checks, but pip check reports four inconsistent dependency declarations. This is not a clean environment lock. No server packages were changed during this audit.

| Installed combination | Declared conflict | Status |
|---|---|---|
| OpenCV 5.0.0.93 with NumPy 1.26.4 | Both OpenCV distributions request NumPy >=2 on this Python version | Unresolved in the existing environment |
| tokenizers 0.14.1 with huggingface-hub 1.30.0 | Hub must be >=0.16.4 and <0.18 | Unresolved in the existing environment |
| transformers 4.34.0 with huggingface-hub 1.30.0 | Hub must be >=0.16.4 and <1.0 | Unresolved in the existing environment |

The TCL installation file already specifies opencv-python 4.11.0.86. The generation stack should be installed in a separate environment, with one OpenCV distribution. OpenCV's packaging documentation explicitly describes the shared cv2 namespace: https://pypi.org/project/opencv-python/4.11.0.86/.

For the supplied legacy diffusers/transformers/tokenizers/accelerate metadata, huggingface-hub 0.17.3 satisfies all four direct Hub version requirements. This candidate version exists in the official package index: https://pypi.org/pypi/huggingface-hub/0.17.3/json. That metadata check is not proof of a successful installation or end-to-end generation. No version changes are recommended for the working detector environment as part of this source audit. The current generation entrypoint has now been collected and matches the archived source. A separate generation environment still needs runtime verification.
