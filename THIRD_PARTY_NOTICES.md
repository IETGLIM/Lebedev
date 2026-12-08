# Third-party notices

## Pixelift cleanup design reference

The conservative scratch-analysis changes in Heritage Restore's working v11
branch are independently implemented with OpenCV/NumPy, informed by the
multi-directional, side-surface-consistency and local-density ideas documented
in the following project:

- Project: https://github.com/eman003/pixelift
- Referenced source: pixelift/core/restoration/cleanup.py
- Copyright: Pixelift contributors, 2026
- Project licence: MIT (see the upstream LICENSE file)

No Pixelift Python package or PyTorch runtime is imported by Heritage Restore.
This notice records the source of the design reference and does not relicense
any third-party model weights.

## Existing model and checkpoint licences

Heritage Restore's application licence does not override the separate terms of
pretrained weights. In particular, review the exact versions of CodeFormer,
InsightFace/SCRFD, GFPGAN, DDColor, DeOldify and Real-ESRGAN before redistributing
a bundled executable or model archive. Keep model-specific notices alongside
any downloaded weights and do not bundle a checkpoint whose redistribution
terms are unclear.
