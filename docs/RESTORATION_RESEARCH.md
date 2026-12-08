# Restoration model research (8 December 2026)

This document records candidate components for Heritage Restore. It does not mean
that every candidate is integrated or that a model has passed quality tests on
our family photographs. Code licences and model-weight licences must be checked
separately before redistributing a PyInstaller build.

## Design constraints

- Windows desktop app, Python, PyInstaller and the existing CustomTkinter UI.
- Local inference is the default. No scan is uploaded to a third-party service.
- No required account, paid API, subscription or metered GPU service.
- The app must support offline model installation because access to individual
  hosting providers can vary by country, ISP and time.
- A family-photo workflow must prefer identity and original detail over
  aggressive generative completion.

## Candidates

### 1. Microsoft — Bringing Old Photos Back to Life

Repository: https://github.com/microsoft/Bringing-Old-Photos-Back-to-Life

Why it matters:
- It is specifically trained for old-photo restoration, rather than generic
  image enhancement.
- Its published workflow separates scratch detection, global restoration and
  face enhancement.
- The README documents a scratched-photo mode (--with_scratch), a
  high-resolution mode (--HR) and CPU selection (--GPU -1).
- The repository states that its code and pretrained model are MIT licensed.

Risks:
- GitHub marked the repository archived on 3 October 2026; it is read-only.
- Its README describes a research-oriented PyTorch setup tested on Ubuntu with
  NVIDIA GPUs. It is not a drop-in Windows/ONNX library.
- The pretrained files use separate download locations. Their reachability
  from the target Russian network must be tested; offline import is required.

Decision: top quality-benchmark candidate. First run it in an isolated
environment against the two supplied scans and save every intermediate output.
Do not embed its legacy dependencies into Heritage Restore until reproducible.

### 2. LaMa — large-mask inpainting

Repository: https://github.com/advimman/lama

LaMa is a useful inpainting backend once a trustworthy defect mask exists.
It is not a scratch detector. It should receive only selected damaged regions,
and its output must be composited back strictly inside the mask. Keep faces,
hands, clothing patterns and important objects protected unless an operator
explicitly approves a reconstruction.

The upstream repository uses Apache-2.0. Verify the provenance and licence of
the exact checkpoint and any converted/quantized derivative before packaging.

Decision: first inpainting backend to benchmark after mask quality is solved.

### 3. Pixelift — a useful recent engineering reference

Repository: https://github.com/eman003/pixelift

Pixelift is a local-first Ubuntu application with a restoration pipeline and
unit tests. Its application code is MIT licensed. It is not a Windows desktop
drop-in, but its source is valuable for studying the way it assembles existing
models and conventional cleanup.

Particularly useful ideas in pixelift/core/restoration/cleanup.py:
- Scratch candidates are checked in multiple orientations.
- The algorithm compares the image surface on opposite sides of a line, helping
  distinguish a scratch lying on a continuous surface from a real object edge.
- A local-density gate suppresses detections in dense texture such as fabric,
  patterns and foliage.
- Bright and dark lines use different thresholds because dark lines are more
  likely to be real structures.
- Its mono detector predicts a single tint as a function of luminance and
  measures the residual chroma. This is more robust than comparing mean RGB
  channel differences.

The v11 working branch adapts these two analysis ideas to OpenCV/NumPy; it does
not import Pixelift or its PyTorch runtime.

Decision: retain as an engineering reference and benchmark our adapted
detectors against its test philosophy. Do not copy its Ubuntu GUI into this app.

### 4. Macolorize — useful model and safety reference, not a Windows package

Repository: https://github.com/tpenzkofer/Macolorize

This is a local-only native macOS application. Its MIT application licence is
separate from the model licences. Its THIRD_PARTY_LICENSES.md documents
DDColor, LaMa, GFPGAN, Real-ESRGAN, DRUNet and a ScratchNet derived from
Microsoft's old-photo scratch detector.

A very important engineering choice: automatic scratch repainting is marked
experimental and off by default because it can confuse film grain or texture
with defects. Its inpainting stage composites model output only inside the
damage mask and works on tiles around the mask bounding box.

Decision: borrow the conservative defaults, mask-only compositing, tile
processing and explicit model notices. The Swift/Core ML implementation itself
is not directly reusable in the Windows Python app.

### 5. PowerPaint — optional generative inpainting

Repository: https://github.com/open-mmlab/PowerPaint

The repository code is MIT licensed. PowerPaint is a useful candidate for
shape-guided or text-guided filling of selected missing regions. The exact
checkpoint and any base-model terms still need their own licence review.

Risk: generative inpainting creates plausible pixels, not recovered historical
evidence. It should never rewrite faces or meaningful objects automatically.

Decision: experimental branch only, after automatic masks and identity
protection are in place.

### 6. PhotoRegen — Windows diffusion experiment

Repository: https://github.com/feckom/PhotoRegen

The application wrapper is MIT licensed, but its README describes a Windows 11,
NVIDIA/CUDA-oriented image-to-image workflow based on large diffusion models.
Each downloaded model has its own licence. The approach can rebuild an entire
image and may alter faces and object details at stronger denoise settings.

Decision: not the default archival pipeline. Useful only for an explicitly
labelled creative reconstruction mode, never as the identity-preserving result.

## Decisions for Heritage Restore

1. Keep local processing as the default; do not introduce a paid/cloud API.
2. Do not make Hugging Face or any single host mandatory for installation.
3. Add an offline model import path (folder or ZIP), SHA-256 verification,
   resumable downloads and multiple official mirrors where maintainers publish
   them. Never use unverified third-party repacks as silent fallbacks.
4. Benchmark Microsoft's complete restoration pipeline and its scratch model
   separately from LaMa. First identify whether the scratch mask is actually
   correct on both family scans.
5. Use LaMa only for regions selected by a high-confidence mask and composite
   the result only inside that mask.
6. Keep face restoration conservative and separate from global inpainting.
7. Ship a model manifest listing the source URL, exact revision, SHA-256,
   upstream licence, weight licence, attribution and redistribution status.

## Current limitation

No model in this research list has yet been integrated into the v11 branch as
the primary learned scratch detector or global restoration backend. The current
branch is a safety/foundation patch. A candidate becomes a production dependency
only after local reproducible tests on the supplied photographs, a broader
test set, Windows packaging checks and licence verification.
