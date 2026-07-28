# Third-party notices

This private hosted worker does not redistribute model weights to customers.

- ReconViaGen core at `f6720923260927333e22761fa722144d214733d9`: MIT.
  Bundled `extensions/`, `wheels/`, demos, and refinement code are not copied.
- Microsoft TRELLIS core: MIT. Modified FlexiCubes files retain Apache-2.0
  notices. Separately licensed differentiable renderers are excluded.
- Depth Anything 3 code and `depth-anything/DA3-BASE`: Apache-2.0.
- MapAnything code and `facebook/map-anything-apache`: Apache-2.0.
- DINOv2 inference code and `dinov2_vitg14` weights: Apache-2.0. The source
  revision and the 4.3 GiB weight hash are locked separately because the
  Apache MapAnything checkpoint does not contain this encoder.
- UniCeption `0.1.7`, used by MapAnything inference: BSD-3-Clause. Optional
  dependencies and external model loaders are not installed or copied.
- `jaxtyping` `0.3.11`: MIT; `wadler-lindig` `0.1.7`: Apache-2.0.
- `ZhengPeng7/BiRefNet`: MIT; copyright 2024 ZhengPeng. Its verbatim MIT
  notice is retained even though the pinned Hugging Face snapshot omits a
  standalone `LICENSE` file.
- OpenCV's Linux wheel redistributes FFmpeg under LGPL-2.1; its complete
  `LICENSE-3RD-PARTY.txt` must remain with any internally copied wheel or image.
- Stable-X VGGT models listed in `licenses/models.lock.json`: commercially
  cleared by the repository owner; exact revisions remain locked.

The complete machine-readable inventory is `licenses/components.json` and
`licenses/models.lock.json`. This engineering record is not legal advice.

Verbatim license texts and the separate modified-FlexiCubes notice are retained
under `licenses/upstream/` and copied into every sanitized runtime's `LICENSES/`
directory. Package-level notices and hashes are listed in
`licenses/python-runtime.lock.json`.
