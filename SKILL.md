---
name: neural-lut-grade
description: Learn a colour grade from before/after frames with a small neural network, bake it to a .cube LUT, and apply it to video, with explicit Superscope de-squeeze. Use for neural LUTs, matching a film look, grading colorized footage, or reducing grade drift between frames.
compatibility: Python 3, numpy, Pillow; ffmpeg for video.
---

# Neural LUT grade

A LUT maps each input colour to one output colour. It **cannot colorize black-and-white film**:
equal greys always get the same colour. Colorize first (for example with DeOldify), then grade.
The same LUT on every frame adds no grade flicker; it does not remove flicker already there.

1. Make pairs: frames in `before/`, the same frames graded in `after/`, with matching file names.
2. `python3 scripts/neural_lut.py train before after look.cube`
   The last pair (by name) is held out. Use it from a different shot, and accept the LUT only if
   `held-out error` is clearly below `no-change error`.
3. `python3 scripts/neural_lut.py video in.mp4 look.cube out.mp4`
4. Superscope: add `--desqueeze 2` only for a source known to be squeezed. A 2.00:1 frame does not
   prove Superscope, so the script never guesses.
