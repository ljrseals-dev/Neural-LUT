# Neural LUT

A small neural network learns a colour grade from before-and-after pixels and saves it as a 33-point
`.cube` LUT for video.

| Folder | Use it to |
|---|---|
| `skill/` | Train on your own frame pairs (Python) and apply a LUT to video. Also a Claude skill. |
| `cpp/` | Train in C++23 on a large JSON Lines file, such as samples from MIT-Adobe FiveK. |

## Needs
Linux, Python 3, ffmpeg. `skill/`: numpy, Pillow. `cpp/`: GCC 13+, plus `datasets`, numpy, Pillow to fetch data.

## Your own look
    cd skill
    python3 scripts/neural_lut.py train before after look.cube   # matching file names in both folders
    python3 scripts/neural_lut.py video in.mp4 look.cube out.mp4

## Public data
    cd cpp
    pip install datasets pillow numpy
    python3 fetch.py --images 200     # writes pairs.jsonl; expect a download of several GB
    make
    ./lut_train pairs.jsonl look.cube
Apply that LUT with the `video` command above.

## Reading the result
Both trainers print `held-out error` and `no-change error`. Use the LUT only if the first is clearly lower,
and look at the footage yourself. Hold out frames from a different shot.

## Limits
- A LUT cannot colorize black-and-white film: equal greys get equal colours. Colorize first, then grade.
- One LUT applies the same change to every frame; it does not remove flicker already in the footage.
- `--desqueeze 2` is only for sources known to be squeezed Superscope. A 2.00:1 frame proves nothing.
- FiveK is offered for research under its own licences. Read them before commercial use.
- Standalone: not wired into Neural-LUT-Predictor or cinematic-colorization.

## Tests
    (cd skill/scripts && python3 test_neural_lut.py)
    make -C cpp test
Tested on synthetic data only; the FiveK download and training have not been run.
