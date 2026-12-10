# SkyTrAIner

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25064406.svg)](https://doi.org/10.5281/zenodo.25064406)

**Guide the drone with your hands.** Teach it, then fly it.

SkyTrAIner is a free classroom app in which students use artificial
intelligence to teach a drone to follow their hand gestures. A student
shows the laptop camera a fist for "up", a thumb for "turn left", any
movement they choose, and a few seconds later a low-cost DJI Tello
obeys them.

No coding. No installation. No internet in the classroom.

![The Teach step of SkyTrAIner](docs/teach.png)

**[Download for Windows](../../releases/latest)** · Ελληνικά και English · MIT licence

---

## For students: three steps

**1. Teach.** Pick a hand movement for each command (up, down, forward,
back, turn left, turn right) and one for "nothing". Hold the button and
show the movement to the camera. Each picture is an example. Twenty
examples per movement are enough. Press *Learn!* and the app trains your
own AI model in a few seconds.

**2. Test.** See what your model understands, live, and how sure it is.
Then take the test: the app asks for each movement and checks whether the
drone would really obey it. Movements that pass turn green. Movements that
fail turn red and tell you what they are mixed up with, so you know what
to fix: more examples, or a movement that looks less like the others.

**3. Fly.** Fly the virtual drone on screen first. When you are ready,
fly the real Tello. The drone only moves when it is sure, when it sees
your hand, and only with movements that passed your test.

| Test | Fly |
|---|---|
| ![Test step](docs/test.png) | ![Fly step](docs/fly.png) |

## What students learn

That an AI model is only as good as the examples it was given. That two
similar gestures confuse it. That a model trained on one person's hand
may not work for another's. That an AI that moves something in the real
world needs checks between "the model thinks" and "the drone does". They
learn all of this by doing, because the drone shows them.

## For teachers

**You need** a Windows 10 or 11 laptop with a camera and a DJI Tello
(the standard model is fine). No drone? The virtual drone works on its own.

**Setup, once per laptop**

1. Download `SkyTrAIner_Windows.zip` from the
   [latest release](../../releases/latest) and unzip it (right click,
   *Extract all*).
2. Open the `SkyTrAIner` folder and double-click `SkyTrAIner.exe`.
   If Windows says "Windows protected your PC", click *More info*, then
   *Run anyway*.
3. The first time you connect to the drone, Windows may ask about the
   firewall. Tick both boxes and click *Allow*.

**Each lesson:** switch on the Tello, connect the laptop to its
`TELLO-xxxxxx` Wi-Fi, open the app. That is all. A one-page instruction
sheet in Greek and English is inside the zip.

**Safety, built in and always on.**
The drone stays inside an invisible 4 × 4 m box and below 1.80 m. With a
low battery it can only land. Students cannot switch any check off;
teachers can change the limits from the gear icon. The big red **STOP**
button, or Space or Esc, switches the motors off at once on every screen.
Fly with propeller guards, never over heads, and keep an adult on STOP.

After a flight, *What happened?* shows every command, whether the drone
carried it out, and if not, why.

## Supported drones

SkyTrAIner is built for the low-cost DJI Tello, the drone many schools
already have (the standard model; the Tello EDU works too). We intend to
add more drones in the future, provided they can be controlled from a
computer through an openly documented SDK or API that accepts simple
movement commands (take off, land, move, turn), such as the Tello SDK.
The drone-specific code is kept in one small file
(`tello_gesture/drone.py`), so adding a drone means adding one class.
Suggestions are welcome in the issues.

## How it works

![How SkyTrAIner works](docs/how_it_works.png)

The training works like Google's Teachable Machine, but inside the app.
MediaPipe's hand detector, pre-trained and kept fixed, finds 21 points on
the hand in every camera frame, and the student sees these points drawn on
their hand. The app turns them into 42 numbers (positions relative to the
wrist) and trains a small network (one hidden layer of 100 units) on the
student's examples, in about a second.

Between the model and the drone sits a chain of checks. A command is sent
only when a hand is in view, the model is at least 70% sure, it sees the
same movement in 4 frames in a row, the movement passed the student's
test, and the move keeps the drone inside the safety box.

**Evaluation.** We replayed two-second camera streams of real people from
the HaGRID v2 dataset through the app's full decision rule, with the
student's test (179 adults with enough photos for 20 examples per
movement; the safety box is not part of this benchmark). With 20 examples
per movement and each person's own model, the first command is the
intended one in a median of 100% of streams (mean 98.7%) and a wrong one
in 0.4% (mean). In streams with a relaxed hand or no hand, 4.1% of streams
still gave a command (mean), mostly with a relaxed hand, and 25% of people
had at least one such command. Version 0.2 learned from MobileNetV2 image
features instead of keypoints; on the same streams and with the same rule
it gave the intended command in 66.8% (mean), which is why version 0.3
learns from keypoints. The scripts in `evaluation/` reproduce every number
(`python evaluation/run_benchmark.py` and `--features landmarks`).

## For developers

The app is Python (PySide6, MediaPipe, djitellopy); ONNX Runtime is used only by the evaluation.
Building the Windows exe from source is described in [BUILD.md](BUILD.md).
The code also has a command-line interface (`python -m tello_gesture`) and
a test suite (`pytest`).

```
tello_gesture/        the library and the app (tello_gesture/app)
evaluation/           the HaGRID v2 evaluation (per frame and streams)
scripts/              export of the image model, exe build
packaging/            teacher sheet, exe entry point
docs/                 pictures for this page
```

## Citation

A paper describing SkyTrAIner and its technical evaluation is in
preparation. Until then, please cite the software:

Sivenas, T. (2026). *SkyTrAIner: Guide the drone with your hands*
(Version 0.3.1) [Computer software]. Zenodo.
https://doi.org/10.5281/zenodo.25064406

## Author

Tryfon Sivenas, Department of Pedagogy and Primary Education, National and
Kapodistrian University of Athens, Greece.

Questions and bug reports: please open an issue.
