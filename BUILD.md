# Building SkyTrAIner from source

Teachers do not need this page: they download the ready-made zip from the
Releases page. This is for anyone who wants to change the app or build the
exe themselves.

## Windows, the easy way

1. Install Python 3.12 from python.org and tick "Add python.exe to PATH"
   in the installer.
2. Download this repository (Code, Download ZIP) and unzip it.
3. Double-click `scripts\setup_windows.bat`. It makes a `.venv` folder and
   installs everything. Allow 10 minutes.
4. Double-click `BUILD_EXE.bat`. It
   - adds the MediaPipe hand detector (the app learns from its hand keypoints),
   - packs the app with PyInstaller,
   - starts the packed exe in self-test mode,
   - makes `release\SkyTrAIner_Windows.zip`.

   It should end with `ALL GOOD`. The log is `reports\build_log.txt`.

## Running the app without building

```
python -m venv .venv
.venv\Scripts\activate          (macOS/Linux: source .venv/bin/activate)
pip install -e ".[app,dev]"
python -m tello_gesture.app
pytest
```

The hand detector is downloaded on first use. `TG_LANG=en` starts the app
in English, `TG_FAKE_CAMERA=1` without a camera.

## Reproducing the evaluation

`FETCH_IMAGES.bat` downloads the HaGRID v2 pictures listed in
`evaluation/hagrid_manifest.json` (about 6 GB, only the files needed).
The evaluation needs the extra packages
`pip install -e ".[eval]" torch torchvision onnx`. `RUN_EVAL.bat` computes the
image features (MobileNetV2), then `RUN_ALL_FOR_PAPER.bat` runs the benchmark
with image features, computes the hand keypoints, runs the benchmark with
keypoints (the app's method) and builds the exe. Results are in
`evaluation/results/`, logs in `reports/`. HaGRID v2 is not
redistributed here; it is downloaded from its authors' public release.
