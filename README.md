# UnrealPy examples

Four Unreal scenes use Python packages during gameplay. Run them in the editor or a packaged Windows or Linux game with [UnrealPy](https://unrealpy.canestudios.xyz/).

| Example | Python package | What it does |
|---|---|---|
| [Security camera](Content/Python/unrealpy/examples/security_camera/README.md) | OpenCV | A camera in the level watches the room through OpenCV: motion detection, tracking, an alarm |
| [Enemies that learn](Content/Python/unrealpy/examples/learning_enemies/README.md) | PyTorch | Drones trained by a small network while you play: within a minute they dodge |
| [Live playtest analytics](Content/Python/unrealpy/examples/live_analytics/README.md) | pandas + matplotlib + NumPy | Autopiloted playtesters run a level; heatmaps and charts show where they walk and die |
| [GPU fluid](Content/Python/unrealpy/examples/fluid/README.md) | NVIDIA Warp | A fluid simulated by Python GPU kernels, pushing mannequins around a tank |

| OpenCV | PyTorch |
|---|---|
| ![Security camera](docs/images/security_camera.gif) | ![Enemies that learn](docs/images/learning_enemies.gif) |
| **pandas + matplotlib** | **NVIDIA Warp** |
| ![Live playtest analytics](docs/images/live_analytics.gif) | ![GPU fluid](docs/images/fluid.gif) |

[Watch the packaged examples](https://unrealpy.canestudios.xyz/docs/examples/packages/) or read [a full game written in Python](https://github.com/canestudios/unrealpy-freedoom).

## Requirements

- Unreal Engine 5.9 on Windows or Linux x86-64, with mannequin template content. The fluid scene also needs an
  NVIDIA GPU.
- [UnrealPy for UE 5.9](Plugins/README.md) and [uv](https://docs.astral.sh/uv/).

## Set up

1. Open `UnrealPyExamples.uproject` with UnrealPy installed. First start needs internet to set up Python. Close the editor when setup finishes.
2. In the project folder, install the dependency group for the scene you want. For the camera, run `uv sync --locked --group vision`.

   | Example | Group | Packages |
   |---|---|---|
   | security_camera | `vision` | `opencv-python-headless` |
   | learning_enemies | `learning` | `torch` (the CPU build, from the PyTorch index) |
   | live_analytics | `analytics` | `pandas`, `matplotlib` |
   | fluid | `fluid` | `warp-lang` |

   A sync removes the scene groups it does not name, so name every scene you want to keep. If you change
   `pyproject.toml` or `uv.lock`, run the group sync again.
3. [Install the `unrealpy` command from your copy of UnrealPy](https://unrealpy.canestudios.xyz/docs/reference/cli/#install-the-command). The fluid scene and packaging use it. It can also do step 1 without opening the editor: run `unrealpy env` and `unrealpy stubs` in the project folder.

The project's `Content/Python/unrealpy` folder holds the Python that UnrealPy runs and ships, including the
`examples` package. Run `unrealpy env` to refresh an existing project environment so the command-line
examples use that path too.
The project's configuration does the rest: `Config/DefaultUnrealPy.ini` loads the examples' classes
(`+ClassPackages=examples`) and ships the fluid's kernels as source (Warp reads them); `Config/DefaultEngine.ini`
turns on Lumen and the mesh distance fields it traces; `Config/DefaultGame.ini` cooks the folders the examples
fill at their first run: Epic's mannequins, copied from the engine's own third-person template
(`Content/Python/unrealpy/examples/mannequins.py`; the repository ships no Unreal assets), and the fluid's materials
(`Content/Python/editor/fluid_assets.py`).

## Run an example

**Play it.** Copy the mannequins from the engine template, then launch the security camera in a game window. Adjust the engine path for your installation. Watch the guards and intruder move through the camera’s view.

```powershell
uv run --no-sync python -m examples.mannequins
$editor = "C:\Program Files\Epic Games\UE_5.9\Engine\Binaries\Win64\UnrealEditor.exe"
& $editor (Resolve-Path UnrealPyExamples.uproject).Path -game -windowed -UnrealPyRun=examples.security_camera.game:play -UnrealPyKeepAlive
```

On Linux:

```sh
uv run --no-sync python -m examples.mannequins
editor=<UE>/Engine/Binaries/Linux/UnrealEditor
"$editor" "$PWD/UnrealPyExamples.uproject" -game -windowed -UnrealPyRun=examples.security_camera.game:play -UnrealPyKeepAlive
```

For another scene, replace `security_camera` with its folder name and sync its dependency group. Before playing the fluid scene for the first time, run `unrealpy run --editor Content/Python/editor/fluid_assets.py:main` to create its materials.

**Record it.** Each example has one command that plays it in a headless editor (no window) and saves a clip and
a screenshot under `Saved/`, from the project folder:

    uv run --no-sync python -m examples.security_camera.demo
    uv run --no-sync python -m examples.learning_enemies.demo
    uv run --no-sync python -m examples.live_analytics.demo
    uv run --no-sync python -m examples.fluid.demo

and the same in a packaged Development build, after packaging with the example's group:

    unrealpy package --group vision
    uv run --no-sync python -m examples.security_camera.demo --packaged

The recording scripts draw their title cards with the `media` group, which is part of `dev` and so in every sync, and download FFmpeg on demand. If the plugin is installed inside the project, they can also find its CLI there.

## Tests

The examples' engine-free parts (the rules, the summaries, the kernels on Warp's CPU device, the pictures)
have unit tests, which run on UnrealPy's engine-less fake of the `ue` module (from `Plugins/UnrealPy`, with the
type stubs the editor wrote at its first start, or `unrealpy stubs`):

    uv sync --group dev --group vision --group learning --group analytics --group fluid
    uv run --no-sync pytest

## Licences

Cane Studios’ example code and documentation use the [MIT License](LICENSE). UnrealPy, Unreal Engine, template assets and dependencies keep their own licences. [Contact Cane Studios](mailto:contact@canestudios.xyz).

| Package | Licence | Used by |
|---|---|---|
| NumPy | BSD-3-Clause | all |
| `opencv-python-headless` (OpenCV) | Apache-2.0 (the wheel bundles FFmpeg, LGPL-2.1) | security_camera |
| PyTorch (`torch`) | BSD-3-Clause | learning_enemies |
| pandas | BSD-3-Clause | live_analytics |
| matplotlib | matplotlib licence (PSF-style, permissive) | live_analytics, the demo scripts |
| NVIDIA Warp (`warp-lang`) | Apache-2.0 | fluid |
| `imageio-ffmpeg` (ffmpeg binary, demo scripts only) | BSD-2-Clause (wrapper); ffmpeg LGPL/GPL build | the demo scripts |
| UE5 mannequins (engine template content) | Unreal Engine EULA: usable in Unreal Engine projects; not redistributed here | all |
