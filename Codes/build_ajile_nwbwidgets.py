"""Build the NWBWidgets compatibility wheel used by the AJILE12 dashboard."""

import argparse
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile


COMMIT = "cf8784e42940293b15a32c601e24ada08b432531"
SOURCE_URL = f"https://codeload.github.com/NeurodataWithoutBorders/nwb-jupyter-widgets/zip/{COMMIT}"
SOURCE_SHA256 = "15c94544caa5bce6527bf8a9ee8e5539a2500efe4944fc18fbd6bd2b9faf9d9c"
VERSION = "0.7.0+ajile.1"


def replace_once(path: Path, old: str, new: str) -> None:
    source = path.read_text(encoding="utf-8")
    if source.count(old) != 1:
        raise ValueError(f"Unexpected upstream source in {path.name}")
    path.write_text(source.replace(old, new), encoding="utf-8")


def patch_source(root: Path) -> None:
    package = root / "nwbwidgets"
    # The AJILE widgets use individual modules. Load the generic viewer only
    # when requested so its legacy intracellular extension is not imported here.
    replace_once(
        package / "__init__.py",
        "from .view import nwb2widget, default_neurodata_vis_spec\n",
        "",
    )
    with (package / "__init__.py").open("a", encoding="utf-8") as init:
        init.write(
            '\n\ndef __getattr__(name):\n'
            '    if name in {"nwb2widget", "default_neurodata_vis_spec"}:\n'
            '        from . import view\n\n'
            '        return getattr(view, name)\n'
            '    raise AttributeError(name)\n'
        )
    replace_once(package / "base.py", "from nwbwidgets import view\n", "")
    replace_once(package / "base.py", "view.nwb2widget(", "nwb2widget(")
    replace_once(package / "brains.py", "np.float)", "(float, np.floating))")
    replace_once(
        package / "controllers/group_and_sort_controllers.py",
        "== np.float:",
        "== float:",
    )
    replace_once(package / "version.py", '"0.7.0"', f'"{VERSION}"')

    setup = root / "setup.py"
    replace_once(
        setup,
        "    install_requires=[",
        "    install_requires=[\n"
        "        'anywidget==0.11.0', 'ipysheet==0.7.0', 'trimesh==5.2.0',\n"
        "        'h5py', 'hdmf', 'ipython', 'ipywidgets>=8', 'matplotlib',\n"
        "        'nilearn', 'numpy', 'pandas', 'plotly>=6', 'pynwb', 'scipy', 'tqdm',\n"
        "    ],\n"
        "    extras_require={'full': [",
    )
    replace_once(setup, "'trimesh'],", "'trimesh']},")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel_dir", type=Path, help="Directory for the built wheel")
    parser.add_argument("--source-archive", type=Path, help="Use a cached upstream ZIP")
    args = parser.parse_args()

    with TemporaryDirectory(prefix="ajile-nwbwidgets-") as directory:
        staging = Path(directory)
        archive_path = args.source_archive
        if archive_path is None:
            archive_path = staging / "upstream.zip"
            with urlopen(SOURCE_URL, timeout=30) as response:
                archive_path.write_bytes(response.read())
        if sha256(archive_path.read_bytes()).hexdigest() != SOURCE_SHA256:
            raise ValueError("Unexpected SHA-256 for the upstream NWBWidgets archive")
        with ZipFile(archive_path) as archive:
            archive.extractall(staging)

        (setup,) = staging.glob("*/setup.py")
        patch_source(setup.parent)
        subprocess.run(
            [
                sys.executable, "-m", "pip", "wheel", "--no-index", "--no-deps",
                "--no-build-isolation", "--wheel-dir", str(args.wheel_dir), str(setup.parent),
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
