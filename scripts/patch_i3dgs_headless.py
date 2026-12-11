"""Defer optional GUI imports until a viewer is requested; training is unchanged."""
from pathlib import Path

path=Path(__file__).resolve().parents[1]/'vendor/i3dgs/train.py'
s=path.read_text()
old='from gaussianviewer import GaussianViewer\nfrom graphdecoviewer.types import ViewerMode\n'
anchor='            viewer_mode = ViewerMode.SERVER if self.args.viewer_mode == "server" else ViewerMode.LOCAL'
replacement='            from gaussianviewer import GaussianViewer\n            from graphdecoviewer.types import ViewerMode\n'+anchor
if old in s and anchor in s:
    s=s.replace(old,'').replace(anchor,replacement)
    path.write_text(s)
elif replacement not in s: raise RuntimeError('Unexpected viewer initialization code')
print('i3dgs headless mode no longer imports GUI dependencies')
