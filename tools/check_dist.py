"""Check Python release contents and reject a tag/version mismatch."""

import os
import tarfile
import tomllib
from email.parser import BytesParser
from pathlib import Path
from zipfile import ZipFile

import skselect

root = Path(__file__).resolve().parents[1]
project = tomllib.loads((root / "pyproject.toml").read_text())["project"]
version = project["version"]
assert skselect.__version__ == version
assert f"## {version}" in (root / "CHANGELOG.md").read_text().splitlines()
if os.getenv("GITHUB_REF_TYPE") == "tag":
    assert os.environ["GITHUB_REF_NAME"] == f"v{version}", (
        "Tag must match package version"
    )

dist = root / "dist"
(wheel,) = dist.glob("*.whl")
(sdist,) = dist.glob("*.tar.gz")
assert wheel.name == f"skselect-{version}-py3-none-any.whl"
assert sdist.name == f"skselect-{version}.tar.gz"
expected = {
    p.relative_to(root / "src").as_posix()
    for p in (root / "src/skselect").iterdir()
    if p.suffix in {".py", ".typed"}
}
assert "skselect/py.typed" in expected
with ZipFile(wheel) as archive:
    names = set(archive.namelist())
    assert expected == {
        x for x in names if ".dist-info/" not in x and not x.endswith("/")
    }
    assert any(p.endswith("licenses/LICENSE") for p in names)
    meta = BytesParser().parsebytes(
        archive.read(f"skselect-{version}.dist-info/METADATA")
    )
    assert meta["Name"] == "skselect" and meta["Version"] == version
    assert meta["Requires-Python"] == project["requires-python"]
    for filename in expected:
        assert archive.read(filename) == (root / "src" / filename).read_bytes()

with tarfile.open(sdist) as archive:
    expected_src = {"src/" + name for name in expected}
    files = {m.name.partition("/")[2] for m in archive if m.isfile()}
    # uv_build may include the original manifest alongside the normalized one.
    if "pyproject.toml.orig" in files:
        original = archive.extractfile(f"skselect-{version}/pyproject.toml.orig")
        assert original and original.read() == (root / "pyproject.toml").read_bytes()
        files.remove("pyproject.toml.orig")
    assert files == expected_src | {
        "PKG-INFO",
        "pyproject.toml",
        "README.md",
        "LICENSE",
    }, files

print(f"Verified {wheel.name} and {sdist.name}")
