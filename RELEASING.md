# Releasing skselect

## Private distribution

The `main` workflow checks formatting, types, the full test suite, documented examples, benchmark records, distributions and offline links. It installs the wheel without extras on Python 3.12 through 3.15. The full development environment uses the version in `.python-version`. Keep the tests and package build on a remote runner.

A successful private main-branch run updates the `docs` branch with browsable Markdown and a complete static HTML tree. Read `source-revision.txt` on that branch to identify the exact source commit. The deployment uses ordinary fast-forward Git pushes. No public Pages site is involved. See [GitHub's private Pages requirements](https://docs.github.com/en/enterprise-cloud@latest/pages/getting-started-with-github-pages/changing-the-visibility-of-your-github-pages-site).

1. Update the version in `pyproject.toml` and `src/skselect/__init__.py`, refresh `uv.lock` and add release notes to `CHANGELOG.md`.
2. If selection behavior changes, rerun `benchmarks/run_benchmark.py` and `examples/real_data.py --dataset all --output benchmarks/results/real_data.json` on a remote machine. Run `python tools/benchmark_tables.py`, check the updated tables and prose, and commit the records together.
3. Push to `main` and wait for all checks. Verify that the private documentation branch identifies the intended revision.
4. Create an annotated tag matching the package version, such as `v0.1.0`, at that revision. Push that tag. The tag workflow reruns checks, verifies the tag and attaches the wheel, source distribution, offline site and checksums to the private release.
5. Download all four assets to an empty directory. Run `sha256sum --check SHA256SUMS` or `shasum -a 256 -c SHA256SUMS`. Extract `skselect-docs.zip` and open `index.html`. Install the downloaded wheel directly with `python -m pip install ./skselect-*.whl`.

## Optional public PyPI publication

The [manual workflow](.github/workflows/pypi.yml) has no push or release trigger. By default it verifies an existing release and makes no public upload. Run it from `main` with an existing tag and leave `publish` disabled to repeat the preflight.

Publishing to PyPI makes both the wheel and the source archive publicly downloadable. Only after a separate decision to release publicly:

1. Review the distribution contents, public README links, license and project-name availability.
2. Configure a [PyPI Trusted Publisher](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/) with the correct repository owner, repository `skselect`, workflow `pypi.yml` and environment `pypi`. Use a pending publisher for a new project. No long-lived API token is required.
3. Configure the GitHub `pypi` environment and approval rules appropriate to the repository. Set the repository variable `SKSELECT_ENABLE_PYPI` to `true`.
4. Run the workflow manually from `main`, choose the release tag and explicitly enable `publish`. Only the two verified Python distributions enter the publishing job. Reset the repository variable after publishing.
