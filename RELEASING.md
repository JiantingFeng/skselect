# Developing and releasing skselect

## Set up a checkout

Clone [the repository](https://github.com/JiantingFeng/skselect). The application supports Python 3.12 and later. The development environment uses the Python version in `.python-version`. The lockfiles pin Python dependencies and documentation assets. The release toolchain uses uv 0.14.0 and Bun 1.5.0.

```bash
uv sync --locked --all-extras --all-groups
uv run --no-sync ruff check src tests benchmarks examples tools
uv run --no-sync ruff format --check src tests benchmarks examples tools
uv run --no-sync ty check src/skselect
uv run --no-sync mypy src/skselect
uv run --no-sync pytest -q -W error --cov=skselect --cov-fail-under=90
uv run --no-sync python examples/quickstart_demo.py
uv run --no-sync python examples/real_data.py
```

## Build and publish the documentation

```bash
uv run --no-sync python tools/build_docs.py
uv run --no-sync python tools/check_docs.py
```

The build reads Markdown and templates from `docs/`. It uses Bun to install the pinned browser assets and Zensical to generate the static site. Open `site/index.html` to preview the offline version. The same build exports Markdown for each page, `llms.txt`, `llms-full.txt` and the downloadable experiment records.

After checks pass on `main`, [CI](.github/workflows/ci.yml) updates the `docs` branch and deploys [GitHub Pages](https://jiantingfeng.github.io/skselect/). Set the repository's Pages source to **GitHub Actions**. Compare `source-revision.txt` to the published commit to verify a deployment.

## Refresh the evidence

When selection behavior changes, rerun the experiments and review the results before updating the documentation. The real-data commands download two public datasets. All output paths below are relative to the repository root.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
uv run --no-sync python benchmarks/run_benchmark.py
uv run --no-sync python examples/real_data.py --dataset all --output benchmarks/results/real_data.json
uv run --no-sync python examples/compare_gain.py --output benchmarks/results/gain_synthetic.json
uv run --no-sync python examples/compare_gain.py --real --output benchmarks/results/gain_real.json
uv run --no-sync python tools/benchmark_tables.py
```

Inspect the README, homepage, real-data guide and interpretation beside each generated table. Commit the records and prose together. The website build never launches a benchmark.

## Publish a GitHub release

1. Set the version in `pyproject.toml`, `src/skselect/__init__.py` and the README badge. Run `uv lock` and add a matching version heading to [CHANGELOG.md](CHANGELOG.md). The metadata test checks that the badge matches the version.
2. Build into an empty `dist/` directory with `uv build --no-sources`. Verify it with `uv run --no-sync python tools/check_dist.py` and `uvx twine check --strict dist/*.whl dist/*.tar.gz`.
3. Push to `main` and wait for CI and documentation deployment. Check the rendered README, project URLs, downloadable files and the site at small and large widths.
4. Create an annotated `vX.Y.Z` tag on that commit and push the tag. The tag workflow repeats the checks, installs the wheel on Python 3.12 through 3.15 and publishes the tested distributions, documentation ZIP and `SHA256SUMS`.
5. Download all four assets to an empty directory. Verify them with `sha256sum --check SHA256SUMS` or `shasum -a 256 -c SHA256SUMS`. Keep published versions immutable. Correct an existing distribution with a new version.

## Publish the verified files to PyPI

The [PyPI workflow](.github/workflows/pypi.yml) uses [Trusted Publishing](https://docs.pypi.org/trusted-publishers/using-a-publisher/). Register the repository owner, repository `skselect`, workflow `pypi.yml` and GitHub environment `pypi` with PyPI. A first release can use a [pending publisher](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/). No stored PyPI token is required.

Run **Publish to PyPI** from `main`. Enter the release tag and leave `publish` off for a preflight. The job verifies the public release, version and both SHA-256 checksums. To upload, rerun with `publish` enabled. The publishing job receives only the verified wheel and source distribution. It never rebuilds the package.

After publication, compare both PyPI digests with the release checksums and install the exact release in a clean environment. Run `python -I tools/smoke_wheel.py` with that environment's interpreter.
