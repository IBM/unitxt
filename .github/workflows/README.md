# CI workflows

## Why the runner image is pinned

Every job here sets `runs-on: ubuntu-24.04` rather than `ubuntu-latest`.

On 2026-11-05, GitHub moved the `ubuntu-latest` label to Ubuntu 26.04. That
broke five workflows at once, in two different ways:

1. **Python 3.8 and 3.9 are not available on the 26.04 image.** Jobs pinned to
   those versions failed during `actions/setup-python` with:

   ```
   The version '3.9' with architecture 'x64' was not found for Ubuntu 26.04.
   ```

   This hit `quality` (3.9), `docs` (3.8), `consistency` (3.9), `hub` (3.9) and
   `helm` (3.9). The authoritative list of which image ships which version is
   [actions/python-versions](https://raw.githubusercontent.com/actions/python-versions/main/versions-manifest.json).

2. **The 26.04 toolchain cannot build `pytrec-eval`.** Jobs on Python 3.10
   installed fine, then failed building the C extension, because a newer GCC
   rejects what the vendored `trec_eval` sources do:

   ```
   error: Failed to build `pytrec-eval==0.5`
   trec_eval-9.0.8/form_prefs_counts.c:818:12: error: passing argument 4 of
   'qsort' from incompatible pointer type [-Wincompatible-pointer-types]
   ```

   This hit `unittests`, `eager`, `performance`, `preparation` and the other
   3.10 jobs.

Note that `quality`'s failure output says the problem is "likely due to not
using pre-commit hooks". That message is misleading: the job prints it on any
failure, and in this case `setup-python` failed before pre-commit ever ran.

## Changing the pin

`pyproject.toml` declares `requires-python = ">=3.8"`, so CI deliberately still
tests 3.8 and 3.9. Moving the Python pins forward to satisfy a newer image
would quietly drop coverage for versions the package still claims to support —
pin the image instead, or drop the old versions from `requires-python` as a
separate, deliberate decision.

Before moving to a newer image, check that:

- the image ships every Python version these workflows pin, and
- `pytrec-eval` builds on it (or the dependency has been updated or dropped).

## HELM integration uses the checkout

The HELM job runs Python 3.10 with HELM 0.5.16, whose Unitxt adapter calls
`unitxt.load_dataset` and `unitxt.evaluate`. Unitxt is installed in editable mode
from the checkout so the integration exercises the PR's code and catalog.
Python 3.9 selects HELM 0.5.9, which instead downloads the published
`unitxt/data` script from Hugging Face and can fail on incompatibilities already
fixed in this repository.

HELM is pinned to keep this external integration reproducible. When updating it,
run `utils/run_helm.sh` with the new version. The other jobs retain coverage for
Unitxt's older supported Python versions. CPU PyTorch wheels avoid installing
CUDA libraries on the CPU-only runner.

## Diagnosing the internal `LLMEvalKit` install

`unittests`, `eager`, `preparation` and `examples` install the internal
`MLT/LLMEvalKit` package from IBM GHES over SSH, via
`.github/actions/install-internal-pip`. That step depends on three things
outside this repository: the `LLMEVALKIT_SSH_KEY` secret, network reachability
of `github.ibm.com:22` from a GitHub-hosted runner, and the health of
`LLMEvalKit` itself.

GitHub masks the step's output because it carries a secret, so a failure used to
surface as nothing but `Process completed with exit code 1`, with every cause
looking alike. The action now checks each precondition separately and emits a
distinct `::error` annotation, so the cause is visible in the job summary
without reading the log:

| Annotation | Meaning | Where to look |
| --- | --- | --- |
| `Internal install skipped` (notice, step passes) | No secret available — a fork or Dependabot run | Expected; metrics needing the package raise a clear error if used |
| `Malformed SSH key` | The secret is not a usable OpenSSH private key | Re-set `LLMEVALKIT_SSH_KEY`, including the `BEGIN`/`END` lines |
| `GHES unreachable, install skipped` (warning, step passes) | `github.ibm.com:22` did not answer within 15s | GHES availability or runner egress — **not** the code under test |
| `SSH key rejected` | The host refused the deploy key | Key expired, revoked, or no longer authorised for the repo |
| `Internal install failed` | Host and credential are fine; pip failed | A packaging/dependency problem inside `LLMEvalKit` |
| `pydantic pin failed` | Package installed, but `pydantic==2.11.3` would not | A conflicting requirement pulled in by another package |

An unreachable host does **not** fail the job. A GHES outage is someone else's
infrastructure, and failing on it blocks every pull request in the repository on
something no pull request can fix — which is exactly what happened on
2026-11-07, when `github.ibm.com` became unroutable from GitHub-hosted runners
and took down `unittests`, `eager` and all ten `preparation` shards on `main`
and on every open PR at once.

So the install warns and skips instead, and the jobs carry on. The tests that
need the package already skip themselves when it is absent, via
`requires_llmevalkit` in `tests/library/test_metrics.py`, so the suite stays
green and simply covers less. The example runner also reports the two
`evaluate_tool_calling_with_reflection*.py` examples as skipped when
`llmevalkit` is absent, and runs them normally when it is installed.
The trade is deliberate and worth knowing about:
**a green run does not by itself prove the `llmevalkit` metrics were
exercised.** Check the job for a `GHES unreachable, install skipped` warning, or
the test output for skipped `Reflection*` tests, when that matters.

A malformed or rejected key still fails the job, because those are
misconfigurations in this repository rather than outages, and silently skipping
them would hide a broken secret indefinitely.

Catalog preparation writes the two reflection metric definitions without
initializing their optional runtime. Loading those entries for evaluation still
checks for `llmevalkit`; the dedicated library tests exercise them when it is
installed.

Note that a successful `ssh -T git@<host>` exits non-zero and prints a greeting,
so the auth check matches that message rather than the exit status, and pins
itself to the deploy key with `-i`/`IdentitiesOnly=yes` so no other key can
answer for it.
