# Where the agent writes and runs code: no network, no keys, no package newer than a week when it was chosen.
FROM python@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76
RUN pip install --no-cache-dir --root-user-action=ignore uv==0.9.1
RUN uv pip install --system --no-cache --exclude-newer 2026-12-19T00:00:00Z numpy scipy pandas scikit-learn pytest filelock typing-extensions setuptools sympy networkx jinja2 fsspec
# The CPU build has no date in its index: a fixed version from October 2026, without its extra packages
RUN uv pip install --system --no-cache --no-deps --index-url https://download.pytorch.org/whl/cpu torch==2.15.0
USER 65534:65534
WORKDIR /work
