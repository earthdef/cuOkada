# conda-forge recipe

The recipe to submit to [conda-forge/staged-recipes](https://github.com/conda-forge/staged-recipes)
(as `recipes/cuokada/recipe.yaml`), and later maintained in the `cuokada-feedstock`. It builds
from a tagged release; the variants (cpu, and cuda for the CUDA versions in the conda-forge
global pinning) are defined by conda-forge.

For each release:

1. tag the release, e.g., `git tag v0.1.0 && git push origin v0.1.0`;
2. update `version` in `recipe.yaml` (the same as `project(... VERSION ...)` in CMakeLists.txt
   and `version` in pyproject.toml);
3. update `sha256` with
   `curl -sL https://github.com/earthdef/cuOkada/archive/refs/tags/v<version>.tar.gz | sha256sum`.

Apart from its source, the recipe is the same as *../recipe*, which builds the packages locally
from the source tree.
