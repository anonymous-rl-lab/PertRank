# Profile reliability weighting software

From the repository root, install both Python interfaces with `python -m pip install .`. With NumPy, SciPy, pandas and the build tools already installed, the numerical examples also run with `python -m pip install --no-build-isolation --no-deps .`. The AnnData interface requires the additional anndata dependency declared in pyproject.toml.

The `pertrank` package supplies reliability weighting for a specified gene or program. The `pertrank_decisions` package supplies the fixed-panel allocation and ranking implementation. The software version used for the article is `0.2.0+v35`.

Run the example on retained Replogle K562 and primary T-cell statistics from the repository root:

```bash
python -B Data_S2/examples/single_stage_fixtures.py --output single_stage_fixtures.json
```

Each fixture includes candidate identities, selected query effects, full-profile statistics, and source metadata. The example checks both weighting rules and the number of nominations on the original candidate pools. The full publication workflows and their environment are described in the repository README. The software distribution notice is supplied in `Data_S2/LICENSE`.
