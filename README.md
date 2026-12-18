# Fed-scvi-tools

Federated training of [scvi-tools](https://docs.scvi-tools.org/) models with [Flower](https://flower.ai/).
Each institution keeps its single-cell data on its own machines. Only model weights are exchanged, and the
server combines them into a shared model.

The workflow has three Flower apps, run in this order:

| App | What it does |
|---|---|
| `federated_apps/harmonization` | finds the genes shared by all institutions and collects their batch and cell-type labels |
| `federated_apps/preprocessing` | federated quality control, normalisation and selection of highly variable genes |
| `federated_apps/training` | federated training of scVI, scANVI, totalVI and MultiVI |

The training app supports FedAvg, FedProx and FedAdam, and secure aggregation with SecAgg+ (off by default).
Each model architecture is defined in its own file (`federated_apps/training/app/task_<model>.py`) and listed in
`app/registry.py`. `scripts/train.py` runs federated training, with an Optuna search over the training settings
or with stored settings.

## Installation

```bash
conda env create -f fed-env.yaml
conda activate fed-env
```

## Usage

```bash
python scripts/pancreas/prepare_data.py                              # split the data into clients
python scripts/train.py --dataset pancreas --model scvi --mode pretuned --scenario demo
```

| Dataset | Models | Source |
|---|---|---|
| `pancreas` | scVI, scANVI | human pancreas, nine technologies (Luecken et al. 2022). Save `human_pancreas_norm_complexBatch.h5ad` from the scvi-tools / scIB tutorials as `data/pancreas/data_aux/pancreas_full.h5ad` |
| `bmmc` | totalVI | NeurIPS 2021 Open Problems, CITE-seq BMMC, GEO GSE194122 (downloaded by `prepare_data.py`) |
| `bmmc_multiome` | MultiVI | NeurIPS 2021 Open Problems, multiome BMMC, GEO GSE194122 (downloaded by `prepare_data.py`) |

The branch [`uva`](https://github.com/IDSIA/fed-scvi-tools/tree/uva) holds the version used by the University of Virginia on its own data.

## Tests

```bash
python tests/test_apps.py            # harmonization and preprocessing, checked against scanpy
python tests/test_training_app.py    # architectures and weight compatibility
```

## License

BSD 3-Clause, see [LICENSE](LICENSE).

## Funding

<img src="docs/eu_emblem.svg" alt="Flag of the European Union" width="90">

NextGen has received funding from the European Union's Horizon Europe research and innovation programme under
grant agreement No 101136962. The Swiss associated partners of NextGen were funded by the Swiss State Secretariat
for Education, Research and Innovation (SERI).

Funded by the European Union. Views and opinions expressed are however those of the author(s) only and do not
necessarily reflect those of the European Union or the European Health and Digital Executive Agency (HaDEA).
Neither the European Union nor the granting authority can be held responsible for them.
