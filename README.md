# Federated scVI — UVA dataset

## 1. Environment (once)

```bash
conda env create -f fed-env.yaml
conda activate fed-env
```

Needs Linux with an NVIDIA GPU.

## 2. Dataset

Put **one** `.h5ad` file in `data/uva/`, with:

- `layers["counts"]` — raw integer counts (SCTransform values also work, but raw is better)
- `obs["tissue_source"]`
- `obs["seq_platform"]`
- `obs["level_1"]` — cell type (optional: without it, the cell-type metrics are n/a)

## 3. Run

```bash
bash scripts/uva/run_all.sh
```

Results: `experiments/uva/plots/summary.png`.

For a quick check that everything works first (a few minutes, numbers meaningless):
`bash scripts/uva/run_all.sh 3`

Each run starts from scratch: results of the previous run are deleted.

## 4. Test on an unseen site

By default the test set is a random 15% of the cells. To test instead on a whole
site that no model sees during training — one artery in the by-tissue split, one
technology in the by-platform split:

```bash
bash scripts/uva/run_all.sh --holdout
```

Results: `experiments/uva_holdout/plots/summary.png`. The random-test results in
`experiments/uva/` are not touched.

The sites held out are coronary and Smart-seq2. To choose others:
`UVA_HOLDOUT_TISSUE=femoral UVA_HOLDOUT_PLATFORM=Cel-seq2 bash scripts/uva/run_all.sh --holdout`

Quick check first: `bash scripts/uva/run_all.sh --holdout 3`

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
