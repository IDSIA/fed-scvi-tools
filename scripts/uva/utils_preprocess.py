import subprocess
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[2]

N_CLIENTS        = 4   # by_tissue; by_platform passes 3 explicitly
INPUT_FILE       = "train.h5ad"
FINAL_FILE       = "train_preprocessed.h5ad"
VALID_INPUT_FILE = "valid.h5ad"
VALID_FINAL_FILE = "valid_preprocessed.h5ad"

# This dataset arrives as raw integer counts in both X and layers["counts"], so
# unlike the pancreas file it has to be normalised and log-transformed before
# genes can be selected: scanpy's HVG expects log data. scvi-tools trains on
# layers["counts"], which stays raw throughout.
# filter_cells / filter_genes are left out rather than removed — enable them here
# if the real dataset arrives unfiltered.
PIPELINE = [
    # The harmonization app defaults to the pancreas columns ("tech" / "celltype").
    # Neither exists here, and when batch_col is missing it silently falls back to
    # the partition id — metadata.json then lists batch_labels ["0","1","2"] while
    # the data says "10x", nothing matches, and the HVG step fails with "no batch
    # has at least two cells". Naming the columns here is what keeps the federation
    # metadata and the cells in agreement.
    ("harmonize",       {"batch_col": "batch", "cell_type_col": "level_1"}),
    ("normalize_total", {}),
    ("log1p",           {}),
    # Batch-aware selection, on the column that identifies the client in both
    # partitions (prepare_data.py writes obs["batch"]).
    ("hvg",             {"hvg_batch_key": "batch", "n_top_genes": 2000}),
    # ("filter_cells",  {}),
    # ("filter_genes",  {}),
    # ("scale",         {}),
]

_STEP_DEFS = {
    "harmonize":       ("federated_apps/harmonization",        {}),
    "filter_cells":    ("federated_apps/preprocessing",  {"preprocessing_type": "filter_cells"}),
    "filter_genes":    ("federated_apps/preprocessing",  {"preprocessing_type": "filter_genes"}),
    "normalize_total": ("federated_apps/preprocessing",  {"preprocessing_type": "normalize_total"}),
    "log1p":           ("federated_apps/preprocessing",  {"preprocessing_type": "log1p"}),
    "hvg":             ("federated_apps/preprocessing",  {"preprocessing_type": "hvg"}),
    "scale":           ("federated_apps/preprocessing",  {"preprocessing_type": "scale"}),
}


def _run_step(app_dir: str, run_config: dict, federation: str) -> None:
    run_config_str = " ".join(f"{k}='{v}'" for k, v in run_config.items())
    result = subprocess.run(
        ["flwr", "run", app_dir, federation,
         "--run-config", run_config_str, "--stream"],
        cwd=str(_PROJECT_ROOT),
    )
    if result.returncode != 0:
        raise RuntimeError(f"Step '{app_dir}' failed (exit code {result.returncode})")


def _delete_intermediate(base_dir: str, filename: str, n_clients: int = N_CLIENTS) -> None:
    for i in range(n_clients):
        p = Path(base_dir) / f"data_client_{i}" / filename
        if p.exists():
            p.unlink()


def _check_outputs(base_dir: str, filename: str, step_name: str,
                   n_clients: int = N_CLIENTS) -> None:
    """Fail if a step did not write its output on every client.

    `flwr run` exits 0 even when every ClientApp raised, so without this check a
    broken step would go unnoticed and the next one would read stale files.
    """
    missing = [i for i in range(n_clients)
               if not (Path(base_dir) / f"data_client_{i}" / filename).exists()]
    if missing:
        raise RuntimeError(
            f"Step '{step_name}' did not write '{filename}' for client(s) {missing} — "
            "check the Flower log above for a ClientApp exception"
        )


def run_pipeline(scenario_name: str, base_dir: str,
                 federation: str = "local-simulation", n_clients: int = N_CLIENTS) -> None:
    """Run the preprocessing apps over *base_dir*.

    *federation* has to match the number of clients: it is the section of the
    apps' pyproject.toml that says how many supernodes the simulation starts.
    """
    client_folder_path = f"{base_dir}/data_client_{{partition_id}}"
    server_folder_path = f"{base_dir}/data_server"

    # Without a cell-type column the harmonization must be told so (""): a column
    # that is named but absent is an error there, on purpose.
    import json
    info_path = Path(base_dir).parent / "dataset_info.json"
    has_labels = json.loads(info_path.read_text()).get("has_labels", True) if info_path.exists() else True
    pipeline = [(name, {**over, "cell_type_col": ""} if name == "harmonize" and not has_labels else over)
                for name, over in PIPELINE]

    n             = len(pipeline)
    current       = INPUT_FILE
    current_valid = VALID_INPUT_FILE
    has_valid     = (Path(base_dir) / "data_client_0" / VALID_INPUT_FILE).exists()

    print(f"\n{'='*60}")
    print(f"  Scenario: {scenario_name}  ({base_dir})")
    print(f"  Validation files: {'yes' if has_valid else 'none found'}")
    print(f"{'='*60}")

    for i, (step_name, overrides) in enumerate(pipeline):
        last = i == n - 1
        next_file = FINAL_FILE if last else f"train_step_{i+1}_{step_name}.h5ad"
        # The validation file follows the same chain, so that both arms of the
        # split go through exactly the same steps.
        next_valid = VALID_FINAL_FILE if last else f"valid_step_{i+1}_{step_name}.h5ad"

        app_dir, base_config = _STEP_DEFS[step_name]
        config = {
            **base_config,
            "client_folder_path": client_folder_path,
            "server_folder_path": server_folder_path,
            "input_adata_file":   current,
            "output_adata_file":  next_file,
            "valid_adata_file":   current_valid,
            "valid_output_file":  next_valid,
            **overrides,
        }

        print(f"\n[{i+1}/{n}] {step_name}:  {current}  →  {next_file}")
        _delete_intermediate(base_dir, next_file, n_clients)
        _delete_intermediate(base_dir, next_valid, n_clients)
        _run_step(app_dir, config, federation)
        _check_outputs(base_dir, next_file, step_name, n_clients)
        if has_valid:
            _check_outputs(base_dir, next_valid, step_name, n_clients)

        for intermediate in (current, current_valid):
            if intermediate not in (INPUT_FILE, VALID_INPUT_FILE):
                _delete_intermediate(base_dir, intermediate, n_clients)
                print(f"  [cleanup] removed intermediate '{intermediate}' from all client dirs")

        current, current_valid = next_file, next_valid

    print(f"\n[{scenario_name}] done — output: {FINAL_FILE} + {VALID_FINAL_FILE}")
