# TerraFund Decision Tree

## Repository Overview

This repository contains the code for running a rule-based decision process to identify the appropriate verification method (field or remote) for a TerraFund project.

## 🧠 Purpose & Scope

The primary functions of this code are located within `run_decision_tree.py`.

**Data Gathering & Cleaning**
- Query the TerraMatch API, Maxar API, and AWS Marketplace API to gather input data for the decision tree  
- Process, validate, and clean the API response into the various "branches" of the tree  

**Apply Logic**
- Apply the rules framework  

**Make Decisions**
- Apply the weighted scoring approach at the polygon level  
- Calculate the cost to monitor the project  
- Aggregate polygon scores to derive project score  
- The notes_base and notes_ev columns on the poly_results dataframe record context as to why decisions were made such as whether a polygon was missing information.

**Upload**
- Push results to S3  


## ▶️ Pipeline Steps

The pipeline is split into two independently triggered steps:

| Step | Trigger | Entry point | Reads | Writes |
|------|---------|-------------|-------|--------|
| Polygon metrics | Automatic, when input data is available | `run_polygon_metrics()` / `--step polygon` | TerraMatch data, Maxar metadata, slope (or cached `tree_results` in `score` mode) | `poly_decision` file |
| Project metrics | Operator | `run_project_metrics()` / `--step project` | `poly_decision` file | `prj_decision` file |

`--step all` (the default) runs both steps back-to-back, passing the polygon results to the project step in memory. The `mode` parameter only applies to the polygon step.
The project step locates the polygon output via `cohort`, `data_version` and `experiment_id` in `params.yaml`, and accepts `--project_ids` to aggregate a subset.

```bash
python run_app.py --params_yaml_path params.yaml --secrets_yaml_path secrets.yaml --step polygon
python run_app.py --params_yaml_path params.yaml --secrets_yaml_path secrets.yaml --step project
```


## 🧪 Running Tests

Tests that need network access and credentials (TerraMatch API, S3, Copernicus DEM) are marked `network`.

```bash
pytest -m "not network"   # offline: unit tests and score-mode integration tests
pytest                    # everything (requires secrets.yaml or environment credentials)
```


## 🎯 Goals & Non-Goals

* **Goals**: create an individual verification score for each project in the TerraFund portfolio.
* **Non-Goals:** score projects that are not part of TerraFund. 


## 📦 Inputs & Upstreams

### Upstream Repositories

| Repo | Artifact Provided | Interface | Versioning/Contract | Notes |
|----------------------------|-------------------|-----------|---------------------|-------|
| maxar-tools| API response| --- | ------------------- | ----- |
| terramatch-researcher-api | API response| -- | ------------------- | ----- |
| tf-biophysical-monitoring | patched tree cover| -- | ------------------- | ----- |


### External Data Sources

| Source                         | Type (API/S3/etc.) | Endpoint/Path | Auth | Data Format | Schema Link |
|--------------------------------|-------------------|-----------------|------|-------| ----|
| AWS Merketplace Copernicus DEM | API | ------------- | None | geotiff | ----------- |

### Expected Input Formats

* mode dependent - mainly defers to `params.yaml` file or csv for processing

### Input Validation

* Schema checks: `process_api_results.py` checks dtypes, missing or incomplete data and duplicates
* Range checks: None
* Null/duplicate handling: `process_api_results.py` checks dtypes, missing or incomplete data and duplicates
* Failure behavior (fail fast vs warn): None
* **Upstream repos:**: `tf-biophysical-indicators`, `terramatch-researcher-api`, `maxar-tools`
* **External data sources:** (S3/API/DB): `Opentopo API`
* **Expected input format(s):** (e.g., Parquet, GeoTIFF, JSON) 
* **Input validation logic:** (schema checks, nulls, ranges):

## 📤 Outputs & Downstreams

### Produced Artifacts

| Artifact                 | Format | Path/Location                                                        | Update Frequency | Size     | Retention |
|--------------------------|--------|-----------------------------------------------------------------------|------------------|----------|-----------|
| project ids     | csv| `data/portfolio_csvs/prj_ids_{cohort}_{data_version}.csv`            | N/A              | x   | Permanent |
| tm API response   | json    | `data/tm_api_response/{cohort}_{data_version}.json`         | N/A              | x   | Permanent |
| tn clean response | csv    | `data/feats/tm_api_{cohort}_{data_version}.csv`                | N/A              | x  | Permanent |
| project polygon | geojson  | `s3://tree_verification/output/project_data/SHORTNAME/geojson/SHORTNAME_{date}.geojson` | N/A | x | Permanent |
| img metadata  | csv    | `data/imagery_availability/comb_img_availability_{cohort}_{data_version}.csv`   | N/A | x    | Permanent |
| slope statistics   | csv    | `data/slope/slope_statistics_{cohort}_{data_version}.csv`   | N/A   | x   | Permanent |
| decision scores  | csv    | `data/decision_scores/prj_output_{cohort}_{data_version}_{experiment_id}.csv`  | N/A   | x   | Permanent |


### Downstream Repos / Consumers

| Repo | Consumed Artifact | Contract Type | Dependency Level (strong/soft) |
| tree-verification            | binary decision | ---- | strong |
| maxar-tools (image ordering) | binary decision | ---- | strong |
| maxar-tools (image availability) | image count | ---- | soft |


### Output Guarantees / Completeness checks

* Schema stability: None
* Freshness SLO: none
* Completeness / QA checks before publish: none
* **Artifacts produced:** (files, tables, models):

## ⚙️ Configuration & Secrets

### Config Files
**Config files:** `params.yaml`, `rule_template.csv`
```yaml
criteria:
  canopy_threshold: 60                                        
  cloud_thresh: 50                                   
  off_nadir: 30                                               
  sun_elevation: 30
  img_count: 1
  baseline_range: DEFAULT       # baseline window {DEFAULT=range defined in gri_shared_library | (x,y)=custom range
  ext_baseline_range: DEFAULT   # extended window {DEFAULT=range defined in gri_shared_library | (x,y)=custom range
  ev_range: DEFAULT             # early-insight window {DEFAULT=range defined in gri_shared_library | (x,y)=custom range
  drop_missing: False
  slope_thresh: 20
  rules: data/rule_template.csv

```

### Configuration Keys

Don't actually list the config keys in plain text but describe what is needed. 

| Key | Type | Default | Required | Description |
| --- | ---- | ------- | :------: | ----------- |

### Secrets Handling
**Config files:** `secrets.yaml` 

```yaml
access_token:
aws:
  aws_access_key_id: 
  aws_secret_access_key:
  aws_region:
```


## 🚀 Execution

### Entry Points

| Command | Purpose |
|----------|--------|
| python3 run_decision_tree.py | runs pipeline |


### Orchestration

There is currently no orchestration (manual trigger via CLI) but this pipeline needs to be run after the polygons have been approved on TerraMatch and the tree cover indicator has been calculated.

| System | Trigger | Frequency | Dependency Triggered? |
| ------ | ------- |-----------|-----|
| N/A | CLI | Manual | No |

### Runtime & Cost Expectations

* Expected runtime: tbd
* GPU/CPU requirements: 
* Storage footprint: ~1GB
* Cost control levers (batch size, concurrency): N/A
* **Entry point(s):** 
* **CLI usage:** (example commands)
* **Schedulers / Orchestrators:** (Airflow / Cron / GitHub Actions): 
* **Runtime + cost notes:** 

## 🏗️ Environment & Dependencies

### Python & System Environment

can create a requirements.txt when the time comes.

### VS Code Dev Container

This repository includes a VS Code dev container at [.devcontainer/devcontainer.json](./.devcontainer/devcontainer.json). It builds a Python 3.12 development image and installs `gdal` and `uv` during the image build so you can work in a consistent Linux environment.

To use it in VS Code:

1. Install a container runtime (if you don't have one) and start it:
   [Docker Desktop install docs](https://docs.docker.com/desktop/setup/install/mac-install/) or
   [Podman install docs](https://podman.io/docs/installation)
2. Install the [`Dev Containers` VS Code extension](https://marketplace.visualstudio.com/items?itemName=ms-vscode-remote.remote-containers).
3. Open this repository in VS Code.
4. Run `Dev Containers: Reopen in Container` from the [Command Palette](https://code.visualstudio.com/docs/getstarted/userinterface#_command-palette).

Once VS Code finishes building the container, you should be connected to the dev container and able to run the code within it. The first time you build the container, it may take some time to install all dependencies.

If dependency resolution changes, rebuild the container with `Dev Containers: Rebuild Container`.

## 🔍 Observability

### Logging

The logging for this repository should ideally create a .jsonl file within each `SHORTNAME` directory specifying success / failure.

* Format: Currently only logging via print statements and capture to a txt file via `python3 main.py > tmp_log.txt`
* Logging levels: Singular
* Sample log message:

### Metrics

| Metric | Type | Labels | Description |
| ------ | ---- | ------ | ----------- |

### Dashboards/Monitoring

* Links
* Alerting rules
* **Logging:** (format, sinks)

## 💥 Failure Modes & Recovery

### Expected Failures & Behavior

Failure Case
*

### Checkpoints & Resume

* Where checkpoints stored: 
* Resume instructions:
* Common failure scenarios

## 👥 Ownership & Access

### Owners

* Engineering owner: Jessica Ertel
* Data owner
* On-call/rotation (if exists)

### Access Model

* Code access
* Data bucket access
* Secrets access


## 🗺️ Pipeline Position

### Data Flow

```
<Upstream repo/data> → This repo → <Downstream repo/data>
```

* Sync frequency with upstream/downstream repos
* Dependency risks