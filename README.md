# Bad Debt Risk Explorer

This app serves the CatBoost model selected in the notebook by validation Bad-class PR-AUC. It includes a customer-ID lookup UI, raw Bad-class score, bootstrap-refit interval, and Good/Bad verdict.
The UI lets an authorized viewer choose from the first 50 customer IDs or enter an ID manually.

## From laptop to live link

### Docker in simple words

- **Dockerfile** — the recipe for packaging the app.
- **Image** — the built package, created by `docker build`; it is not running yet.
- **Container** — the image running as an app. Locally, `docker run` starts it. Railway starts the container for the hosted service.

### What this project's Dockerfile does

1. Starts from Python 3.10 slim. This matches the environment used to train the saved model; it is intentionally not Python 3.13.
2. Sets `/app` as the working folder.
3. Installs the packages in `deployment/requirements-deploy.txt`, including FastAPI, CatBoost, and pandas.
4. Copies the API and frontend files from `deployment/` into the image.
5. Starts Uvicorn to serve the app on Railway's assigned port.

The private model and customer records are **not** copied into the image. If approved for Railway hosting, they belong on the persistent `/app/private` volume.

### Laptop to Railway

```text
Laptop source -- railway up --> Railway builds Docker image --> Railway runs container --> Railway domain
```

`railway up` sends the non-ignored runtime package directly from the laptop—no GitHub push is involved. Run it from `deployment\`; Railway reads that folder's `Dockerfile` and `railway.json`, builds the image remotely, and runs the container. A generated Railway domain is the live link to the frontend.

## How the deployment works

- **MLflow** tracks the local training run, metrics, and model bundle in `mlflow.db` and `mlruns`.
- **Docker** packages the FastAPI app and frontend using `deployment\Dockerfile`.
- **Railway CLI** deploys the local project directory directly. No GitHub repository is used. Railway builds the Docker image remotely, so Docker Desktop is not required for deployment.
- `deployment\` is the lean runtime package. Training code and tests are kept separately in `training\` and `tests\`.
- The private model and customer CSV are not included in the Docker image or CLI source bundle. A Railway Volume is required if you decide to provision approved artifacts there.

To keep a GitHub repository limited to deployable files, stage only the package, ignore rules, and this guide from the `Model` folder:

```powershell
git add .gitignore README.md deployment
git status --short
```

Review the staged paths before committing; do not use `git add .`. The root `.gitignore` also excludes training code, tests, workbooks, MLflow data, and private model/data artifacts.

## Privacy and model limitations

- `private\model.joblib`, `private\customers.csv`, `mlflow.db`, and `mlruns` are ignored by `.gitignore`; the Docker build context is restricted by `.dockerignore`.
- Sending `customers.csv` or the fitted model to Railway transfers them to a third-party host. Do this only if the data owner and your organization's policies explicitly approve it. Otherwise, keep the real records local and use synthetic demo data or an approved private host. No private records have been uploaded by this setup.
- The UI requires `APP_ACCESS_TOKEN`. This is a shared access key, not individual user authentication; only share it with approved viewers.
- The sample-customer endpoint returns IDs only and is protected by the same access control as predictions (except for the loopback-only local preview).
- For a local-only, loopback-bound preview, set `ALLOW_LOCAL_UNAUTHENTICATED=true` and leave `APP_ACCESS_TOKEN` unset. This bypass only applies to requests from `127.0.0.1` or `::1`; Railway must keep `ALLOW_LOCAL_UNAUTHENTICATED` unset and configure `APP_ACCESS_TOKEN`.
- Uvicorn request access logs are disabled to avoid logging customer IDs from request paths.
- The displayed interval is the 2.5th–97.5th percentile across bootstrap refits; it is model variation, not calibrated outcome coverage. The class-weighted CatBoost score has not been probability-calibrated.
- Notebook test results showed Bad-class precision of 0.18 and recall of 0.64. This is an exploratory demo, not a lending, eligibility, or collections decision system.

## 1. Train and track with MLflow

Run from the `Model` folder on a machine with the source workbooks and the project dependencies installed:

```powershell
python training\train_model.py --bootstrap-replicates 20
```

The trainer reproduces the notebook's merge, feature exclusions, split, preprocessing, L1 selection, and CatBoost settings. It creates:

- `private\model.joblib` — fitted model, preprocessing, feature selector, and bootstrap refits.
- `private\customers.csv` — customer IDs and model inputs; the `OUTCOME` target is removed.
- A local MLflow run with metrics and a model artifact. The customer CSV is not logged to MLflow.

View the local MLflow run (optional):

```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

Open `http://127.0.0.1:5000`. MLflow is local in this setup; a hosted MLflow tracking server is not created by the Railway deployment.

## 2. Install Railway CLI and deploy (no GitHub)

Install the CLI and sign in:

```powershell
npm install -g @railway/cli
railway login
```

From the `Model` folder, deploy the standalone runtime package:

```powershell
Set-Location deployment
railway up
```

On first use, the CLI can create your Railway account, project, and service after you authenticate and confirm. Railway reads `deployment\railway.json` and `deployment\Dockerfile`. It respects `.gitignore`; **do not** pass `--no-gitignore`. The deployment folder contains only runtime files; keep private artifacts outside it.

## 3. Configure Railway

In the Railway dashboard:

1. Add a Volume to the app service, mounted at `/app/private`.
2. Add these service variables:
   - `PRIVATE_DATA_DIR=/app/private`
   - `APP_ACCESS_TOKEN` — a long random key for app viewers.
   - `ARTIFACT_UPLOAD_TOKEN` — a different long random key for artifact upload.
3. Generate a Railway domain from the dashboard or run `railway domain` from the linked project.

Generate each token separately; do not commit them or put them in a URL:

```powershell
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

## 4. Provide runtime artifacts only when approved

The deployed service reports **Setup required** until both `model.joblib` and `customers.csv` are present on its private volume. The upload endpoints require `ARTIFACT_UPLOAD_TOKEN` and use HTTPS. Uploading the customer CSV transfers customer-level financial data to Railway—do not do so unless that hosting is explicitly approved. For a safe demo, use synthetic customer records instead of real customer data.

If approved, return to the `Model` folder and use the protected endpoints from PowerShell after replacing the domain:

```powershell
Set-Location ..
$secure = Read-Host "Artifact upload token" -AsSecureString
$env:ARTIFACT_UPLOAD_TOKEN = (New-Object System.Net.NetworkCredential("", $secure)).Password
$url = "https://YOUR-RAILWAY-DOMAIN"

curl.exe -fS -X PUT -H "Authorization: Bearer $env:ARTIFACT_UPLOAD_TOKEN" `
  --data-binary "@private\model.joblib" "$url/api/admin/model"
curl.exe -fS -X PUT -H "Authorization: Bearer $env:ARTIFACT_UPLOAD_TOKEN" `
  -H "Content-Type: text/csv" --data-binary "@private\customers.csv" `
  "$url/api/admin/customers"

Remove-Item Env:ARTIFACT_UPLOAD_TOKEN
```

Open the Railway domain and enter `APP_ACCESS_TOKEN` in the app. `/health` is the Railway health-check endpoint; customer lookup and predictions require the app access key.

## Optional: run locally with Docker

This requires Docker Desktop to be running locally. It is not required for Railway's remote build.

```powershell
Push-Location deployment
docker build -t bad-debt-risk .
$access = python -c "import secrets; print(secrets.token_urlsafe(32))"
$private = (Resolve-Path ..\private).Path
docker run --rm -p 8000:8000 `
  -e APP_ACCESS_TOKEN=$access `
  -v "${private}:/app/private" `
  bad-debt-risk
Pop-Location
```

Open `http://localhost:8000` and enter the generated access key.

## Local preview without the access prompt

Run Uvicorn from the `Model` folder. This opens the app only on the current computer:

```powershell
$env:ALLOW_LOCAL_UNAUTHENTICATED = "true"
Remove-Item Env:APP_ACCESS_TOKEN -ErrorAction SilentlyContinue
python -m uvicorn deployment.app:app --host 127.0.0.1 --port 8000 --workers 1 --no-access-log
```

Open `http://127.0.0.1:8000`. Do not bind this mode to `0.0.0.0` or enable it on Railway.
