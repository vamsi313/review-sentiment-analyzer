# Hosting the review analyzer

## Current status

Repository: https://github.com/vamsi313/review-sentiment-analyzer

Target host: **Streamlit Community Cloud**. Hosting sign-in and deployment are pending; a live application URL has not been verified yet.

## One app, one host

```text
GitHub repository
    → Streamlit Community Cloud installs requirements.txt
    → runs app.py
    → loads models/sentiment.joblib
    → serves a public HTTPS website

Visitor's browser
    → sends a review to the Streamlit server
    → server uses TF-IDF + Logistic Regression
    → browser displays the result
```

Streamlit provides the interface and the Python server together. This project does not need a separate Vercel frontend or Render backend. Docker is not required for this deployment.

## Deployment settings

| Setting | Value |
|---|---|
| Repository | `vamsi313/review-sentiment-analyzer` |
| Branch | `codex/streamlit-deployment` |
| Main file | `app.py` |
| Python version | **3.13** in Advanced settings |
| Dependencies | `requirements.txt` |
| AI API keys / secrets | **None** |

At https://share.streamlit.io, sign in, create an app, select the repository/branch/file above, choose Python 3.13 in Advanced settings, and deploy. Choose an available memorable subdomain. Record the actual URL only after the application starts and has been checked.

Use the pinned dependencies: the trained model needs **scikit-learn 1.9.0**. The model is already trained, so the host does not need to download DynaSent or run training at startup.

## Files needed by the running app

- `app.py`, `sentiment.py`, `style.css`.
- `requirements.txt`, `.streamlit/config.toml`.
- `models/sentiment.joblib`, `models/metrics.json`.
- `data/demo_reviews.csv`.

The repository also includes training scripts, dataset attribution, learning notes and tests. Raw dataset archives, prepared training CSVs, virtual environments and local logs are ignored. The joblib file is marked binary in `.gitattributes` to preserve its bytes.

## Local versus hosted settings

`START_APP.cmd` explicitly binds the local server to `127.0.0.1`. The shared Streamlit configuration does not force that loopback address, so the hosting platform can make the deployed server reachable through its public URL.

Uploaded text is processed on the server running the app. For local use that is your computer; for the hosted version that is the hosting provider's infrastructure. The application does not write uploaded review files, use a database or send reviews to Gemini/OpenAI. Streamlit and the hosting provider have their own platform policies and telemetry settings; Community Cloud can override local Streamlit configuration.

This is a small English-language sentiment classifier, with measured held-out accuracy of 67.37% on the documented cleaned DynaSent subset. Hosting does not make its predictions more accurate.

## Updating the website later

Edit and verify the local code, commit the intended files and push the deployed branch. Community Cloud normally picks up changes to that branch. A new model must be committed together with its matching `metrics.json` report; the app checks their consistency.

## Deployment checks

Preparation verified locally: all **40 automated tests passed** after the hosting-related changes. A clean Git export was opened separately, with no prepared training CSVs or virtual environment inside it. The model checksum check, sample predictions, Streamlit entry page and model-report page all passed from that export.

Before calling the deployment complete, check the public site in a browser: submit a review, upload the demonstration CSV, inspect its chart and download the results. Also confirm the model report shows the recorded test scores.

Official guide: https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy
