# Live demo: how the web version is hosted

Decided 30 Nov 2026, about one hour before the submission window closed.

## What runs where

| Part | Where | Why |
|---|---|---|
| Camera, face tracking (MediaPipe in the browser), voice detection, turn-taking | The judge's browser (`web/index.html`) | Video never leaves the browser. No delay from sending frames to a server. |
| Speech to text (Whisper), the AI (Ollama), the voice (Piper) | The server (`server.py`) | Too heavy for every browser. The server keeps no audio, text or history. |

## For the submission: laptop + Cloudflare tunnel (chosen)

Cost: nothing. No credits used. Uses the model already on the laptop (`gemma4:e2b-it-qat`).

Why not Azure today: a cloud server needs a container of about 5 GB with the AI model inside. Building and uploading it was very unlikely to finish inside the hour. Also, a server that scales to zero to save credits takes minutes to wake up, so the first judge would see a dead page.

Steps (Windows, PowerShell):

1. Ollama is running (icon in the system tray).
2. Window 1, start the server:
   ```
   cd C:\ellipsis
   .venv\Scripts\Activate.ps1
   $env:APP_NAME = "Ellipsis"          # the chosen project name
   python server.py
   ```
   Wait for `Ready. Model: ...`. Open http://localhost:8000 in Chrome and try one turn.
3. Window 2, open the tunnel:
   ```
   cloudflared tunnel --url http://localhost:8000
   ```
   It prints a link like `https://something.trycloudflare.com`. That is the live link.
4. Keep the laptop on charge, sleep set to Never, and both windows open until 2 Dec. If either window closes, start it again; the tunnel then gives a **new** link, so update the README.

## Later (optional): Azure Container Apps with the student credit

Use this when the laptop cannot stay on. Container Apps gives a fixed HTTPS link and can scale to zero.

```
winget install -e --id Microsoft.AzureCLI          # then reopen PowerShell
az login
az extension add --name containerapp --upgrade
az provider register --namespace Microsoft.App
az provider register --namespace Microsoft.OperationalInsights
cd C:\ellipsis
az containerapp up --name ellipsis --resource-group ellipsis-rg --location centralindia --source . --ingress external --target-port 8000
az containerapp update --name ellipsis --resource-group ellipsis-rg --cpu 4 --memory 8Gi --min-replicas 1 --max-replicas 1
az containerapp show --name ellipsis --resource-group ellipsis-rg --query properties.configuration.ingress.fqdn -o tsv
```

Spending control:
- `--max-replicas 1`: never more than one copy running.
- During judging keep `--min-replicas 1` (no cold start). After judging run `az containerapp update --name ellipsis --resource-group ellipsis-rg --min-replicas 0`: it scales to zero when nobody uses it, so idle time costs no compute.
- Set a budget: Azure portal > Cost Management > Budgets > Add, for example 20 dollars, with email alerts at 50% and 100%.
- To stop every charge: `az group delete --name ellipsis-rg --yes`.
- If the cloud build is refused on the student subscription, build on the PC (`docker build -t ellipsis .`) and push the image to the registry that `az containerapp up` created. The upload is about 5 GB, so it is slow on home internet.

`--cpu 4 --memory 8Gi` is the largest size on the consumption plan. The default (0.5 CPU, 1 GiB) is too small for the AI model.
