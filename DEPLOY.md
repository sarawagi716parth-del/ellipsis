# Deploying Ellipsis

Updated 1 Dec 2026. The old version of this file used `az containerapp up --source .`. That builds the image inside Azure (ACR Tasks), which is blocked on Azure for Students and other free-credit subscriptions (`TasksOperationsNotAllowed`). The image is now built on your PC and uploaded.

## What runs where

| Part | Where | Why |
|---|---|---|
| Camera, face tracking (MediaPipe), voice detection, turn-taking | The visitor's browser (`web/index.html`) | Video never leaves the browser |
| Speech to text (Whisper), the AI (Ollama), the voice (Piper) | The server (`server.py`, inside one Docker container) | Too heavy for every browser. The server keeps no audio, text or history |

## Option 1: free, from your laptop (for an occasional demo)

```
cd C:\ellipsis
.venv\Scripts\Activate.ps1
python server.py                                   # wait for "Ready. Model: ..."
cloudflared tunnel --url http://localhost:8000     # in a second window; prints an https link
```
The link works only while the laptop is on and both windows are open. It changes every time the tunnel restarts.

## Option 2: Azure Container Apps (fixed https link, scales to zero)

### One-time setup
1. Docker Desktop installed and running.
2. Azure CLI: `winget install -e --id Microsoft.AzureCLI`, then close and reopen PowerShell.
3. A budget alert, so the credit can never surprise you: Azure portal > Cost Management > Budgets > Add. Amount 15 dollars, email alerts at 50%, 80% and 100%.

### Commands (PowerShell, in C:\ellipsis)

| Command | What it does |
|---|---|
| `.\deploy\azure.ps1 build` | Builds the image and runs it on this PC at http://localhost:8000. Test one conversation before deploying. Stop it with `docker rm -f ellipsis-test` |
| `.\deploy\azure.ps1 deploy` | First time: signs in, creates the Azure resources below, uploads the image, starts the app, prints the link |
| `.\deploy\azure.ps1 update` | Rebuilds, uploads and rolls out a new version |
| `.\deploy\azure.ps1 demo-on` | Keeps one copy running so visitors do not wait (billed while on) |
| `.\deploy\azure.ps1 demo-off` | Back to scale to zero |
| `.\deploy\azure.ps1 url` | Prints the link |
| `.\deploy\azure.ps1 delete` | Deletes everything in Azure (asks you to type DELETE first) |

If PowerShell refuses to run the script, run once: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

### What it creates (region `centralindia`, change `$Location` at the top of the script if needed)
- Resource group `ellipsis-rg`
- Container registry `ellipsisacr<5 digits>`, Basic tier (the name is saved in `deploy/registry-name.txt`)
- Container Apps environment `ellipsis-env`: workload profiles type (a consumption-only environment would cap the app at 2 vCPU / 4 GiB), log storage off
- Container app `ellipsis`: Consumption profile, 4 vCPU, 8 GiB, min 0 and max 1 copies, public https on port 8000

### Cost
- Container Apps: the first 180,000 vCPU-seconds and 360,000 GiB-seconds each month are free. At 4 vCPU / 8 GiB that is about 12.5 hours of running time a month.
- Scale to zero: while nobody uses it, no compute is billed. The first visitor then waits a few minutes while Azure loads the large image. Use `demo-on` before a demo and `demo-off` after it.
- Registry: Basic tier is about 0.167 dollars a day (about 5 dollars a month) with 10 GB included.
- Expected total when it is mostly idle: about 5 dollars a month. `delete` stops everything.

### If something goes wrong
- Upload stops halfway: run `deploy` again; Docker resumes.
- "region not available": change `$Location` in `deploy/azure.ps1` (for example `southindia`) and run `deploy` again.
- Registry name taken: delete `deploy/registry-name.txt` and run `deploy` again.
- The page loads but replies fail: run `az containerapp logs show -n ellipsis -g ellipsis-rg --follow` and look for the first error.
