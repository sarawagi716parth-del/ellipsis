<#
Ellipsis: put the web demo on Azure Container Apps.

Works on an Azure for Students subscription. The image is built on this PC with Docker
(Azure-side builds, "ACR Tasks", are blocked on student subscriptions), pushed to a Basic
container registry, and run on Container Apps with scale to zero.

Run these from C:\ellipsis in PowerShell:
  .\deploy\azure.ps1 build      Build the image and run it on this PC at http://localhost:8000
  .\deploy\azure.ps1 deploy     First time: create the Azure resources, upload the image, start the app
  .\deploy\azure.ps1 update     Rebuild, upload and roll out a new version
  .\deploy\azure.ps1 demo-on    Keep one copy running before a demo (visitors do not wait)
  .\deploy\azure.ps1 demo-off   Back to scale to zero (no compute cost while nobody uses it)
  .\deploy\azure.ps1 url        Print the app's web address
  .\deploy\azure.ps1 delete     Delete everything in Azure (stops all charges)
#>
param(
    [Parameter(Mandatory = $true, Position = 0)]
    [ValidateSet("build", "deploy", "update", "demo-on", "demo-off", "url", "delete")]
    [string]$Action
)

$ErrorActionPreference = "Continue"   # docker and az report failures through $LASTEXITCODE
$Root     = Split-Path -Parent $PSScriptRoot
$Group    = "ellipsis-rg"
$Location = "centralindia"            # change this if Azure says the region is not available
$EnvName  = "ellipsis-env"
$AppName  = "ellipsis"
$Image    = "ellipsis"
$NameFile = Join-Path $PSScriptRoot "registry-name.txt"   # remembers the registry name (not a secret)

function Fail($msg)   { Write-Host "`nSTOPPED: $msg" -ForegroundColor Red; exit 1 }
function Check($what) { if ($LASTEXITCODE -ne 0) { Fail $what } }
function Say($msg)    { Write-Host "`n== $msg" -ForegroundColor Cyan }

function Need-Docker {
    docker info *> $null
    if ($LASTEXITCODE -ne 0) { Fail "Docker Desktop is not running. Start it, wait until it shows 'Engine running', then try again." }
}

function Need-Azure {
    if (-not (Get-Command az -ErrorAction SilentlyContinue)) {
        Fail "Azure CLI is not installed. Run:  winget install -e --id Microsoft.AzureCLI   then close and reopen PowerShell."
    }
    az account show -o none 2>$null
    if ($LASTEXITCODE -ne 0) {
        Say "Signing in to Azure (a browser window opens)"
        az login -o none
        Check "Azure sign-in failed."
    }
    $sub = az account show --query name -o tsv
    Write-Host "Azure subscription: $sub"
    az extension add --name containerapp --upgrade --only-show-errors -o none
}

function Registry-Name {
    if (Test-Path $NameFile) { return (Get-Content $NameFile -Raw).Trim() }
    $name = "ellipsisacr" + (Get-Random -Minimum 10000 -Maximum 99999)
    Set-Content -Path $NameFile -Value $name -NoNewline
    return $name
}

function Build-Image {
    Need-Docker
    Say "Building the image (the first build downloads several GB and can take 15 to 30 minutes)"
    docker build -t "${Image}:local" $Root | Out-Host
    Check "docker build failed. Scroll up to the first red error."
    docker images $Image | Out-Host
}

function Run-Local {
    docker rm -f ellipsis-test *> $null
    docker run -d -p 8000:8000 --name ellipsis-test "${Image}:local" | Out-Host
    Check "Could not start the container. Is something else using port 8000?"
    Say "Loading the AI model and speech models inside the container (1 to 3 minutes)"
    $ready = $false
    for ($i = 0; $i -lt 90; $i++) {
        Start-Sleep -Seconds 4
        $logs = docker logs ellipsis-test 2>&1 | Out-String
        if ($logs -match "Ready\. Model") { $ready = $true; break }
        if ($logs -match "Warm-up problem") { Write-Host $logs; Fail "The server reported a problem while loading." }
    }
    if (-not $ready) { Write-Host "Still loading after 6 minutes. Check with:  docker logs ellipsis-test" }
    Write-Host "`nOpen http://localhost:8000 in Chrome, allow the camera and microphone, and have one conversation." -ForegroundColor Green
    Write-Host "When you are done testing, stop it with:  docker rm -f ellipsis-test"
}

function Show-Url {
    $fqdn = az containerapp show -n $AppName -g $Group --query properties.configuration.ingress.fqdn -o tsv 2>$null
    if ($LASTEXITCODE -ne 0 -or -not $fqdn) { Fail "Could not find the app in Azure. Has it been deployed?" }
    Write-Host "`nEllipsis is at:  https://$fqdn" -ForegroundColor Green
}

function Deploy-All {
    Need-Docker
    docker image inspect "${Image}:local" *> $null
    if ($LASTEXITCODE -ne 0) { Build-Image }
    Need-Azure
    $acr = Registry-Name
    $server = "$acr.azurecr.io"
    $tag = "v" + (Get-Date -Format "yyyyMMdd-HHmm")

    Say "Registering the Azure services this needs (first time only, can take a few minutes)"
    foreach ($ns in "Microsoft.App", "Microsoft.OperationalInsights", "Microsoft.ContainerRegistry") {
        az provider register --namespace $ns --wait -o none
    }

    Say "Resource group $Group in $Location"
    az group create -n $Group -l $Location -o none
    Check "Could not create the resource group."

    az acr show -n $acr -g $Group -o none 2>$null
    if ($LASTEXITCODE -ne 0) {
        Say "Container registry $acr (Basic tier)"
        az acr create -g $Group -n $acr --sku Basic --admin-enabled true -o none
        Check "Could not create the registry. If the name is taken, delete deploy\registry-name.txt and run again."
    }

    Say "Uploading the image (several GB: on home internet this can take a long time)"
    az acr login -n $acr
    Check "Could not log Docker in to the registry."
    docker tag "${Image}:local" "$server/${Image}:$tag" | Out-Host
    docker push "$server/${Image}:$tag" | Out-Host
    Check "Upload failed. Run the same command again: Docker resumes the parts already uploaded."

    az containerapp env show -n $EnvName -g $Group -o none 2>$null
    if ($LASTEXITCODE -ne 0) {
        Say "Container Apps environment $EnvName (workload profiles, no paid log storage)"
        az containerapp env create -n $EnvName -g $Group -l $Location --enable-workload-profiles --logs-destination none -o none
        Check "Could not create the Container Apps environment."
    }

    $user = az acr credential show -n $acr --query username -o tsv
    $pass = az acr credential show -n $acr --query "passwords[0].value" -o tsv

    az containerapp show -n $AppName -g $Group -o none 2>$null
    if ($LASTEXITCODE -ne 0) {
        Say "Container app $AppName (4 vCPU, 8 GiB, scales to zero, at most 1 copy)"
        az containerapp create -n $AppName -g $Group --environment $EnvName --workload-profile-name Consumption `
            --image "$server/${Image}:$tag" --registry-server $server --registry-username $user --registry-password $pass `
            --cpu 4 --memory 8Gi --min-replicas 0 --max-replicas 1 --ingress external --target-port 8000 `
            --env-vars APP_NAME=Ellipsis -o none
        Check "Could not create the container app."
    } else {
        Say "Rolling out the new version ($tag)"
        az containerapp update -n $AppName -g $Group --image "$server/${Image}:$tag" -o none
        Check "Could not update the container app."
    }
    Show-Url
    Write-Host "The first visit can take a few minutes while Azure loads the image."
    Write-Host "Before a demo:  .\deploy\azure.ps1 demo-on      After it:  .\deploy\azure.ps1 demo-off"
}

switch ($Action) {
    "build"    { Build-Image; Run-Local }
    "deploy"   { Deploy-All }
    "update"   { Build-Image; Deploy-All }
    "demo-on"  {
        Need-Azure
        az containerapp update -n $AppName -g $Group --min-replicas 1 -o none
        Check "Could not switch demo mode on."
        Write-Host "One copy now stays running and is billed while it runs. Give it a few minutes, then open the link."
        Show-Url
    }
    "demo-off" {
        Need-Azure
        az containerapp update -n $AppName -g $Group --min-replicas 0 -o none
        Check "Could not switch demo mode off."
        Write-Host "Scale to zero is on again: no compute cost while nobody uses it."
    }
    "url"      { Need-Azure; Show-Url }
    "delete"   {
        Need-Azure
        $answer = Read-Host "This deletes the app, the registry and the uploaded image from Azure. Type DELETE to continue"
        if ($answer -ne "DELETE") { Write-Host "Nothing was deleted."; exit 0 }
        az group delete -n $Group --yes --no-wait
        Check "Could not start the deletion."
        if (Test-Path $NameFile) { Remove-Item $NameFile }
        Write-Host "Deletion started. Azure finishes it in a few minutes; charges stop once it is done."
    }
}
