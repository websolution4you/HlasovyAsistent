<#
.SYNOPSIS
    Nasadi Hlasovy Asistent (FastAPI + Docker) na Azure Container Apps
    ako priamy ekvivalent Google Cloud Run (subezne s GCP).

.DESCRIPTION
    1. Vytvori Resource Group, Azure Container Registry (ACR) a Container Apps Environment
       v regione germanywestcentral (Frankfurt - rovnaka lokalita ako GCP europe-west3).
    2. Volitelne vytvori Azure Database for PostgreSQL Flexible Server (-CreatePostgres).
    3. Zbuilduje Docker image priamo v Azure (az acr build - netreba lokalny Docker).
    4. Vytvori alebo aktualizuje Azure Container App s HTTPS, WebSockets, /health probou
       a env premennymi zo suboru azure/.env.azure (citlive hodnoty ako secrets).

.EXAMPLE
    .\azure\deploy.ps1
    .\azure\deploy.ps1 -MinReplicas 1
    .\azure\deploy.ps1 -CreatePostgres -PgAdminPassword "SilneHeslo123!"
#>

[CmdletBinding()]
param(
    [string]$ResourceGroup = "telio-rg",
    [string]$Location = "swedencentral",
    [string]$AcrName = "acrteliohlasovy",
    [string]$ContainerAppEnv = "cae-telio-hlasovy",
    [string]$AppName = "hlasovy-asistent",
    [string]$ImageTag = "",
    [string]$EnvFile = "azure\.env.azure",
    [int]$MinReplicas = 1,
    [int]$MaxReplicas = 10,
    [string]$Cpu = "0.5",
    [string]$Memory = "1.0Gi",
    [switch]$CreatePostgres,
    [string]$PgServerName = "pg-hlasovy-asistent",
    [string]$PgAdminUser = "telio_app",
    [string]$PgAdminPassword = "",
    [string]$PgDbName = "telio"
)

$ErrorActionPreference = "Continue"
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
try { chcp 65001 | Out-Null } catch {}
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

function Require-Command($Name) {
    if (-not (Get-Command $Name -ErrorAction SilentlyContinue)) {
        if ($Name -eq "az") {
            foreach ($dir in @("C:\Program Files\Microsoft SDKs\Azure\CLI2\wbin", "C:\Program Files (x86)\Microsoft SDKs\Azure\CLI2\wbin")) {
                if (Test-Path (Join-Path $dir "az.cmd")) {
                    $env:PATH = "$dir;$env:PATH"
                    return
                }
            }
        }
        throw "Prikaz '$Name' nebol najdeny. Nainstaluj Azure CLI: winget install -e --id Microsoft.AzureCLI"
    }
}

function Run-Az {
    param([string[]]$ArgsList)
    & az @ArgsList
    if ($LASTEXITCODE -ne 0) {
        throw "Azure CLI zlyhalo (exit code $LASTEXITCODE): az $($ArgsList -join ' ')"
    }
}

Require-Command "az"

# Overenie prihlasenia do Azure
Write-Host "==> Kontrolujem Azure prihlasenie..." -ForegroundColor Cyan
$accountJson = az account show --output json 2>$null
if ($LASTEXITCODE -ne 0) {
    throw "Nie si prihlaseny do Azure. Spusti najprv: az login"
}
$account = $accountJson | ConvertFrom-Json
Write-Host "    Subscription: $($account.name) ($($account.id))" -ForegroundColor Green

# Zabezpecenie containerapp extension
Write-Host "==> Kontrolujem Azure CLI extension 'containerapp'..." -ForegroundColor Cyan
az extension add --name containerapp --upgrade --only-show-errors | Out-Null

# Registracia potrebnych Azure providerov (jednorazovo na subscription)
foreach ($ns in @("Microsoft.ContainerRegistry", "Microsoft.App", "Microsoft.OperationalInsights")) {
    $state = (az provider show --namespace $ns --query "registrationState" -o tsv 2>$null)
    if ($state -ne "Registered") {
        Write-Host "==> Registrujem Azure provider '$ns'..." -ForegroundColor Cyan
        Run-Az @("provider", "register", "--namespace", $ns, "--wait")
    }
}

# Nacitanie .env suboru
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$EnvFilePath = if ([System.IO.Path]::IsPathRooted($EnvFile)) { $EnvFile } else { Join-Path $RepoRoot $EnvFile }

$EnvMap = @{}
if (Test-Path $EnvFilePath) {
    Write-Host "==> Nacitavam premenne z $EnvFilePath..." -ForegroundColor Cyan
    Get-Content $EnvFilePath -Encoding UTF8 | ForEach-Object {
        $line = $_.Trim()
        if (-not $line -or $line.StartsWith("#")) { return }
        $idx = $line.IndexOf("=")
        if ($idx -lt 1) { return }
        $key = $line.Substring(0, $idx).Trim()
        $val = $line.Substring($idx + 1).Trim()
        # Odstranenie okolitych uvodzoviek ak su pouzite
        if (($val.StartsWith('"') -and $val.EndsWith('"')) -or ($val.StartsWith("'") -and $val.EndsWith("'"))) {
            $val = $val.Substring(1, $val.Length - 2)
        }
        if ($val -ne "") {
            $EnvMap[$key] = $val
        }
    }
} else {
    Write-Warning "Subor $EnvFilePath neexistuje. Skopiruj azure\env.azure.example na azure\.env.azure a vypln hodnoty."
}

if (-not $ImageTag) {
    $gitSha = (git -C $RepoRoot rev-parse --short HEAD 2>$null)
    if ($LASTEXITCODE -eq 0 -and $gitSha) {
        $ImageTag = "$($gitSha.Trim())-$(Get-Date -Format 'yyyyMMddHHmm')"
    } else {
        $ImageTag = Get-Date -Format "yyyyMMddHHmmss"
    }
}

# 1. Resource Group
Write-Host "==> Vytvaram/overujem Resource Group '$ResourceGroup' ($Location)..." -ForegroundColor Cyan
Run-Az @("group", "create", "--name", $ResourceGroup, "--location", $Location, "--output", "none")

# 2. Volitelne: Azure Database for PostgreSQL Flexible Server
if ($CreatePostgres) {
    if (-not $PgAdminPassword) {
        throw "Pri pouziti -CreatePostgres zadaj aj -PgAdminPassword."
    }
    Write-Host "==> Vytvaram/overujem Azure PostgreSQL Flexible Server '$PgServerName'..." -ForegroundColor Cyan
    $pgExists = az postgres flexible-server show --resource-group $ResourceGroup --name $PgServerName --output none 2>$null
    if ($LASTEXITCODE -ne 0) {
        Run-Az @(
            "postgres", "flexible-server", "create",
            "--resource-group", $ResourceGroup,
            "--name", $PgServerName,
            "--location", $Location,
            "--admin-user", $PgAdminUser,
            "--admin-password", $PgAdminPassword,
            "--sku-name", "Standard_B1ms",
            "--tier", "Burstable",
            "--storage-size", "32",
            "--version", "16",
            "--public-access", "0.0.0.0",
            "--database-name", $PgDbName,
            "--yes"
        )
        Write-Host "    Azure PostgreSQL vytvoreny: $PgServerName.postgres.database.azure.com" -ForegroundColor Green
    } else {
        Write-Host "    Azure PostgreSQL '$PgServerName' uz existuje." -ForegroundColor Yellow
    }

    if (-not $EnvMap.ContainsKey("DATABASE_URL")) {
        $encodedPwd = [System.Uri]::EscapeDataString($PgAdminPassword)
        $EnvMap["DATABASE_URL"] = "postgresql://${PgAdminUser}:${encodedPwd}@${PgServerName}.postgres.database.azure.com:5432/${PgDbName}?sslmode=require"
    }
}

# 3. Azure Container Registry (ACR)
Write-Host "==> Vytvaram/overujem Azure Container Registry '$AcrName'..." -ForegroundColor Cyan
$acrExists = az acr show --resource-group $ResourceGroup --name $AcrName --output none 2>$null
if ($LASTEXITCODE -ne 0) {
    Run-Az @(
        "acr", "create",
        "--resource-group", $ResourceGroup,
        "--name", $AcrName,
        "--sku", "Basic",
        "--admin-enabled", "true",
        "--output", "none"
    )
} else {
    Run-Az @("acr", "update", "--name", $AcrName, "--admin-enabled", "true", "--output", "none")
}

$acrServer = (az acr show --resource-group $ResourceGroup --name $AcrName --query "loginServer" -o tsv).Trim()
$acrUser = (az acr credential show --resource-group $ResourceGroup --name $AcrName --query "username" -o tsv).Trim()
$acrPass = (az acr credential show --resource-group $ResourceGroup --name $AcrName --query "passwords[0].value" -o tsv).Trim()

# 4. Remote Docker build v Azure (bez lokalneho Dockeru)
$imageFull = "${acrServer}/${AppName}:${ImageTag}"
Write-Host "==> Buildujem Docker image v ACR: $imageFull ..." -ForegroundColor Cyan
Run-Az @(
    "acr", "build",
    "--registry", $AcrName,
    "--image", "${AppName}:${ImageTag}",
    "--image", "${AppName}:latest",
    "--no-logs",
    $RepoRoot.Path
)

# 5. Container Apps Environment
Write-Host "==> Vytvaram/overujem Container Apps Environment '$ContainerAppEnv'..." -ForegroundColor Cyan
$envExists = az containerapp env show --resource-group $ResourceGroup --name $ContainerAppEnv --output none 2>$null
if ($LASTEXITCODE -ne 0) {
    Run-Az @(
        "containerapp", "env", "create",
        "--name", $ContainerAppEnv,
        "--resource-group", $ResourceGroup,
        "--location", $Location,
        "--output", "none"
    )
}

# Rozdelenie premennych na citlive (secrets) a bezne (env-vars)
$SecretKeyPatterns = @(
    "SECRET", "PASSWORD", "KEY", "TOKEN", "DATABASE_URL"
)

$SecretArgs = @()
$EnvVarArgs = @("PORT=8080")

foreach ($key in ($EnvMap.Keys | Sort-Object)) {
    if ($key -eq "PORT") { continue }
    $val = $EnvMap[$key]
    $isSecret = $false
    foreach ($pat in $SecretKeyPatterns) {
        if ($key.ToUpper().Contains($pat)) {
            $isSecret = $true
            break
        }
    }
    if ($isSecret) {
        # Nazov secretu v ACA: len male pismena, cisla a pomlcky
        $secName = ($key.ToLower() -replace "[^a-z0-9-]", "-")
        $SecretArgs += "${secName}=${val}"
        $EnvVarArgs += "${key}=secretref:${secName}"
    } else {
        $EnvVarArgs += "${key}=${val}"
    }
}

# 6. Vytvorenie alebo aktualizacia Container App
Write-Host "==> Nasadzujem Container App '$AppName'..." -ForegroundColor Cyan
$appExists = az containerapp show --resource-group $ResourceGroup --name $AppName --output none 2>$null
if ($LASTEXITCODE -ne 0) {
    $createArgs = @(
        "containerapp", "create",
        "--name", $AppName,
        "--resource-group", $ResourceGroup,
        "--environment", $ContainerAppEnv,
        "--image", $imageFull,
        "--registry-server", $acrServer,
        "--registry-username", $acrUser,
        "--registry-password", $acrPass,
        "--ingress", "external",
        "--target-port", "8080",
        "--transport", "auto",
        "--cpu", $Cpu,
        "--memory", $Memory,
        "--min-replicas", "$MinReplicas",
        "--max-replicas", "$MaxReplicas",
        "--output", "none"
    )
    if ($SecretArgs.Count -gt 0) {
        $createArgs += "--secrets"
        $createArgs += $SecretArgs
    }
    if ($EnvVarArgs.Count -gt 0) {
        $createArgs += "--env-vars"
        $createArgs += $EnvVarArgs
    }
    Run-Az $createArgs
} else {
    if ($SecretArgs.Count -gt 0) {
        $secCmd = @("containerapp", "secret", "set", "--name", $AppName, "--resource-group", $ResourceGroup, "--secrets") + $SecretArgs + @("--output", "none")
        Run-Az $secCmd
    }
    $updateArgs = @(
        "containerapp", "update",
        "--name", $AppName,
        "--resource-group", $ResourceGroup,
        "--image", $imageFull,
        "--cpu", $Cpu,
        "--memory", $Memory,
        "--min-replicas", "$MinReplicas",
        "--max-replicas", "$MaxReplicas",
        "--output", "none"
    )
    if ($EnvVarArgs.Count -gt 0) {
        $updateArgs += "--set-env-vars"
        $updateArgs += $EnvVarArgs
    }
    Run-Az $updateArgs
}

$fqdn = (az containerapp show --resource-group $ResourceGroup --name $AppName --query "properties.configuration.ingress.fqdn" -o tsv).Trim()
$appUrl = "https://$fqdn"

Write-Host ""
Write-Host "============================================================" -ForegroundColor Green
Write-Host "  DEPLOY NA AZURE USPESNY!" -ForegroundColor Green
Write-Host "  URL: $appUrl" -ForegroundColor Green
Write-Host "============================================================" -ForegroundColor Green
Write-Host ""
Write-Host "==> Overujem /health a /health/config..." -ForegroundColor Cyan
try {
    $health = Invoke-RestMethod -Uri "$appUrl/health" -Method Get -TimeoutSec 30
    Write-Host "  /health        -> $($health | ConvertTo-Json -Compress)" -ForegroundColor Green
    $cfg = Invoke-RestMethod -Uri "$appUrl/health/config" -Method Get -TimeoutSec 30
    Write-Host "  /health/config -> $($cfg | ConvertTo-Json -Compress)" -ForegroundColor Green
} catch {
    Write-Warning "Nepodarilo sa overit health endpoint (kontajner mozno este startuje): $_"
    Write-Host "Logy pozries prikazom: az containerapp logs show -n $AppName -g $ResourceGroup --follow"
}
