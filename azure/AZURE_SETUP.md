# Paralelný beh na Microsoft Azure (ekvivalent Google Cloud Run)

Tento návod pripravuje aplikáciu tak, aby mohla bežať **súbežne na Azure aj na Google Cloud** na rovnakom princípe, bez zásahu do existujúcej GCP produkcie, a neskôr umožnila plynulý presun z GCP na Azure.

---

## 1. Mapovanie architektúry (1:1)

| Google Cloud (aktuálne) | Microsoft Azure (ekvivalent) | Poznámka |
|---|---|---|
| **Cloud Run** | **Azure Container Apps (ACA)** | Rovnaký Docker image (`Dockerfile`), automatické HTTPS, WebSockets, škálovanie od `0` alebo `1` inštancie |
| **Artifact Registry** | **Azure Container Registry (ACR)** | Remote build cez `az acr build` (netreba lokálny Docker) |
| **Cloud SQL (PostgreSQL)** | **Azure Database for PostgreSQL – Flexible Server** | `database.py` už podporuje štandardný `DATABASE_URL` s SSL |
| Región `europe-west3` (Frankfurt) | Región `germanywestcentral` (Frankfurt) | Rovnaké mesto = minimálna latencia aj pri zdieľanej DB |

---

## 2. Ako to rozbehnúť súbežne (Fáza 1 – bez dopadu na GCP)

Počas súbežného behu nechaj Azure pripojený na **tú istú databázu** (cez `DATABASE_URL`), ktorú používa GCP/Supabase. Obe prostredia tak uvidia rovnaké rezervácie, klientov aj peňaženky.

### Krok 1: Nainštaluj Azure CLI a prihlás sa
```powershell
winget install -e --id Microsoft.AzureCLI
az login
```
Ak máš viac Azure subscriptionov, vyber správnu:
```powershell
az account list --output table
az account set --subscription "<SUBSCRIPTION_ID>"
```

### Krok 2: Priprav env premenné
Skopíruj šablónu `azure/env.azure.example` do `azure/.env.azure` (je v `.gitignore`, nepushuje sa do Gitu) a doplň rovnaké hodnoty ako máš v Google Cloud Run:
```powershell
Copy-Item azure\env.azure.example azure\.env.azure
```
> **Poznámka k DB:** Ak sa pripájaš na existujúci Google Cloud SQL z Azure, buď použi Supabase PostgreSQL pooler `DATABASE_URL`, alebo povoľ prístup do Cloud SQL (prípadne rovno v Fáze 2 vytvor Azure PostgreSQL).

### Krok 3: Spusti deploy skript
```powershell
.\azure\deploy.ps1
```
- Predvolene nasadí s `-MinReplicas 0` (v pohotovostnom režime takmer zadarmo, zobudí sa až keď zavoláš URL).
- Pred ostrou prevádzkou na hlasové hovory prepni na `-MinReplicas 1`, aby nevznikalo meškanie pri studenom štarte (cold start):
  ```powershell
  .\azure\deploy.ps1 -MinReplicas 1
  ```
- Skript na konci vypíše verejnú HTTPS adresu `https://hlasovy-asistent.<...>.azurecontainerapps.io` a overí `/health` a `/health/config`.

> **Pozor na unikátnosť ACR mena:** Názov Container Registry (`-AcrName`) musí byť globálne unikátny v celom Azure. Ak by `acrhlasovyasistent` bolo obsadené, spusti:
> `.\azure\deploy.ps1 -AcrName "acrteliohlasovy01"`

---

## 3. Neskorší presun z Google Cloud na Azure (Fáza 2)

### A) Presun databázy na Azure PostgreSQL (voliteľné)
1. Vytvor Azure PostgreSQL Flexible Server jedným prepínačom:
   ```powershell
   .\azure\deploy.ps1 -CreatePostgres -PgAdminPassword "<SILNE_HESLO>"
   ```
2. Inicializuj schému pomocou existujúceho skriptu `migrations/complete_cloudsql_init.sql` (cez `psql` alebo `pg_dump` z Cloud SQL → `pg_restore` do Azure PostgreSQL).
3. Aktualizuj `DATABASE_URL` v `azure/.env.azure` na `postgresql://telio_app:<HESLO>@pg-hlasovy-asistent.postgres.database.azure.com:5432/telio?sslmode=require` a znova spusti `.\azure\deploy.ps1 -MinReplicas 1`.

### B) Prepnutie hovorov a webhookov na Azure URL
Stačí v externých službách zmeniť `<gcp-url>` na `<azure-url>` (alebo napojiť vlastnú doménu priamo v Azure Container Apps):
1. **ElevenLabs – Conversation Initiation Webhook:**
   `POST https://<azure-host>/api/prompt-config?tenant=ntc` (hlavička `X-ElevenLabs-Webhook-Secret` ostáva rovnaká)
2. **ElevenLabs – Server Tools:**
   - `https://<azure-host>/api/ntc-create-booking`
   - `https://<azure-host>/api/ntc-upcoming-bookings`
   - `https://<azure-host>/api/ntc-cancel-booking`
   - (a prípadné ostatné tool endpointy)
3. **Twilio – Voice Webhook** (ak používaš Twilio):
   `https://<azure-host>/twilio/voice`

### C) Automatický deploy cez GitHub Actions (voliteľné)
Workflow je pripravený v `.github/workflows/deploy-azure.yml`:
1. Vytvor Service Principal v Azure:
   ```powershell
   az ad sp create-for-rbac --name "gh-hlasovy-asistent" --role contributor --scopes /subscriptions/<SUBSCRIPTION_ID>/resourceGroups/rg-hlasovy-asistent --sdk-auth
   ```
2. Výstupný JSON ulož v GitHub repozitári do **Settings → Secrets → Actions** pod názvom `AZURE_CREDENTIALS`.
3. Potom môžeš kedykoľvek spustiť deploy ručne cez **Actions → Deploy to Azure Container Apps → Run workflow** (alebo pushom do vetvy `azure-deploy`).
