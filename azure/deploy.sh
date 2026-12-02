#!/usr/bin/env bash
set -euo pipefail

# Nasadenie Hlasovy Asistent (FastAPI + Docker) na Azure Container Apps z Bash / Azure Cloud Shell
# Pouzitie:
#   chmod +x azure/deploy.sh
#   ./azure/deploy.sh
#   MIN_REPLICAS=1 ./azure/deploy.sh

RESOURCE_GROUP="${RESOURCE_GROUP:-rg-hlasovy-asistent}"
LOCATION="${LOCATION:-germanywestcentral}"
ACR_NAME="${ACR_NAME:-acrhlasovyasistent}"
CONTAINER_APP_ENV="${CONTAINER_APP_ENV:-cae-hlasovy-asistent}"
APP_NAME="${APP_NAME:-hlasovy-asistent}"
ENV_FILE="${ENV_FILE:-azure/.env.azure}"
MIN_REPLICAS="${MIN_REPLICAS:-0}"
MAX_REPLICAS="${MAX_REPLICAS:-5}"
CPU="${CPU:-1.0}"
MEMORY="${MEMORY:-2.0Gi}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
ENV_FILE_PATH="${ENV_FILE}"
[[ "${ENV_FILE_PATH}" != /* ]] && ENV_FILE_PATH="${REPO_ROOT}/${ENV_FILE}"

echo "==> Kontrolujem Azure prihlasenie..."
az account show --query "{name:name, id:id}" -o table

echo "==> Kontrolujem Azure CLI extension 'containerapp'..."
az extension add --name containerapp --upgrade --only-show-errors >/dev/null 2>&1 || true

GIT_SHA="$(git -C "${REPO_ROOT}" rev-parse --short HEAD 2>/dev/null || echo 'local')"
IMAGE_TAG="${IMAGE_TAG:-${GIT_SHA}-$(date +%Y%m%d%H%M)}"

echo "==> Vytvaram/overujem Resource Group '${RESOURCE_GROUP}' (${LOCATION})..."
az group create --name "${RESOURCE_GROUP}" --location "${LOCATION}" -o none

echo "==> Vytvaram/overujem Azure Container Registry '${ACR_NAME}'..."
if ! az acr show --resource-group "${RESOURCE_GROUP}" --name "${ACR_NAME}" -o none 2>/dev/null; then
  az acr create \
    --resource-group "${RESOURCE_GROUP}" \
    --name "${ACR_NAME}" \
    --sku Basic \
    --admin-enabled true \
    -o none
else
  az acr update --name "${ACR_NAME}" --admin-enabled true -o none
fi

ACR_SERVER="$(az acr show --resource-group "${RESOURCE_GROUP}" --name "${ACR_NAME}" --query loginServer -o tsv)"
ACR_USER="$(az acr credential show --resource-group "${RESOURCE_GROUP}" --name "${ACR_NAME}" --query username -o tsv)"
ACR_PASS="$(az acr credential show --resource-group "${RESOURCE_GROUP}" --name "${ACR_NAME}" --query 'passwords[0].value' -o tsv)"

IMAGE_FULL="${ACR_SERVER}/${APP_NAME}:${IMAGE_TAG}"
echo "==> Buildujem Docker image v ACR: ${IMAGE_FULL} ..."
az acr build \
  --registry "${ACR_NAME}" \
  --image "${APP_NAME}:${IMAGE_TAG}" \
  --image "${APP_NAME}:latest" \
  "${REPO_ROOT}"

echo "==> Vytvaram/overujem Container Apps Environment '${CONTAINER_APP_ENV}'..."
if ! az containerapp env show --resource-group "${RESOURCE_GROUP}" --name "${CONTAINER_APP_ENV}" -o none 2>/dev/null; then
  az containerapp env create \
    --name "${CONTAINER_APP_ENV}" \
    --resource-group "${RESOURCE_GROUP}" \
    --location "${LOCATION}" \
    -o none
fi

SECRET_ARGS=()
ENV_VAR_ARGS=("PORT=8080")

if [[ -f "${ENV_FILE_PATH}" ]]; then
  echo "==> Nacitavam premenne z ${ENV_FILE_PATH}..."
  while IFS= read -r raw_line || [[ -n "${raw_line}" ]]; do
    line="${raw_line%$'\r'}"
    [[ -z "${line}" || "${line}" =~ ^[[:space:]]*# ]] && continue
    [[ "${line}" != *"="* ]] && continue
    key="${line%%=*}"
    val="${line#*=}"
    key="$(echo "${key}" | xargs)"
    # Odstranenie okolitych uvodzoviek
    if [[ "${val}" == \"*\" && "${val}" == *\" ]] || [[ "${val}" == \'*\' && "${val}" == *\' ]]; then
      val="${val:1:${#val}-2}"
    fi
    [[ -z "${val}" || "${key}" == "PORT" ]] && continue

    upper_key="${key^^}"
    if [[ "${upper_key}" == *SECRET* || "${upper_key}" == *PASSWORD* || "${upper_key}" == *KEY* || "${upper_key}" == *TOKEN* || "${upper_key}" == *DATABASE_URL* ]]; then
      sec_name="$(echo "${key,,}" | tr -c 'a-z0-9-' '-' | sed 's/-$//')"
      SECRET_ARGS+=("${sec_name}=${val}")
      ENV_VAR_ARGS+=("${key}=secretref:${sec_name}")
    else
      ENV_VAR_ARGS+=("${key}=${val}")
    fi
  done < "${ENV_FILE_PATH}"
else
  echo "UPOZORNENIE: Subor ${ENV_FILE_PATH} neexistuje. Premenne sa nenastavia."
fi

echo "==> Nasadzujem Container App '${APP_NAME}'..."
if ! az containerapp show --resource-group "${RESOURCE_GROUP}" --name "${APP_NAME}" -o none 2>/dev/null; then
  CMD=(
    az containerapp create
    --name "${APP_NAME}"
    --resource-group "${RESOURCE_GROUP}"
    --environment "${CONTAINER_APP_ENV}"
    --image "${IMAGE_FULL}"
    --registry-server "${ACR_SERVER}"
    --registry-username "${ACR_USER}"
    --registry-password "${ACR_PASS}"
    --ingress external
    --target-port 8080
    --transport auto
    --cpu "${CPU}"
    --memory "${MEMORY}"
    --min-replicas "${MIN_REPLICAS}"
    --max-replicas "${MAX_REPLICAS}"
    -o none
  )
  (( ${#SECRET_ARGS[@]} > 0 )) && CMD+=(--secrets "${SECRET_ARGS[@]}")
  (( ${#ENV_VAR_ARGS[@]} > 0 )) && CMD+=(--env-vars "${ENV_VAR_ARGS[@]}")
  "${CMD[@]}"
else
  if (( ${#SECRET_ARGS[@]} > 0 )); then
    az containerapp secret set --name "${APP_NAME}" --resource-group "${RESOURCE_GROUP}" --secrets "${SECRET_ARGS[@]}" -o none
  fi
  CMD=(
    az containerapp update
    --name "${APP_NAME}"
    --resource-group "${RESOURCE_GROUP}"
    --image "${IMAGE_FULL}"
    --cpu "${CPU}"
    --memory "${MEMORY}"
    --min-replicas "${MIN_REPLICAS}"
    --max-replicas "${MAX_REPLICAS}"
    -o none
  )
  (( ${#ENV_VAR_ARGS[@]} > 0 )) && CMD+=(--set-env-vars "${ENV_VAR_ARGS[@]}")
  "${CMD[@]}"
fi

FQDN="$(az containerapp show --resource-group "${RESOURCE_GROUP}" --name "${APP_NAME}" --query properties.configuration.ingress.fqdn -o tsv)"
APP_URL="https://${FQDN}"

echo ""
echo "============================================================"
echo "  DEPLOY NA AZURE USPESNY!"
echo "  URL: ${APP_URL}"
echo "============================================================"
echo ""
echo "==> Overujem /health a /health/config..."
curl -fsSL "${APP_URL}/health" || true
echo ""
curl -fsSL "${APP_URL}/health/config" || true
echo ""
