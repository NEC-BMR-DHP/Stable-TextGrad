#!/usr/bin/env bash
# Diagnose LiteLLM connectivity.
#
# When the TextGrad engine fails, it reports only "APIConnectionError: Connection error."
# (the OpenAI SDK hides the cause), so check each layer from the bottom up to
# locate the failure. Bash and coreutils are enough, even if the virtual environment is broken.
# For the HTTP check, use the first working option: curl, python3 / python
# (standard library only), or Bash's /dev/tcp. In python:*-slim-based containers
# (docker-jupyter), where neither curl nor ping is installed, don't mistake a missing
# tool for an unresponsive LiteLLM (without curl, an empty HTTP status used to report "no response").
#
#   Usage: bash bash_scripts/check_litellm.sh [base_url]
#           bash bash_scripts/check_litellm.sh http://10.56.27.23:4000/v1
#
# Base URL: argument > LITELLM_BASE_URL in the environment > LITELLM_BASE_URL in .env > http://localhost:4000/v1
#           (the environment takes precedence over .env, as with load_dotenv(override=False) in the experiments).
# API key: LITELLM_API_KEY in the environment > LITELLM_API_KEY in .env > dummy (the same order as the experiment engine).
#          Send the key because /models returns 401 without it when LiteLLM has a master_key.
# Timeout: LITELLM_CHECK_TIMEOUT seconds (default: 10), applied separately to the TCP and HTTP checks.
#
# Exit codes: 0 = LiteLLM is healthy; 1 = a check failed (the verdict identifies the failing layer).
#             The calling run_*.sh scripts treat only 1 as "unreachable"; any other
#             nonzero exit code means the check script itself failed.
#
# NOTE: Save with LF line endings. With CRLF, Bash reads the trailing \r as part
#       of the command and stops with a syntax error (exit code 2). .gitattributes /
#       .editorconfig enforce LF for *.sh files.
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1

CHECK_TIMEOUT="${LITELLM_CHECK_TIMEOUT:-10}"

# --- 1. Determine the endpoint -----------------------------------------------
# Sourcing .env would import other variables, so extract only the line we need.
# Strip surrounding quotes, leading and trailing whitespace, and the \r from CRLF.
env_file_value() {
  [[ -f .env ]] || return 0
  grep -E "^[[:space:]]*(export[[:space:]]+)?$1=" .env \
    | tail -n1 \
    | sed -E 's/^[^=]*=//; s/\r$//; s/^[[:space:]]*//; s/[[:space:]]*$//; s/^["'"'"']//; s/["'"'"']$//'
}

if [[ -n "${1:-}" ]]; then
  BASE_URL="$1"
  BASE_URL_SOURCE="argument"
elif [[ -n "${LITELLM_BASE_URL:-}" ]]; then
  BASE_URL="$LITELLM_BASE_URL"
  BASE_URL_SOURCE="environment variable LITELLM_BASE_URL"
else
  BASE_URL="$(env_file_value LITELLM_BASE_URL)"
  BASE_URL_SOURCE=".env"
fi
if [[ -z "$BASE_URL" ]]; then
  BASE_URL="http://localhost:4000/v1"
  BASE_URL_SOURCE="default; LITELLM_BASE_URL is not set"
fi
BASE_URL="${BASE_URL%/}"
MODELS_URL="$BASE_URL/models"

API_KEY="${LITELLM_API_KEY:-$(env_file_value LITELLM_API_KEY)}"
API_KEY="${API_KEY:-dummy}"

# Extract the host and port from http://host:port/v1.
HOSTPORT="${BASE_URL#*://}"; HOSTPORT="${HOSTPORT%%/*}"
HOST="${HOSTPORT%%:*}"
PORT="${HOSTPORT##*:}"
if [[ "$PORT" == "$HOST" ]]; then
  if [[ "$BASE_URL" == https://* ]]; then PORT=443; else PORT=80; fi
fi

# --- 2. Proxy settings ------------------------------------------------------
# This check always connects directly (no proxy). The experiments also connect
# directly by adding the host to NO_PROXY in the TextGrad LiteLLM engine and
# api_config.litellm_vllm_api_config (DSPy). Disable this with LITELLM_BYPASS_PROXY=0. For other clients, only report the proxy settings.
PROXY_SETTINGS=""
for var in HTTP_PROXY http_proxy HTTPS_PROXY https_proxy ALL_PROXY all_proxy; do
  [[ -n "${!var:-}" ]] && PROXY_SETTINGS+="${PROXY_SETTINGS:+  }$var=${!var}"
done

# Check whether HOST matches an entry in NO_PROXY / no_proxy (exact match, "*", or ".domain" suffix).
host_in_no_proxy() {
  local entry entries=()
  IFS=',' read -r -a entries <<<"${NO_PROXY:-},${no_proxy:-}"
  for entry in "${entries[@]}"; do
    entry="${entry//[[:space:]]/}"
    [[ -z "$entry" ]] && continue
    [[ "$entry" == "*" || "$entry" == "$HOST" ]] && return 0
    [[ "$entry" == .* && "$HOST" == *"$entry" ]] && return 0
  done
  return 1
}

# --- 3. HTTP clients --------------------------------------------------------
# http_get_<client> URL prints the HTTP status code on one line to stdout and
# writes the body to BODY_FILE. With no HTTP response (e.g. connection failure or timeout), it prints 000.
# If the client itself fails to run, it prints nothing so run_http_check can try the next option.
# Each client ignores proxy environment variables, connects directly, and sends Authorization: Bearer <API_KEY>.
BODY_FILE="$(mktemp "${TMPDIR:-/tmp}/litellm_models.XXXXXX" 2>/dev/null || echo "${TMPDIR:-/tmp}/litellm_models.$$")"
trap 'rm -f "$BODY_FILE" "$BODY_FILE.raw"' EXIT

PYTHON_BIN=""
for candidate in python3 python; do
  if command -v "$candidate" >/dev/null 2>&1; then
    PYTHON_BIN="$candidate"
    break
  fi
done

http_get_curl() {
  # -w prints 000 even if the connection fails; it is empty only if curl could not run.
  curl -s -o "$BODY_FILE" -w '%{http_code}' --noproxy '*' --max-time "$CHECK_TIMEOUT" \
       -H "Authorization: Bearer $API_KEY" "$1" 2>/dev/null
}

# Code passed to Python (standard library only; do not include single quotes).
PY_HTTP_GET='
import sys, urllib.error, urllib.request
url, out, timeout, key = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
request = urllib.request.Request(url, headers={"Authorization": "Bearer " + key})
code, body = "000", b""
try:
    with opener.open(request, timeout=timeout) as response:
        code, body = str(response.status), response.read()
except urllib.error.HTTPError as error:
    code = str(error.code)
    try:
        body = error.read()
    except Exception:
        pass
except Exception:
    pass
with open(out, "wb") as handle:
    handle.write(body)
print(code)
'

http_get_python() {
  "$PYTHON_BIN" -c "$PY_HTTP_GET" "$1" "$BODY_FILE" "$CHECK_TIMEOUT" "$API_KEY" 2>/dev/null
}

http_get_devtcp() {
  local url="$1" rest hostport path host port first="" status=""
  [[ "$url" == http://* ]] || return 0   # /dev/tcp does not support TLS.
  rest="${url#http://}"
  hostport="${rest%%/*}"
  if [[ "$rest" == */* ]]; then path="/${rest#*/}"; else path="/"; fi
  host="${hostport%%:*}"; port="${hostport##*:}"
  [[ "$port" == "$host" ]] && port=80
  # With HTTP/1.0 and Connection: close, the server closes the connection after responding, so cat exits.
  # There is no chunked transfer encoding. If there is no response, timeout stops the command.
  timeout "$CHECK_TIMEOUT" bash -c '
    exec 3<>"/dev/tcp/$1/$2" || exit 1
    printf "GET %s HTTP/1.0\r\nHost: %s\r\nAuthorization: Bearer %s\r\nAccept: application/json\r\nConnection: close\r\n\r\n" "$3" "$1:$2" "$4" >&3
    cat <&3
  ' _ "$host" "$port" "$path" "$API_KEY" >"$BODY_FILE.raw" 2>/dev/null
  IFS= read -r first <"$BODY_FILE.raw"
  first="${first%$'\r'}"
  if [[ "$first" =~ ^HTTP/[0-9.]+[[:space:]]+([0-9]{3}) ]]; then
    status="${BASH_REMATCH[1]}"
  fi
  # Keep only what follows the blank line separating headers from the body.
  tr -d '\r' <"$BODY_FILE.raw" | sed '1,/^$/d' >"$BODY_FILE"
  rm -f "$BODY_FILE.raw"
  echo "${status:-000}"
}

client_label() {
  case "$1" in
    curl)   echo "curl" ;;
    python) echo "$PYTHON_BIN (urllib)" ;;
    devtcp) echo "bash /dev/tcp" ;;
  esac
}

# Try MODELS_URL with curl, python, then /dev/tcp to set CODE / HTTP_CLIENT.
# Record unavailable options and their reasons in UNAVAILABLE_CLIENTS.
run_http_check() {
  local client code
  CODE=""; HTTP_CLIENT=""; UNAVAILABLE_CLIENTS=""
  for client in curl python devtcp; do
    case "$client" in
      curl)
        if ! command -v curl >/dev/null 2>&1; then
          UNAVAILABLE_CLIENTS+="${UNAVAILABLE_CLIENTS:+, }curl (not installed)"
          continue
        fi ;;
      python)
        if [[ -z "$PYTHON_BIN" ]]; then
          UNAVAILABLE_CLIENTS+="${UNAVAILABLE_CLIENTS:+, }python3/python (not installed)"
          continue
        fi ;;
      devtcp)
        if [[ "$MODELS_URL" != http://* ]]; then
          UNAVAILABLE_CLIENTS+="${UNAVAILABLE_CLIENTS:+, }bash /dev/tcp (cannot do https)"
          continue
        fi ;;
    esac
    code="$("http_get_$client" "$MODELS_URL")"
    code="${code//[^0-9]/}"   # Strip non-digits, including the \r that Python on Windows may add.
    if [[ "$code" =~ ^[0-9]{3}$ ]]; then
      CODE="$code"
      HTTP_CLIENT="$(client_label "$client")"
      return 0
    fi
    UNAVAILABLE_CLIENTS+="${UNAVAILABLE_CLIENTS:+, }$(client_label "$client") (failed to run)"
  done
  return 1
}

# ============================================================================
echo "=== LiteLLM connectivity check ==========================================="
echo "base_url : $BASE_URL  ($BASE_URL_SOURCE)"
echo "host:port: $HOST:$PORT"
echo "proxy    : ${PROXY_SETTINGS:-(none)}"
echo "NO_PROXY : ${NO_PROXY:-(unset)}   no_proxy: ${no_proxy:-(unset)}"
if [[ -n "$PROXY_SETTINGS" ]] && ! host_in_no_proxy; then
  NO_PROXY_NOW="${NO_PROXY:-${no_proxy:-}}"
  echo "  NOTE : $HOST is not in NO_PROXY. This check connects directly and the experiment"
  echo "         scripts add it to NO_PROXY themselves (LITELLM_BYPASS_PROXY=1), but other"
  echo "         clients in this shell (curl, notebooks) would go through the proxy. To bypass it:"
  echo "           export NO_PROXY=${NO_PROXY_NOW:+$NO_PROXY_NOW,}$HOST no_proxy=${NO_PROXY_NOW:+$NO_PROXY_NOW,}$HOST"
fi
echo

# --- 4. L3: Is the host up? --------------------------------------------------
echo "--- [1/4] ping (is the host up?) ---"
if ! command -v ping >/dev/null 2>&1; then
  echo "  SKIP : ping is not installed here (not conclusive; the TCP check below decides)"
elif ping -c 2 -W 2 "$HOST" >/dev/null 2>&1; then
  echo "  OK   : $HOST responds to ICMP"
else
  echo "  WARN : no ICMP reply (ICMP may simply be blocked; not conclusive)"
fi
echo

# --- 5. L4: Is the port open? ------------------------------------------------
# REFUSED means the litellm container is down. Even when the port is OPEN, Docker
# may expose it while the service is not responding (e.g. during a restart), so check HTTP too.
echo "--- [2/4] TCP $PORT (is litellm listening?) ---"
if timeout "$CHECK_TIMEOUT" bash -c 'exec 3<>"/dev/tcp/$1/$2"' _ "$HOST" "$PORT" 2>/dev/null; then
  TCP_STATE="open"
  echo "  OK   : $HOST:$PORT is OPEN (accepts TCP connections)"
else
  RC=$?
  if [[ $RC -eq 124 ]]; then
    TCP_STATE="timeout"
    echo "  FAIL : TIMEOUT after ${CHECK_TIMEOUT}s -> packets dropped. Suspect a firewall or a host that is down."
  else
    TCP_STATE="refused"
    echo "  FAIL : REFUSED -> host is up but nothing is listening on $PORT."
    echo "         => the 'litellm' container is not running."
  fi
fi
echo

# --- 6. L7: Is HTTP responding? ---------------------------------------------
echo "--- [3/4] HTTP GET $MODELS_URL (direct, no proxy) ---"
HTTP_STATE="skipped"
if [[ "$TCP_STATE" == "open" ]]; then
  run_http_check
  [[ -n "$UNAVAILABLE_CLIENTS" ]] && echo "  note : not used: $UNAVAILABLE_CLIENTS"
  case "$CODE" in
    200)
      HTTP_STATE="ok"
      echo "  OK   : HTTP 200 (via $HTTP_CLIENT)"
      echo "  models reported by LiteLLM:"
      # Use grep to extract IDs so the check works even without jq.
      MODELS="$(grep -o '"id"[[:space:]]*:[[:space:]]*"[^"]*"' "$BODY_FILE" | sed 's/.*"\([^"]*\)"$/\1/')"
      if [[ -n "$MODELS" ]]; then
        while IFS= read -r model; do echo "           - $model"; done <<<"$MODELS"
      else
        echo "           (could not parse the model list)"
      fi
      ;;
    401|403)
      HTTP_STATE="auth"
      echo "  FAIL : HTTP $CODE (via $HTTP_CLIENT) -> LiteLLM answers, but rejected the API key."
      ;;
    000)
      HTTP_STATE="noreply"
      echo "  FAIL : no HTTP response within ${CHECK_TIMEOUT}s (via $HTTP_CLIENT),"
      echo "         although $HOST:$PORT accepted the TCP connection."
      ;;
    404)
      HTTP_STATE="notfound"
      echo "  FAIL : HTTP 404 (via $HTTP_CLIENT) -> something answers on $PORT, but not $MODELS_URL."
      ;;
    5??)
      HTTP_STATE="server"
      echo "  FAIL : HTTP $CODE (via $HTTP_CLIENT) -> LiteLLM answers, but with a server error."
      ;;
    "")
      HTTP_STATE="unchecked"
      echo "  FAIL : no HTTP client could be run here, so HTTP was NOT checked."
      ;;
    *)
      HTTP_STATE="other"
      echo "  FAIL : HTTP $CODE (via $HTTP_CLIENT)"
      ;;
  esac
  if [[ "$HTTP_STATE" != "ok" && -s "$BODY_FILE" ]]; then
    echo "  response body (first lines):"
    { head -c 2000 "$BODY_FILE"; echo; } | sed '/^[[:space:]]*$/d' | head -n 5 | sed 's/^/         /'
  fi
else
  echo "  SKIP : TCP is already down, HTTP cannot succeed."
fi
echo

# --- 7. Container status ----------------------------------------------------
# Show commands for direct execution locally or through ssh on a remote host.
echo "--- [4/4] container status ---"
COMPOSE_DIR=""
for d in ~/docker-litellm-vllm_multi-GPUs ~/docker-litellm-vllm_single-GPU ~/docker-litellm-vllm; do
  [[ -f "$d/docker-compose.yml" ]] && COMPOSE_DIR="$d" && break
done

if [[ -n "$COMPOSE_DIR" ]] && command -v docker >/dev/null 2>&1; then
  echo "  compose dir: $COMPOSE_DIR"
  ( cd "$COMPOSE_DIR" && docker compose ps ) 2>&1 | sed 's/^/  /'
  echo
  echo "  --- last 30 lines of litellm ---"
  ( cd "$COMPOSE_DIR" && docker compose logs --tail 30 litellm ) 2>&1 | sed 's/^/  /'
  echo
  echo "  --- last 30 lines of vllm-worker-0 ---"
  # litellm has depends_on: vllm-worker-0 (service_healthy), so
  # litellm won't start if the worker is unhealthy.
  ( cd "$COMPOSE_DIR" && docker compose logs --tail 30 vllm-worker-0 ) 2>&1 | sed 's/^/  /'
  echo
  echo "  --- GPU ---"
  nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv 2>&1 | sed 's/^/  /'
else
  echo "  no compose dir (or no docker) here. Run this on $HOST, or:"
  echo "    ssh $HOST 'cd <compose-dir> && docker compose ps'"
  echo "    ssh $HOST 'cd <compose-dir> && docker compose logs --tail 50 litellm vllm-worker-0'"
  echo "    ssh $HOST nvidia-smi"
fi
echo

# --- 8. Summary -------------------------------------------------------------
# Report the cause based on the layer where the failure occurred.
# (Previously this said "port stays closed" even when TCP was OPEN.)
echo "=== verdict =============================================================="
if [[ "$TCP_STATE" == "open" && "$HTTP_STATE" == "ok" ]]; then
  echo "LiteLLM is healthy. Re-run your experiment."
  exit 0
fi

echo "LiteLLM is NOT usable at $BASE_URL ($BASE_URL_SOURCE)."
echo
case "$TCP_STATE/$HTTP_STATE" in
  refused/*)
    cat <<EOF
Nothing is listening on $HOST:$PORT, i.e. the litellm container is not running.
Most likely cause, in order:
  1. vllm-worker-0 is unhealthy (OOM / still loading the model / bad VLLM_MODEL).
     docker-compose.yml has:  depends_on: vllm-worker-0: condition: service_healthy
     so litellm never starts and port $PORT stays closed.
  2. The whole stack is down       -> docker compose up -d
  3. LITELLM_BASE_URL points at the wrong host or port.
EOF
    ;;
  timeout/*)
    cat <<EOF
Nothing answers on $HOST:$PORT at all within ${CHECK_TIMEOUT}s (packets are dropped).
Most likely cause, in order:
  1. LITELLM_BASE_URL points at the wrong host (typo in the IP address?).
  2. $HOST is down or not reachable from this machine / container.
  3. A firewall drops port $PORT.
EOF
    ;;
  open/noreply)
    cat <<EOF
$HOST:$PORT accepts TCP connections, but nothing answers HTTP within ${CHECK_TIMEOUT}s.
Most likely cause, in order:
  1. The litellm container is (re)starting or crash-looping: docker keeps the published
     port open while the process inside does not serve yet.
     -> 'docker compose ps' shows Restarting / a very short uptime; read 'docker compose logs litellm'.
  2. litellm is hung or overloaded  -> docker compose restart litellm
  3. Another process, not LiteLLM, holds port $PORT on $HOST.
If LiteLLM is merely slow, retry with a longer timeout:
  LITELLM_CHECK_TIMEOUT=60 bash bash_scripts/check_litellm.sh
EOF
    ;;
  open/auth)
    cat <<EOF
LiteLLM is running, but rejects the API key (HTTP $CODE): it has a master_key / virtual keys.
Set LITELLM_API_KEY (environment or .env) to a valid key; the check, the TextGrad engine
and the DSPy runners all send LITELLM_API_KEY (or "dummy" when it is not set).
EOF
    ;;
  open/notfound)
    cat <<EOF
Something answers HTTP on $HOST:$PORT, but there is no $MODELS_URL.
  1. LITELLM_BASE_URL has the wrong path (it should end with /v1, e.g. http://$HOST:$PORT/v1).
  2. Another service, not LiteLLM, uses port $PORT on $HOST.
EOF
    ;;
  open/unchecked)
    cat <<EOF
TCP $PORT is open, but neither curl nor python3 / python could be run here (and bash
/dev/tcp cannot do https), so LiteLLM itself was NOT checked. Install curl
(apt-get install -y curl) or run the check where python is available.
EOF
    ;;
  *)
    cat <<EOF
LiteLLM (or whatever listens on $HOST:$PORT) answered HTTP $CODE.
See the response body above and the litellm logs.
EOF
    ;;
esac

if [[ "$TCP_STATE/$HTTP_STATE" != "open/auth" ]]; then
  cat <<EOF

To inspect / restart on $HOST (in its docker-litellm-vllm* directory):
  docker compose ps
  docker compose logs --tail 100 litellm vllm-worker-0
  docker compose up -d && docker compose logs -f vllm-worker-0
EOF
fi
cat <<EOF

Tip: export LITELLM_PREFLIGHT=strict before running the experiment so it aborts
     immediately instead of burning retries and writing empty results.
EOF
exit 1

