"""Check the training process's W&B route without printing credentials."""

import os

import requests

from tracking import load_env


def check_wandb():
    exported = "WANDB_API_KEY" in os.environ
    load_env()
    if os.getenv("WANDB_MODE") == "offline":
        print("W&B offline. Metrics stay on disk until synced.")
        return
    if exported:
        print("WANDB_API_KEY is inherited from the shell and overrides .env.")
    elif os.getenv("WANDB_API_KEY"):
        print("Using WANDB_API_KEY from the server checkout's .env.")
    else:
        print("No WANDB_API_KEY in the environment. Using W&B login settings.")
    url = os.getenv("WANDB_BASE_URL", "https://api.wandb.ai").rstrip("/") + "/graphql"
    proxy = requests.utils.select_proxy(url, requests.utils.get_environ_proxies(url))
    print("W&B HTTPS route:", "configured proxy" if proxy else "direct", flush=True)
    # Check CONNECT and TLS before the SDK wraps transport errors as login errors.
    try:
        response = requests.post(
            url,
            json={"query": "query { viewer { id } }"},
            auth=lambda request: request,  # skip automatic .netrc credentials on this probe
            timeout=(10, 15),
            allow_redirects=False,
        )
        status = response.status_code
    except requests.exceptions.ProxyError as exc:
        if "407" not in str(exc):
            raise SystemExit("W&B proxy connection failed. Check HTTPS_PROXY.") from None
        status = 407
    except requests.RequestException as exc:
        raise SystemExit(f"W&B HTTPS failed ({type(exc).__name__}). Check DNS and TLS.") from None
    if status == 407:
        raise SystemExit(
            "HTTP 407: configure proxy authentication in the training shell. "
            "If direct access is permitted with FortiAuth, try --direct --check."
        )
    if 300 <= status < 400 or status == 511:
        raise SystemExit("Unexpected redirect or gateway login. Check the FortiAuth session.")
    # Anonymous requests may return 401/403. Verify the key with the SDK itself.
    import wandb

    if not wandb.login(verify=True):
        raise SystemExit("Set WANDB_API_KEY in .env or run wandb login")
    print("W&B login verified.", flush=True)


if __name__ == "__main__":
    check_wandb()
