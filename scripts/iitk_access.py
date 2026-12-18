"""Check HTTPS from the server and optionally sign in to IITK's network gateway."""

import argparse
import getpass
import html
import re
import sys
import time
import urllib.error
import urllib.request
from html.parser import HTMLParser
from urllib.parse import urlencode, urljoin, urlsplit

GATEWAY = "https://gateway.iitk.ac.in:1003"
HOSTS = ("github.com", "huggingface.co", "api.wandb.ai")


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


class LoginForm(HTMLParser):
    def __init__(self):
        super().__init__()
        self.fields = {}
        self.action = None
        self.in_form = False

    def handle_starttag(self, tag, attrs):
        fields = dict(attrs)
        if tag == "form" and self.action is None:
            self.action = fields.get("action") or "/"
            self.in_form = True
        elif self.in_form and tag == "input" and fields.get("name"):
            self.fields[fields["name"]] = fields.get("value") or ""

    def handle_endtag(self, tag):
        if tag == "form":
            self.in_form = False


def gateway_url(path):
    url = urljoin(GATEWAY + "/", path)
    parts = urlsplit(url)
    if parts.scheme != "https" or parts.netloc != "gateway.iitk.ac.in:1003":
        raise SystemExit("Unexpected sign-in destination. Check with IITK Computer Centre.")
    return url


def check(opener):
    ok = True
    for host in HOSTS:
        try:
            request = urllib.request.Request("https://" + host + "/", method="HEAD")
            with opener.open(request, timeout=15) as response:
                status = response.status
        except urllib.error.HTTPError as exc:
            status = exc.code
            exc.close()
        except OSError as exc:
            print(f"{host} failed: {getattr(exc, 'reason', exc)}")
            ok = False
            continue
        print(f"{host} TLS verified (HTTP {status})")
        if status == 407 or status == 511:
            ok = False
    return ok


def portal(opener, url, data=None):
    # Do not follow redirects with credentials or print session-bearing URLs.
    try:
        with opener.open(gateway_url(url), data=data, timeout=20) as response:
            return response.read(512 * 1024).decode("utf8", errors="replace")
    except urllib.error.HTTPError as exc:
        exc.close()
        if data is not None and exc.code in (301, 302, 303):
            return ""
        raise SystemExit(f"IITK gateway returned HTTP {exc.code}. Check with campus IT.") from None
    except OSError as exc:
        raise SystemExit(f"Gateway connection failed: {getattr(exc, 'reason', exc)}") from None


def login(opener):
    form = LoginForm()
    form.feed(portal(opener, "/login?"))
    if not form.fields.get("magic") or not {"username", "password"} <= form.fields.keys():
        raise SystemExit("Expected IITK login form unavailable. No credentials sent.")
    action = gateway_url(form.action)
    if not sys.stdin.isatty():
        raise SystemExit("Run --login in an interactive SSH terminal.")
    print(f"Sign in at {GATEWAY}")
    user = input("IITK username: ").strip()
    password = getpass.getpass("IITK password: ")
    if not user or not password:
        raise SystemExit("Cancelled.")
    fields = {
        "magic": form.fields["magic"],
        "4Tredir": form.fields.get("4Tredir", "/"),
        "username": user,
        "password": password,
    }
    reply = portal(opener, action, urlencode(fields).encode())
    match = re.search(r"""/keepalive\?([a-zA-Z0-9._~%=&+-]+)""", html.unescape(reply))
    return gateway_url(match[0]) if match else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--login", action="store_true", help="Prompt once if HTTPS checks fail")
    parser.add_argument("--keepalive", action="store_true", help="Use the portal's session URL")
    args = parser.parse_args()
    opener = urllib.request.build_opener(NoRedirect)
    if check(opener):
        return
    if not args.login:
        raise SystemExit("HTTPS check failed. No login attempted.")
    session = login(opener)
    time.sleep(2)
    if not check(opener):
        raise SystemExit("HTTPS still failing. Check the proxy, DNS and gateway with campus IT.")
    if args.keepalive:
        if not session:
            print("No gateway keepalive URL supplied. Session expiry is possible.")
            return
        print("Maintaining the gateway session. Leave this process running.")
        while True:
            time.sleep(200)
            portal(opener, session)


if __name__ == "__main__":
    main()
