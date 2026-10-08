import threading, time
import requests

UA = "ITR-research/1.0 (academic research)"
TIMEOUT = 120
TRIES = 5
_tl = threading.local()


class ServerDown(RuntimeError):
    pass


def _session():
    s = getattr(_tl, "s", None)
    if s is None:
        s = _tl.s = requests.Session()
        s.headers["User-Agent"] = UA
        s.trust_env = False
    return s


def http_get(url, params=None, headers=None, tries=TRIES):
    err = None
    for i in range(tries):
        try:
            r = _session().get(url, params=params, headers=headers, timeout=TIMEOUT)
            if r.status_code < 500 or i == tries - 1:
                if r.status_code >= 500:
                    _tl.last_5xx = r.status_code
                return r
        except (requests.ConnectionError, requests.Timeout) as e:
            err = e
        time.sleep(min(2 + 4 * i, 15))
    raise ServerDown(f"FHIR server unreachable after {tries} tries: {type(err).__name__}: {err}")


def send_get_request(url, params=None, headers=None):
    try:
        response = http_get(url, params=params, headers=headers)
        response.raise_for_status()
        return {
            "status_code": response.status_code,
            "data": response.json() if response.headers.get('Content-Type') == 'application/json' else response.text
        }
    except ServerDown:
        raise
    except Exception as e:
        return {"error": str(e)}
