"""Serve the app over HTTPS so a phone on the same Wi-Fi can use the camera and microphone.

- creates certs/cert.pem + certs/key.pem (self-signed, 30 days) covering this laptop's LAN address(es),
  localhost and 127.0.0.1; regenerated when the addresses change (certs/ is git-ignored)
- uses --code, else LCCA_ACCESS_CODE from .env, else a random 6-digit code for this run, required to start a sweep
- prints the phone URL and starts uvicorn

Usage: .venv/Scripts/python.exe scripts/serve_phone.py [--host 0.0.0.0] [--port 8443] [--code 123456]
The phone shows a certificate warning once (self-signed): choose "Advanced" → "Proceed".
Windows may ask whether Python can accept connections: allow it on Private networks only.
"""
import argparse
import datetime as dt
import ipaddress
import json
import os
import secrets
import socket
import subprocess
import sys
from pathlib import Path

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID
from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[1]
CERTS = ROOT / "certs"


def lan_addresses() -> list[str]:
    addrs = set()
    try:  # the interface used for outbound traffic (no packet is sent by connect() on UDP)
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("192.0.2.1", 9))
            addrs.add(s.getsockname()[0])
    except OSError:
        pass
    for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
        addrs.add(info[4][0])
    return sorted(a for a in addrs if ipaddress.ip_address(a).is_private and not a.startswith("169.254."))


def ensure_cert(ips: list[str]) -> tuple[Path, Path]:
    cert_p, key_p, meta_p = CERTS / "cert.pem", CERTS / "key.pem", CERTS / "meta.json"
    want = sorted(set(ips) | {"127.0.0.1"})
    if cert_p.exists() and meta_p.exists():
        meta = json.loads(meta_p.read_text())
        if meta.get("v") == 2 and meta.get("ips") == want and dt.datetime.fromisoformat(meta["not_after"]) > dt.datetime.now(dt.timezone.utc) + dt.timedelta(days=1):
            return cert_p, key_p
    CERTS.mkdir(exist_ok=True)
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "Library Claim Agent (local)")])
    now = dt.datetime.now(dt.timezone.utc)
    san = [x509.DNSName("localhost")] + [x509.IPAddress(ipaddress.ip_address(i)) for i in want]
    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
            .serial_number(x509.random_serial_number()).not_valid_before(now - dt.timedelta(minutes=5))
            .not_valid_after(now + dt.timedelta(days=30))
            .add_extension(x509.SubjectAlternativeName(san), critical=False)
            # CA:TRUE so iOS lets the user trust it (Settings → General → About → Certificate Trust Settings)
            .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
            .add_extension(x509.KeyUsage(digital_signature=True, key_cert_sign=True, content_commitment=False,
                                         key_encipherment=False, data_encipherment=False, key_agreement=True,
                                         crl_sign=False, encipher_only=False, decipher_only=False), critical=True)
            .add_extension(x509.ExtendedKeyUsage([x509.oid.ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
            .sign(key, hashes.SHA256()))
    key_p.write_bytes(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
    cert_p.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    meta_p.write_text(json.dumps({"v": 2, "ips": want, "not_after": (now + dt.timedelta(days=30)).isoformat()}))
    return cert_p, key_p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8443)
    ap.add_argument("--code", help="access code for this run (default: LCCA_ACCESS_CODE in .env, else random)")
    a = ap.parse_args()
    ips = lan_addresses()
    cert, key = ensure_cert(ips)
    code = ((a.code or "").strip() or (dotenv_values(ROOT / ".env").get("LCCA_ACCESS_CODE") or "").strip()
            or f"{secrets.randbelow(10**6):06d}")
    env = dict(os.environ, LCCA_ACCESS_CODE=code)
    print("\n  Library claim agent: HTTPS server")
    if a.host == "0.0.0.0":
        for ip in ips:
            print(f"  Phone URL:   https://{ip}:{a.port}/")
    print(f"  This laptop: https://127.0.0.1:{a.port}/")
    print(f"  Access code: {code}")
    print("  First visit: accept the certificate warning (self-signed). Same Wi-Fi network required.\n", flush=True)
    sys.exit(subprocess.call([sys.executable, "-m", "uvicorn", "app.main:app", "--host", a.host, "--port", str(a.port),
                              "--ssl-keyfile", str(key), "--ssl-certfile", str(cert)], cwd=ROOT, env=env))


if __name__ == "__main__":
    main()
