#!/usr/bin/env python3
"""
Generate a self-signed TLS certificate for local HTTPS proxy.

Usage:
    python generate_certs.py                  # creates cert.pem + key.pem
    python generate_certs.py --cert c.pem --key k.pem

Requires: pip install cryptography
"""
import argparse, datetime, os
from pathlib import Path

def generate(cert_path="cert.pem", key_path="key.pem"):
    try:
        from cryptography import x509
        from cryptography.x509.oid import NameOID
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import rsa
        from cryptography.hazmat.backends import default_backend
    except ImportError:
        print("[ERROR] cryptography package not found. Run: pip install cryptography")
        raise SystemExit(1)

    # Generate RSA private key
    key = rsa.generate_private_key(
        public_exponent=65537, key_size=2048, backend=default_backend())

    # Build certificate
    subject = issuer = x509.Name([
        x509.NameAttribute(NameOID.COUNTRY_NAME, "IN"),
        x509.NameAttribute(NameOID.STATE_OR_PROVINCE_NAME, "Haryana"),
        x509.NameAttribute(NameOID.LOCALITY_NAME, "Faridabad"),
        x509.NameAttribute(NameOID.ORGANIZATION_NAME, "LLM Proxy Local Dev"),
        x509.NameAttribute(NameOID.COMMON_NAME, "localhost"),
    ])

    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(datetime.datetime.utcnow())
        .not_valid_after(datetime.datetime.utcnow() + datetime.timedelta(days=825))
        .add_extension(
            x509.SubjectAlternativeName([
                x509.DNSName("localhost"),
                x509.IPAddress(__import__("ipaddress").IPv4Address("127.0.0.1")),
            ]),
            critical=False,
        )
        .sign(key, hashes.SHA256(), default_backend())
    )

    # Write key
    Path(key_path).write_bytes(
        key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.TraditionalOpenSSL,
            encryption_algorithm=serialization.NoEncryption(),
        )
    )

    # Write cert
    Path(cert_path).write_bytes(
        cert.public_bytes(serialization.Encoding.PEM)
    )

    print(f"✅ Certificate written to: {cert_path}")
    print(f"✅ Private key written to:  {key_path}")
    print(f"   Valid for: 825 days (from today)")
    print(f"   SAN: localhost, 127.0.0.1")
    print()
    print("To trust this cert on Windows:")
    print(f"  certutil -addstore Root {cert_path}")
    print()
    print("To trust this cert on Linux/macOS (mkcert alternative):")
    print(f"  sudo cp {cert_path} /usr/local/share/ca-certificates/llm-proxy.crt && sudo update-ca-certificates")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cert", default="cert.pem")
    parser.add_argument("--key",  default="key.pem")
    args = parser.parse_args()
    generate(args.cert, args.key)
