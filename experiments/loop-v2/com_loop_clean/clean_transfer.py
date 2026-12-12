"""One-use, mutually authenticated A6000s → 4090s transfer for the two clean endpoints.

Run locally after both Git checkouts are updated. Only public certificates and SHA-256
receipts travel through SSH. The weights stream directly over the private network.
"""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys


SRC = Path("/data2/primus-baseline/loop-v2/com_loop_clean")
DST = Path("/data/ddw/medical_data/loop-v2/com_loop_clean")
SCRIPT = "experiments/loop-v2/com_loop_clean/clean_transfer.py"
SRC_IP, DST_IP = "192.168.166.133", "192.168.167.96"
FILES = ("H_6x2_clean.pt", "H_4x3_clean.pt")
MANIFEST = "clean_weights.json"


def identity(receiver):
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID
    import datetime
    import os
    import ssl

    key = ec.generate_private_key(ec.SECP256R1())
    host = "4090s" if receiver else "A6000s"
    dn = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, host)])
    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (x509.CertificateBuilder().subject_name(dn).issuer_name(dn)
            .public_key(key.public_key()).serial_number(x509.random_serial_number())
            .not_valid_before(now - datetime.timedelta(minutes=5))
            .not_valid_after(now + datetime.timedelta(minutes=10))
            .sign(key, hashes.SHA256()))
    pem = cert.public_bytes(serialization.Encoding.PEM)
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER if receiver else ssl.PROTOCOL_TLS_CLIENT)
    ctx.check_hostname = False  # Trust only the peer certificate received via SSH.
    ctx.verify_mode = ssl.CERT_REQUIRED
    ctx.minimum_version = ssl.TLSVersion.TLSv1_3
    with os.fdopen(os.memfd_create("clean-transfer"), "wb") as f:
        f.write(pem)
        f.write(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                  serialization.NoEncryption()))
        f.flush()
        ctx.load_cert_chain(f"/proc/self/fd/{f.fileno()}")
    return ctx, pem.decode("ascii")


def expected_files(raw):
    metadata = json.loads(raw)
    assert metadata["status"] == "complete"
    hashes = {}
    for name in FILES:
        entry = metadata["arms"][Path(name).stem]
        assert entry["path"] == name and len(entry["sha256"]) == 64
        hashes[name] = entry["sha256"]
    return hashes


def send(stream):
    import shutil

    raw = (SRC / MANIFEST).read_bytes()
    expected_files(raw)
    stream.write(len(raw).to_bytes(8, "big"))
    stream.write(raw)
    for name in FILES:
        with (SRC / name).open("rb") as f:
            stream.write((SRC / name).stat().st_size.to_bytes(8, "big"))
            shutil.copyfileobj(f, stream, length=1024 * 1024)
    stream.flush()
    assert stream.read(2) == b"OK"


def receive(stream):
    import os
    import tempfile
    from hashlib import file_digest

    def length(limit):
        n = int.from_bytes(stream.read(8), "big")
        if not 0 < n <= limit:
            raise ValueError(f"Invalid transfer length {n}")
        return n

    raw = stream.read(length(1024 * 1024))
    hashes = expected_files(raw)
    receipt = {MANIFEST: sha256(raw).hexdigest(), **hashes}
    DST.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=DST) as tmp:
        staged = Path(tmp)
        for name, expected in hashes.items():
            remaining, digest = length(1024**3), sha256()
            with (staged / name).open("xb") as f:
                while remaining:
                    chunk = stream.read(min(remaining, 1024 * 1024))
                    if not chunk:
                        raise EOFError(name)
                    digest.update(chunk)
                    f.write(chunk)
                    remaining -= len(chunk)
            if digest.hexdigest() != expected:
                raise ValueError(f"SHA-256 mismatch for {name}")
        (staged / MANIFEST).write_bytes(raw)
        for name in (*FILES, MANIFEST):
            dest = DST / name
            if dest.exists():
                with dest.open("rb") as f:
                    if file_digest(f, "sha256").hexdigest() != receipt[name]:
                        raise FileExistsError(dest)
            else:
                os.link(staged / name, dest)
    stream.write(b"OK")
    stream.flush()
    print(json.dumps(receipt), flush=True)


def remote(receiver):
    import socket

    ctx, cert = identity(receiver)
    if receiver:
        listener = socket.socket()
        listener.bind((DST_IP, 0))
        listener.settimeout(30)
        listener.listen(1)
    print(json.dumps(dict(cert=cert, port=listener.getsockname()[1] if receiver else 0)), flush=True)
    peer = json.loads(input())
    ctx.load_verify_locations(cadata=peer["cert"])
    if receiver:
        with listener:
            conn, addr = listener.accept()
        if addr[0] != SRC_IP:
            raise ValueError("Unexpected sender address")
    else:
        conn = socket.create_connection((DST_IP, peer["port"]), timeout=15)
    conn.settimeout(90)
    with ctx.wrap_socket(conn, server_side=receiver) as tls, tls.makefile("rwb") as stream:
        (receive if receiver else send)(stream)


def relay_public_certificates():
    def ssh(host, python, root, role):
        return subprocess.Popen(["ssh", "-a", "-o", "BatchMode=yes", "-o", "ConnectTimeout=12",
                                 "-o", "StrictHostKeyChecking=yes", host, python, "-B",
                                 str(root / SCRIPT), role], stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    with ssh("A6000s", "python3", SRC / "repo", "--source") as src, \
            ssh("4090s", "/data/root123/anaconda3/bin/python", Path("/data/ddw/medical"), "--destination") as dst:
        s, d = src.stdout.readline(), dst.stdout.readline()
        if not (s and d):
            raise RuntimeError("Missing endpoint certificate")
        for process, public in ((src, d), (dst, s)):
            process.stdin.write(public)
            process.stdin.close()
        receipt = dst.stdout.readline()
        if src.wait() or dst.wait() or not receipt:
            raise RuntimeError("Clean transfer did not complete")
        print(receipt.decode().strip())


if __name__ == "__main__":
    if len(sys.argv) == 1:
        relay_public_certificates()
    elif sys.argv[1:] in (["--source"], ["--destination"]):
        remote(sys.argv[1] == "--destination")
    else:
        raise SystemExit("Run clean_transfer.py without arguments on the local workstation")
