#!/usr/bin/env bash
# Generate self-signed CA and per-node TLS certificates.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CERT_DIR="$ROOT/certs"
mkdir -p "$CERT_DIR"

CA_KEY="$CERT_DIR/ca.key"
CA_CRT="$CERT_DIR/ca.crt"

if [[ ! -f "$CA_CRT" ]]; then
  openssl genrsa -out "$CA_KEY" 4096
  openssl req -x509 -new -nodes -key "$CA_KEY" -sha256 -days 3650 \
    -out "$CA_CRT" -subj "/CN=distributed-training-ca"
fi

NODES=(ps worker-0 worker-1 worker-2 ps-backup1 ps-backup2)
IPS=(127.0.0.1 127.0.0.1 127.0.0.1 127.0.0.1 127.0.0.1 127.0.0.1)

for i in "${!NODES[@]}"; do
  NAME="${NODES[$i]}"
  IP="${IPS[$i]}"
  KEY="$CERT_DIR/${NAME}.key"
  CSR="$CERT_DIR/${NAME}.csr"
  CRT="$CERT_DIR/${NAME}.crt"
  EXT="$CERT_DIR/${NAME}.ext"

  openssl genrsa -out "$KEY" 2048
  openssl req -new -key "$KEY" -out "$CSR" -subj "/CN=${NAME}"
  cat > "$EXT" <<EOF
subjectAltName=DNS:${NAME},DNS:localhost,IP:${IP}
extendedKeyUsage=serverAuth,clientAuth
EOF
  openssl x509 -req -in "$CSR" -CA "$CA_CRT" -CAkey "$CA_KEY" -CAcreateserial \
    -out "$CRT" -days 825 -sha256 -extfile "$EXT"

  rm -f "$CSR" "$EXT"
done

# Convenience symlinks for default config paths
ln -sf ps.crt "$CERT_DIR/ps.crt"
ln -sf ps.key "$CERT_DIR/ps.key"

echo "Certificates written to $CERT_DIR"
echo "Edit IPS[] in this script with real public IPs before production deploy."
