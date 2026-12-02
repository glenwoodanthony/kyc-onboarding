# Extra CA certificates

Leave this folder empty (apart from this file) unless downloads fail inside Docker
with certificate errors. That happens on networks or machines that intercept HTTPS,
for example some antivirus products, whose own root certificate containers don't
trust.

To fix it, put that root certificate here as a PEM file ending in `.crt`, then
rebuild:

```
docker compose build api
docker compose up -d
```

- The API image adds every `*.crt` here to its trust store at build time.
- The Ollama container reads this folder at runtime (`SSL_CERT_DIR`), so model
  pulls trust it too.

Certificates here are machine-specific, so they're git-ignored. Only add a root
certificate you recognise.
