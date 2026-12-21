# Signed autonomy federation

Physiogazing can exchange sanitized autonomy memory and reviewed worklogs between
installations through a signed `.nova-federation.zip` bundle. Federation is
opt-in and never includes core policy, study memory, run journals, raw signal
data, or credentials.

## Trust model

Bundles use HMAC-SHA256 and a random key of at least 256 bits. This is a
**shared-key group trust** model: a valid signature proves that some holder of
the shared key created the bundle. It does not prove which individual did so,
and it does not make imported observations scientifically valid. Separate keys
can reduce the membership of each trust group, but HMAC cannot provide
individual attribution or non-repudiation because every verifier can also
produce a valid signature. Exchange the key file separately over an
authenticated channel; never place it beside or inside a federation bundle.

Receivers must explicitly allow both the key ID and the pseudonymous sender
installation ID. They may also disable memory or worklog payloads. Verification
checks the versioned manifest, canonical signature, issuer, key validity,
creation/expiration window, declared sizes, SHA-256 payload digests, ZIP paths,
and worklog acknowledgement before any merge occurs.

Successful imports are recorded in a private replay ledger. Reusing the same
signed bundle is rejected. Imported memory is treated as untrusted historical
data, filtered for path, credential, identifier, raw-data, and instruction-like
content, placed under an issuer namespace, and appended atomically. It cannot
overwrite or evict local memory.

## CLI workflow

Create a shared key and inspect the sender's pseudonymous installation ID:

```powershell
physiogazing-federation keygen --key-id lab-a-2026 --output lab-a.key.json
physiogazing-federation identity --base-dir Studies\ProjectA
```

Preview the exact sanitized disclosure, then export only after review:

```powershell
physiogazing-federation preview `
  --base-dir Studies\ProjectA `
  --key-file lab-a.key.json `
  --worklog reviewed.nova-worklog.zip

physiogazing-federation export `
  --base-dir Studies\ProjectA `
  --key-file lab-a.key.json `
  --issuer-id installation-0123456789abcdef0123456789abcdef `
  --worklog reviewed.nova-worklog.zip `
  --output project-a.nova-federation.zip `
  --acknowledge-reviewed
```

On the receiving installation, verify or import with an explicit issuer
allowlist:

```powershell
physiogazing-federation verify `
  --bundle project-a.nova-federation.zip `
  --key-file lab-a.key.json `
  --trust-issuer installation-0123456789abcdef0123456789abcdef

physiogazing-federation import `
  --base-dir Studies\ReceivingProject `
  --bundle project-a.nova-federation.zip `
  --key-file lab-a.key.json `
  --trust-issuer installation-0123456789abcdef0123456789abcdef
```

Use `--no-memory` or `--no-worklogs` on import to limit what is merged. The
same controls are available to Python callers through
`FederationTrustPolicy`, `preview_federation_export`,
`export_federation_bundle`, `verify_federation_bundle`, and
`import_federation_bundle` in `nova_services.federation`.
