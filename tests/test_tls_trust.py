"""What lucyd's HTTPS clients trust."""

import httpx
import pytest


def test_httpx_default_trust_store_holds_no_emsign_ecc_root_g3(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The httpx clients (the provider SDKs, the bridges, the plugins) do not trust emSign ECC Root CA - G3.

    httpx loads certifi's bundle when neither SSL_CERT_FILE nor SSL_CERT_DIR is
    set, as in the agent's container. Eight intermediates under that root have
    compromised private keys (GHSA-6q48-6c7w-9gw2): a certificate they issue
    for any host would pass. certifi 2026.10.19 dropped the root and kept
    eMudhra's unaffected ones.
    """
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.delenv("SSL_CERT_DIR", raising=False)

    certs = httpx.create_ssl_context().get_ca_certs()
    common_names = [
        value
        for cert in certs
        for rdn in cert["subject"]
        for key, value in rdn
        if key == "commonName"
    ]

    assert len(certs) > 100, (
        f"only {len(certs)} CA certificates loaded: the check would pass blind"
    )
    assert "emSign ECC Root CA - G3" not in common_names
