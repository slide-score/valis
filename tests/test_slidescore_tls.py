import requests

from valis import slide_io


def _pool_kwargs(verify, url="https://example.org/i/1/x/i_files/1/0_0.jpeg", cert=None):
    adapter = slide_io._SSHTTPAdapter()
    req = requests.Request("GET", url).prepare()
    return adapter.build_connection_pool_key_attributes(req, verify, cert)[1]


def test_shared_ssl_context_used_only_for_default_verification():
    ctx = slide_io._ss_ssl_context()
    assert ctx is slide_io._ss_ssl_context()
    assert _pool_kwargs(True)["ssl_context"] is ctx
    assert "ssl_context" not in _pool_kwargs(False)
    assert "ssl_context" not in _pool_kwargs("/some/ca_bundle.pem")
    assert "ssl_context" not in _pool_kwargs(True, url="http://example.org/")
    assert "ssl_context" not in _pool_kwargs(True, cert=("c.pem", "k.pem"))


def test_cert_verify_skips_bundle_reload_with_shared_context():
    adapter = slide_io._SSHTTPAdapter()
    pm = adapter.poolmanager
    url = "https://example.org/"
    shared = pm.connection_from_host("example.org", 443, "https",
                                     pool_kwargs={"ssl_context": slide_io._ss_ssl_context()})
    adapter.cert_verify(shared, url, True, None)
    assert shared.cert_reqs == "CERT_REQUIRED"
    assert shared.ca_certs is None and shared.ca_cert_dir is None

    plain = pm.connection_from_host("example.com", 443, "https")
    adapter.cert_verify(plain, url, True, None)
    assert plain.ca_certs is not None  # requests' own bundle handling is unchanged
