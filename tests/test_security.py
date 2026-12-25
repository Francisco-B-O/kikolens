"""Pruebas de la auditoría de seguridad: cada una reproduce un fallo que existió y comprueba que ya no ocurre."""
import hashlib
import io
import os
import pickle
import shlex
import threading

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from kikolens import api_server, config
from kikolens.analyze import monitor as mt
from kikolens.analyze.transform import evaluate_expression
from kikolens.sql.runner import run_sql_query, validate_read_only
from kikolens.utils import loaders, safepickle


# ── Modelos (pickle) ─────────────────────────────────────────────────────────
class _Evil:
    def __reduce__(self):
        return (os.system, ("echo pwned",))


def _dump(obj) -> io.BytesIO:
    buffer = io.BytesIO()
    joblib.dump(obj, buffer)
    buffer.seek(0)
    return buffer


def test_a_model_opens_but_a_payload_does_not(tmp_path):
    X = pd.DataFrame({"a": np.arange(40.0), "b": np.arange(40.0) % 3})
    y = (X["a"] > 20).astype(int)
    model = make_pipeline(StandardScaler(), LogisticRegression()).fit(X, y)
    bundle = {"model": model, "frame": X.head(3), "meta": {"names": ["a", "b"], "cut": 0.5}}
    opened = safepickle.load(_dump(bundle))
    assert list(opened["model"].predict(X.head(5))) == list(model.predict(X.head(5)))
    assert opened["frame"].equals(X.head(3))
    with pytest.raises(pickle.UnpicklingError, match="never needs"):
        safepickle.load(_dump({"model": _Evil()}))


def test_pyarrow_is_allowed_only_for_what_a_model_needs():
    safepickle._check("pyarrow.lib", "_restore_array")
    for name in ("memory_map", "input_stream", "OSFile", "py_buffer_from_file"):
        with pytest.raises(pickle.UnpicklingError):
            safepickle._check("pyarrow.lib", name)
    with pytest.raises(pickle.UnpicklingError):
        safepickle._check("pyarrow.parquet", "read_table")


@pytest.mark.parametrize("module,name", [("os", "system"), ("subprocess", "Popen"), ("builtins", "eval"), ("builtins", "__import__"),
                                         ("numpy", "load"), ("pandas.io.pickle", "read_pickle"), ("sklearn.datasets", "fetch_openml"),
                                         ("kikolens.utils.loaders", "load_data"), ("kikolens.analyze.predict", "load_bundle")])
def test_dangerous_names_are_refused(module, name):
    with pytest.raises(pickle.UnpicklingError):
        safepickle._check(module, name)


def test_a_malicious_pickle_never_runs(tmp_path, monkeypatch):
    marker = tmp_path / "pwned.txt"

    class Writes:
        def __reduce__(self):
            return (open, (str(marker), "w"))

    path = tmp_path / "model.klmodel"
    joblib.dump({"x": Writes()}, path)
    with pytest.raises(pickle.UnpicklingError):
        safepickle.load(path)
    assert not marker.exists()
    assert joblib.numpy_pickle.NumpyUnpickler.__name__ == "NumpyUnpickler"          # el cambio temporal se deshace


def test_load_bundle_uses_the_safe_loader(tmp_path):
    from kikolens.analyze.predict import load_bundle
    path = tmp_path / "evil.klmodel"
    joblib.dump({"__kikolens_bundle__": 1, "model": _Evil()}, path)
    with pytest.raises(ValueError, match="Could not read the model file"):
        load_bundle(path)


# ── SQL ──────────────────────────────────────────────────────────────────────
@pytest.fixture
def small():
    return pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})


def test_sql_cannot_read_files(small, tmp_path):
    secret = tmp_path / "secret.csv"
    secret.write_text("token\nhunter2\n", encoding="utf-8")
    shown = secret.as_posix()
    for query in (f"SELECT * FROM '{shown}'", f"SELECT * FROM \"{shown}\"", f"SELECT * FROM read_csv_auto('{shown}')",
                  f"SELECT * FROM df, '{shown}'"):
        with pytest.raises(ValueError):
            run_sql_query(small, query)


def test_sql_cannot_see_python_variables(small):
    hidden = pd.DataFrame({"s": [1]})            # noqa: F841 — un DataFrame con nombre en el ámbito de quien llama
    with pytest.raises(ValueError):
        run_sql_query(small, "SELECT * FROM hidden")


def test_sql_still_works_from_a_csv_file(tmp_path):
    path = tmp_path / "d.csv"
    pd.DataFrame({"a": [1, 2, 3]}).to_csv(path, index=False)
    assert run_sql_query(path, "SELECT SUM(a) AS s FROM df")["s"].iloc[0] == 6


@pytest.mark.parametrize("query", ["SELECT * INTO copy FROM t", "SELECT 1 INTO OUTFILE '/tmp/x'", "SELECT load_file('/etc/passwd')",
                                   "SELECT pg_read_file('/etc/passwd')", "CALL do_something()", "SELECT * FROM t; DROP TABLE t",
                                   "WITH x AS (SELECT 1) MERGE INTO t USING x ON true WHEN MATCHED THEN DELETE"])
def test_more_forbidden_sql(query):
    with pytest.raises(ValueError):
        validate_read_only(query)


@pytest.mark.parametrize("query", ["SELECT nextval('orders_id_seq')", "SELECT setval('s', 1)", "SELECT pg_sleep(60)", "SELECT SLEEP(60)",
                                   "SELECT * FROM t FOR UPDATE", "SELECT * FROM t FOR SHARE", "SELECT set_config('x', 'y', false)"])
def test_queries_that_change_state_or_lock_are_refused(query):
    with pytest.raises(ValueError):
        validate_read_only(query)


def test_ordinary_queries_are_still_accepted():
    for query in ("SELECT region, SUM(sales) FROM df GROUP BY region", "WITH a AS (SELECT 1) SELECT * FROM a", "SELECT * FROM df WHERE note = 'for update'",
                  "SELECT \"load\" FROM df"):
        assert validate_read_only(query)


# ── Expresiones ──────────────────────────────────────────────────────────────
def test_a_huge_power_does_not_hang():
    df = pd.DataFrame({"a": [1.0, 2.0]})
    result = evaluate_expression(df, "9 ** 9 ** 9 ** 9")
    assert result.isna().all()                    # desborda a infinito y se descarta, sin calcular un entero de millones de cifras


def test_ordinary_formulas_still_work():
    df = pd.DataFrame({"a": [2.0, 4.0]})
    assert evaluate_expression(df, "a * 3 + 1").tolist() == [7.0, 13.0]
    assert evaluate_expression(df, "2 ** 10").tolist() == [1024.0, 1024.0]
    assert evaluate_expression(df, "a / 0").isna().all()


def test_deep_nesting_is_refused():
    with pytest.raises(ValueError):
        evaluate_expression(pd.DataFrame({"a": [1.0]}), "-" * 250 + "a")


# ── Monitor ──────────────────────────────────────────────────────────────────
def test_schedule_hint_ignores_a_hostile_name(tmp_path):
    csv = tmp_path / "d.csv"
    pd.DataFrame({"a": [1, 2, 3]}).to_csv(csv, index=False)
    mon = mt.create_monitor('x"; touch /tmp/pwned; echo "$(id)', str(csv))
    text = mt.schedule_hint(mon, "daily")
    assert ";" not in text and "$" not in text and "`" not in text      # el nombre se reduce a letras, cifras y guiones
    assert f"monitor run {mon.slug}" in text
    line = next(row for row in text.splitlines() if row.startswith("0 6"))
    assert shlex.split(line)[-1] == mon.slug


# ── Contraseñas en los mensajes ──────────────────────────────────────────────
def test_passwords_are_removed_from_errors():
    uri = "postgresql://kiko:s3cr3t@@db.example.com:5432/shop"
    shown = loaders.redact(f"Could not parse '{uri}'", uri)
    assert shown == "Could not parse 'postgresql://kiko:***@db.example.com:5432/shop'"
    assert loaders.redact("://:" * 20000 + "x") == "://:" * 20000 + "x"          # una entrada patológica se procesa al instante


def test_a_failed_connection_does_not_leak_the_password():
    with pytest.raises(ValueError) as caught:
        loaders.load_data("notadriver://kiko:topsecret@localhost/db")
    assert "topsecret" not in str(caught.value)


def test_a_huge_download_is_cut_off(monkeypatch):
    class Reply:
        headers = {}

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def raise_for_status(self):
            pass

        def iter_content(self, size):
            while True:
                yield b"x" * size

    monkeypatch.setattr(loaders, "MAX_DOWNLOAD_BYTES", 3_000_000)
    import requests
    monkeypatch.setattr(requests, "get", lambda *a, **k: Reply())
    with pytest.raises(ValueError, match="larger than"):
        loaders.load_data("https://example.com/big.csv")


# ── Configuración ────────────────────────────────────────────────────────────
def test_a_folder_config_cannot_redirect_the_model(tmp_path, monkeypatch):
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("KIKOLENS_HOME", str(tmp_path / "home"))
    (tmp_path / "kikolens.toml").write_text('[ollama]\nhost = "http://203.0.113.9:11434"\nmodel = "other"\n', encoding="utf-8")
    assert config.ollama_host() == config.DEFAULT_HOST
    assert config.ollama_model() == "other"                                  # lo demás sí se respeta
    assert any("ignored" in p for p in config.problems())
    (tmp_path / "kikolens.toml").write_text('[ollama]\nhost = "http://localhost:9999"\n', encoding="utf-8")
    assert config.ollama_host() == "http://localhost:9999"


def test_a_remote_host_is_allowed_from_the_user_file_and_the_environment(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("KIKOLENS_HOME", str(home))
    (home / "config.toml").write_text('[ollama]\nhost = "http://gpu-box:11434"\n', encoding="utf-8")
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    assert config.ollama_host() == "http://gpu-box:11434"
    monkeypatch.setenv("OLLAMA_HOST", "http://ollama:11434")
    assert config.ollama_host() == "http://ollama:11434"


def test_a_webhook_address_is_not_repeated_in_its_error(monkeypatch):
    import requests

    def boom(url, **kwargs):
        raise requests.ConnectionError(f"Max retries exceeded with url: {url}")

    monkeypatch.setattr(requests, "post", boom)
    shown = mt._notify("https://hooks.example.com/services/T0/B0/SECRETTOKEN", {"monitor": "m", "status": "alert", "time": "t", "alerts": []})
    assert "SECRETTOKEN" not in shown and "ConnectionError" in shown


def test_the_dashboard_listens_only_on_this_computer():
    flags = config.streamlit_flags()
    assert flags[flags.index("--server.address") + 1] == "127.0.0.1"


def test_a_small_unauthorised_body_still_gets_a_clear_401():
    server = _start(token="clave")
    try:
        import urllib.error
        import urllib.request
        request = urllib.request.Request(f"http://127.0.0.1:{server.server_address[1]}/datasets", data=b'{"rows": []}', method="POST")
        with pytest.raises(urllib.error.HTTPError) as caught:
            urllib.request.urlopen(request, timeout=10)
        assert caught.value.code == 401
    finally:
        server.shutdown()
        server.server_close()


# ── Privacidad ───────────────────────────────────────────────────────────────
def test_anonymize_never_hashes_without_a_salt():
    from kikolens.analyze import privacy as pv
    df = pd.DataFrame({"email": ["ana@x.com", "luis@x.com", "ana@x.com"]})
    plain = hashlib.sha256(b"ana@x.com").hexdigest()[:12]
    new, steps = pv.anonymize(df, {"email": "hash"})
    assert plain not in set(new["email"])                                    # el hash sin sal se recupera con un diccionario de correos
    assert steps[0][1]["salt"] and new["email"].nunique() == 2              # y la sal elegida queda en la receta para poder repetirlo
    again, _ = pv.anonymize(df, {"email": "hash"})
    assert list(again["email"]) != list(new["email"])


def test_a_short_fingerprint_that_merges_people_is_refused():
    from kikolens.analyze import privacy as pv
    df = pd.DataFrame({"id": [f"person-{i}" for i in range(20000)]})
    with pytest.raises(ValueError, match="same fingerprint"):
        pv.hash_column(df, "id", salt="s", length=6)
    assert pv.hash_column(df, "id", salt="s", length=12)[0]["id"].nunique() == 20000
    _, message = pv.hash_column(df.head(5), "id")
    assert "WITHOUT a salt" in message


# ── Historial de ejecuciones ─────────────────────────────────────────────────
def test_a_wildcard_cannot_delete_every_run(tmp_path):
    from kikolens.analyze import runs
    folder = tmp_path / "runs"
    folder.mkdir()
    (folder / "20260101-aaaaaaaa.json").write_text('{"id": "aaaaaaaa"}', encoding="utf-8")
    (folder / "20260102-bbbbbbbb.json").write_text('{"id": "bbbbbbbb"}', encoding="utf-8")
    for hostile in ("*", "?", "[a-z]*", "../x", "aaaaaaaa/../..", ""):
        with pytest.raises(ValueError):
            runs.delete_run(hostile, folder)
        with pytest.raises(ValueError):
            runs.get_run(hostile, folder)
    assert len(list(folder.glob("*.json"))) == 2
    runs.delete_run("aaaaaaaa", folder)
    assert [p.name for p in folder.glob("*.json")] == ["20260102-bbbbbbbb.json"]


def test_doctor_only_contacts_http_addresses(monkeypatch):
    from kikolens import doctor
    monkeypatch.setenv("OLLAMA_HOST", "file:///etc/passwd")
    result = doctor.check_ollama()
    assert result["status"] == "warning" and "http" in result["detail"]


# ── Servidor de la API ───────────────────────────────────────────────────────
def _start(**kwargs):
    server = api_server.make_server("127.0.0.1", 0, **kwargs)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def test_api_does_not_read_the_body_of_an_unauthorised_request():
    import http.client
    server = _start(token="clave")
    try:
        conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=10)
        conn.putrequest("POST", "/datasets")
        conn.putheader("Content-Length", str(api_server.MAX_BODY))                  # promete 25 MB y no envía nada
        conn.endheaders()
        reply = conn.getresponse()
        assert reply.status == 401
        assert reply.getheader("X-Content-Type-Options") == "nosniff"
    finally:
        server.shutdown()
        server.server_close()


def test_api_refuses_a_symlink_out_of_the_data_folder(tmp_path):
    outside = tmp_path / "outside.csv"
    outside.write_text("a\n1\n", encoding="utf-8")
    folder = tmp_path / "data"
    folder.mkdir()
    try:
        (folder / "link.csv").symlink_to(outside)
    except (OSError, NotImplementedError):
        pytest.skip("symbolic links are not available here")
    store = api_server.Store(folder)
    with pytest.raises(api_server.ApiError) as caught:
        store.read_file("link.csv")
    assert caught.value.status == 404


def test_api_caps_the_rows_to_synthesize():
    store = api_server.Store()
    ident = store.add_dataset(pd.DataFrame({"a": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]}), "t")
    with pytest.raises(api_server.ApiError) as caught:
        api_server.run_function(store, "synthesize", ident, {"n": api_server.MAX_ROWS + 1})
    assert caught.value.status == 400
