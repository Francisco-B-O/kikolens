import re
from pathlib import Path

import duckdb
import pandas as pd

_COMMENTS = re.compile(r"--[^\n]*|/\*.*?\*/", re.DOTALL)
_STRINGS = re.compile(r"'[^']*(?:''[^']*)*'|\"[^\"]*(?:\"\"[^\"]*)*\"")
_ALLOWED_START = ("SELECT", "WITH", "VALUES", "DESCRIBE", "SUMMARIZE", "SHOW")
_FORBIDDEN = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|CREATE|ALTER|ATTACH|DETACH|COPY|EXPORT|IMPORT|INSTALL|LOAD|PRAGMA|TRUNCATE|MERGE|CALL|GRANT|REVOKE|"
    r"VACUUM|CHECKPOINT|EXECUTE|INTO|OUTFILE|DUMPFILE)\b"
    r"|\b(read_\w+|glob|parquet_scan|sniff_csv|load_file|pg_read_\w+|pg_ls_\w+|lo_import|lo_export|dblink\w*|query_to_xml|xp_cmdshell|"
    r"nextval|setval|set_config|pg_sleep|pg_terminate_backend|pg_cancel_backend|pg_advisory_\w+|sleep|benchmark|get_lock|release_lock)\s*\("
    r"|\bFOR\s+(UPDATE|SHARE|NO\s+KEY|KEY\s+SHARE)\b",
    re.IGNORECASE,
)
# La lista de arriba es una primera barrera; la que cuenta está en el motor: sin acceso a archivos ni a la red.
_LOCK_DOWN = ("SET enable_external_access=false", "SET autoinstall_known_extensions=false", "SET autoload_known_extensions=false",
              "SET python_enable_replacement_scans=false", "SET lock_configuration=true")


def validate_read_only(query: str) -> str:
    """Valida que la consulta sea una única sentencia de solo lectura y devuelve la consulta limpia."""
    cleaned = _COMMENTS.sub(" ", query).strip().rstrip(";").strip()
    if not cleaned:
        raise ValueError("KikoLens Security: Empty query.")

    skeleton = _STRINGS.sub("''", cleaned)
    if ";" in skeleton:
        raise ValueError("KikoLens Security: Only a single statement is allowed.")
    if not skeleton.upper().startswith(_ALLOWED_START):
        raise ValueError("KikoLens Security: Only read-only queries (SELECT) are allowed.")
    if _FORBIDDEN.search(skeleton):
        raise ValueError("KikoLens Security: Query contains a forbidden keyword.")
    return cleaned


def _register_source(con, source) -> None:
    if isinstance(source, pd.DataFrame):
        con.register("df", source)
        return

    path = Path(str(source))
    suffix = path.suffix.lower()
    escaped = path.as_posix().replace("'", "''")
    if suffix == ".csv":
        con.execute(f"CREATE TABLE df AS SELECT * FROM read_csv_auto('{escaped}')")     # se carga antes de cerrar el acceso a archivos
    elif suffix == ".parquet":
        con.execute(f"CREATE TABLE df AS SELECT * FROM read_parquet('{escaped}')")
    elif suffix in (".xlsx", ".xls"):
        con.register("df", pd.read_excel(path))
    elif suffix == ".json":
        con.register("df", pd.read_json(path))
    else:
        raise ValueError(f"Unsupported file type: {suffix or path.name}")


def _lock_down(con) -> None:
    """Cierra el acceso a archivos, a la red y a variables de Python: desde aquí la consulta solo ve la tabla `df`."""
    for statement in _LOCK_DOWN:
        try:
            con.execute(statement)
        except duckdb.Error:
            if "external_access" in statement or "lock_configuration" in statement:      # estas dos no pueden faltar
                raise


def run_sql_query(filepath_or_df, query: str) -> pd.DataFrame:
    """Ejecuta una consulta de solo lectura sobre un DataFrame o fichero, expuesto como la tabla `df`."""
    try:
        safe_query = validate_read_only(query)
    except ValueError as e:
        raise ValueError(str(e))

    con = duckdb.connect(database=":memory:")
    try:
        _register_source(con, filepath_or_df)
        _lock_down(con)
        return con.execute(safe_query).df()
    except Exception as e:
        raise ValueError(f"SQL Execution Failed: {e}")
    finally:
        con.close()
