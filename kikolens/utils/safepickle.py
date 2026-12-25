"""Apertura restringida de modelos guardados con joblib (pickle).

Un pickle puede ejecutar código al abrirse. Aquí se abre con un deserializador que solo acepta las clases de las bibliotecas que
forman un modelo (scikit-learn, numpy, pandas, scipy...) y rechaza `os.system`, `subprocess`, `eval` y compañía, que es lo que
usan los archivos maliciosos. Es una defensa en profundidad, no una caja de arena: sigue siendo cierto que solo conviene abrir
modelos propios o de confianza."""
import pickle
import re
import threading

import joblib
from joblib import numpy_pickle

_LOCK = threading.Lock()
_BUILTINS = {"list", "dict", "set", "frozenset", "tuple", "int", "float", "complex", "str", "bytes", "bytearray", "bool", "slice", "range",
             "object", "NoneType", "Ellipsis", "NotImplemented"}
_EXACT = {("copyreg", "_reconstructor"), ("_codecs", "encode"), ("functools", "partial"), ("decimal", "Decimal"),
          ("collections", "OrderedDict"), ("collections", "defaultdict"), ("collections", "Counter"), ("collections", "deque"),
          # pandas 3 guarda el texto con Arrow: solo lo imprescindible de pyarrow, no el módulo entero (que lee y escribe archivos)
          ("pyarrow.lib", "_restore_array"), ("pyarrow.lib", "py_buffer"), ("pyarrow.lib", "type_for_alias"),
          ("pyarrow.lib", "_reconstruct_record_batch"), ("pyarrow.lib", "_reconstruct_table")}
_PREFIXES = ("sklearn.", "numpy.", "pandas.", "scipy.", "xgboost.", "lightgbm.", "catboost.", "torch.", "datetime", "joblib.numpy_pickle",
             "kikolens.analyze.", "kikolens.pipeline.", "kikolens.utils.dtypes", "kikolens.utils.sklearn_compat")
# Partes de bibliotecas permitidas que leen o escriben archivos, descargan o ejecutan cosas: nunca forman parte de un modelo.
_BLOCKED_PARTS = ("f2py", "distutils", "testing", "npyio", "ctypeslib", "_datasource", "scipy.io", "pandas.io", "pandas.util", "sklearn.datasets",
                  "sklearn.externals", "sklearn.utils._testing", "torch.hub", "torch.utils", "torch.distributed", "torch.jit",
                  "torch.serialization", "torch.multiprocessing", "torch.testing", "kikolens.analyze.monitor", "kikolens.analyze.governance")
_BLOCKED_NAME = re.compile(r"_*(load|read|fetch|open|eval|exec|system|popen|spawn|run|call|save|dump|write|memmap|fromfile|genfromtxt|getattr|"
                           r"setattr|delattr|import|compile|input|urlopen|urlretrieve)", re.IGNORECASE)
_state = {"made": 0}


def _check(module: str, name: str) -> None:
    if module == "builtins":
        if name in _BUILTINS:
            return
    elif (module, name) in _EXACT:
        return
    elif f"{module}.".startswith(_PREFIXES) and not any(part in f"{module}." for part in _BLOCKED_PARTS) and not _BLOCKED_NAME.match(name):
        return
    raise pickle.UnpicklingError(f"The file refers to '{module}.{name}', which a model never needs. It was not opened.")


class _RestrictedUnpickler(numpy_pickle.NumpyUnpickler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        _state["made"] += 1

    def find_class(self, module, name):
        _check(module, name)
        found = super().find_class(module, name)
        if module.startswith("kikolens.") and not isinstance(found, type):
            raise pickle.UnpicklingError(f"The file refers to '{module}.{name}', which a model never needs. It was not opened.")
        return found


def load(source):
    """Abre un modelo de joblib (ruta o archivo en memoria) rechazando todo lo que no sea parte de un modelo."""
    with _LOCK:
        original, before = numpy_pickle.NumpyUnpickler, _state["made"]
        numpy_pickle.NumpyUnpickler = _RestrictedUnpickler
        try:
            value = joblib.load(source)
        finally:
            numpy_pickle.NumpyUnpickler = original
        if _state["made"] == before:                                  # joblib cambió por dentro: no se abre nada sin la restricción
            raise pickle.UnpicklingError("The safe loader could not be applied with this version of joblib.")
        return value
