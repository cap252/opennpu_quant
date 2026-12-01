import copy
import hashlib
from pathlib import Path
from google.protobuf.message import DecodeError
import onnx
from onnx.external_data_helper import _get_all_tensors, convert_model_from_external_data
from opennpu_quant._io import object_hash, sha256, staged_file
from .._protobuf import is_repeated


def _reject_external_sparse(message):
    # ONNX 1.17's external-data loader omits sparse values and indices.
    if isinstance(message, onnx.SparseTensorProto):
        if any(
            tensor.data_location == onnx.TensorProto.EXTERNAL
            for tensor in (message.values, message.indices)
        ):
            raise ValueError(
                "External sparse ONNX tensors are not supported. "
                "Embed their values and indices or convert to dense weights."
            )
        return
    if isinstance(message, onnx.TensorProto):
        return
    for field, value in message.ListFields():
        if field.type == field.TYPE_MESSAGE:
            children = value if is_repeated(field) else (value,)
            for child in children:
                _reject_external_sparse(child)


def load_model(source):
    """Owned copy of an ONNX model with external weights inlined.

    External data files must stay inside the model's folder.
    """
    if isinstance(source, (str, Path)):
        path = Path(source).resolve()
        header = onnx.load(path, load_external_data=False)
        _reject_external_sparse(header)
        for tensor in _get_all_tensors(header):
            if tensor.data_location == onnx.TensorProto.EXTERNAL:
                location = dict(((v.key, v.value) for v in tensor.external_data)).get(
                    "location", ""
                )
                if not location or not (
                    path.parent / location
                ).resolve().is_relative_to(path.parent):
                    raise ValueError("External data must stay within the model bundle")
        model = onnx.load(path, load_external_data=True)
    elif isinstance(source, onnx.ModelProto):
        model = copy.deepcopy(source)
        _reject_external_sparse(model)
        for tensor in _get_all_tensors(model):
            if tensor.data_location == onnx.TensorProto.EXTERNAL and (
                not tensor.HasField("raw_data")
            ):
                raise ValueError(
                    "Unresolved ONNX external data; provide its original bundle path"
                )
    else:
        raise TypeError("Expected ONNX path or ModelProto")
    convert_model_from_external_data(model)
    for tensor in _get_all_tensors(model):
        tensor.ClearField("data_location")
    return model


def constant_initializers(model):
    """Initializers whose values cannot be overridden by a graph input."""
    inputs = {value.name for value in model.graph.input}
    return [tensor for tensor in model.graph.initializer if tensor.name not in inputs]


def model_identity(source):
    return hashlib.sha256(
        load_model(source).SerializeToString(deterministic=True)
    ).hexdigest()


def external_data_files(path):
    """Resolve referenced weight files without loading their tensor contents."""
    path = Path(path).resolve()
    try:
        model = onnx.load(path, load_external_data=False)
    except DecodeError as error:
        raise ValueError("Invalid ONNX graph: " + str(path)) from error
    _reject_external_sparse(model)
    rows = {}
    for tensor in _get_all_tensors(model):
        if tensor.data_location == onnx.TensorProto.EXTERNAL:
            name = dict((v.key, v.value) for v in tensor.external_data).get("location")
            if not name or Path(name).is_absolute():
                raise ValueError("External data must use a relative bundle path")
            child = (path.parent / name).resolve()
            if not child.is_relative_to(path.parent):
                raise ValueError("External data escapes bundle")
            rows[name] = child
    return rows


def bundle_identity(path):
    path = Path(path).resolve()
    rows = {path.name: sha256(path)}
    rows.update(
        {name: sha256(child) for name, child in external_data_files(path).items()}
    )
    return {"identity": object_hash(rows), "files": rows}


def save_model(model, path):
    """Save a checked model through a temporary file and return bundle hashes.

    Parameters
    ----------
    model : path-like or onnx.ModelProto
        Copied before saving. External weights are materialized; an unresolved
        external-data ModelProto must instead be supplied as its bundle path.
    path : path-like
        Destination ONNX file. Parent directories are created. Each call
        atomically publishes its own file after computing its hashes.

    Returns
    -------
    dict
        {"identity": bundle_hash, "files": {filename: sha256}}; not a hash
        string. The bundle identity includes filenames and file contents.

    Examples
    --------
    With a prepared model:

    >>> from tempfile import TemporaryDirectory
    >>> from opennpu_quant import save_model
    >>> with TemporaryDirectory() as folder:
    ...     saved = save_model(model, folder + '/model.onnx')
    ...     assert 'model.onnx' in saved['files']
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    owned = load_model(model)
    onnx.checker.check_model(owned)
    with staged_file(path) as candidate:
        onnx.save_model(owned, candidate)
        identity = bundle_identity(candidate)
    return identity
