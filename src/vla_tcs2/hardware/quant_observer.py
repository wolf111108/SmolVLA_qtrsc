"""Opt-in exact-code observer. Disabled path has no tensor work or torch import."""

from contextlib import contextmanager
from contextvars import ContextVar

_OBSERVER = ContextVar("hardware_quant_observer", default=None)


@contextmanager
def bind_module_observer(layer, attribute, callback):
    """Bind to the module so LIBERO policy worker threads see the observer."""
    missing = object()
    previous = getattr(layer, attribute, missing)
    setattr(layer, attribute, callback)
    try:
        yield
    finally:
        if previous is missing:
            delattr(layer, attribute)
        else:
            setattr(layer, attribute, previous)


def observe_outlier_linear(layer, callback):
    return bind_module_observer(layer, "_outlier_linear_observer", callback)


def outlier_linear_observer(layer):
    return getattr(layer, "_outlier_linear_observer", None)


@contextmanager
def observe_quantized_operands(callback):
    token = _OBSERVER.set(callback)
    try:
        yield
    finally:
        _OBSERVER.reset(token)


def emit_quantized_operands(
    layer, a, b, a_code, b_code, output, output_code, *, linear
):
    observer = _OBSERVER.get()
    if observer is not None:
        observer(layer, a, b, a_code, b_code, output, output_code, linear=linear)
