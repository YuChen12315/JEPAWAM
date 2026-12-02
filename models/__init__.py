"""Model factory for Omega-Touch."""

from importlib import import_module
from typing import Any, Callable, Dict, Tuple

MODEL_REGISTRY: Dict[str, Any] = {}
MODEL_MODULE_REGISTRY: Dict[str, str] = {}


def register_model(name: str, model: Any, module_name: str | None = None) -> None:
    """Register a model class or constructor under a specific name."""
    MODEL_REGISTRY[name] = model
    if module_name is not None:
        MODEL_MODULE_REGISTRY[name] = module_name


def _import_model(name: str) -> Any:
    module_name = f"{__name__}.{name}"
    module = import_module(module_name)
    candidates = [
        getattr(module, "MODEL", None),
        getattr(module, "Model", None),
        getattr(module, "modeling", None),
        getattr(module, name, None),
        getattr(module, name.title(), None),
    ]
    for candidate in candidates:
        if candidate is not None:
            return candidate
    raise AttributeError(
        f"No model class found in '{module_name}'."
    )

def create_model(model_name: str, *args: Any, **kwargs: Any) -> Any:
    """Create and return a model instance by name.

    The name can be a registered model or the name of a submodule
    inside the models package.
    """
    model_cls = MODEL_REGISTRY.get(model_name)
    if model_cls is None:
        model_cls = _import_model(model_name)
    print("import model: ", model_name)
    return model_cls(*args, **kwargs)


def get_model_trainer(name: str) -> Tuple[Callable[..., Any], Callable[..., Any]]:
    """Return the train/val callables for a registered model name."""
    module_name = MODEL_MODULE_REGISTRY.get(name)
    if module_name is None:
        module_name = f"{__name__}.{name}"
    module = import_module(module_name)
    if not hasattr(module, "train") or not hasattr(module, "val"):
        raise AttributeError(f"Module '{module_name}' does not export train/val.")
    return module.train, module.val


def _lazy_modeling(module_name: str) -> Any:
    def _create(*args: Any, **kwargs: Any) -> Any:
        module = import_module(module_name)
        return module.modeling(*args, **kwargs)

    return _create

register_model("act", _lazy_modeling("models.act"), "models.act")
register_model("ACT", _lazy_modeling("models.act"), "models.act")
register_model("dp", _lazy_modeling("models.dp"), "models.dp")
register_model("DiffusionModel", _lazy_modeling("models.dp"), "models.dp")
register_model("deco", _lazy_modeling("models.deco"), "models.deco")
register_model("DECO", _lazy_modeling("models.deco"), "models.deco")
register_model("DECO_WM", _lazy_modeling("models.DECO_WM"), "models.DECO_WM")
register_model("DECO_WM_PRO", _lazy_modeling("models.DECO_WM_PRO"), "models.DECO_WM_PRO")
register_model("DACO", _lazy_modeling("models.DECO_WM"), "models.DECO_WM")
register_model("A2AWM", _lazy_modeling("models.A2AWM"), "models.A2AWM")
register_model("a2awm", _lazy_modeling("models.A2AWM"), "models.A2AWM")
register_model("JEPAWM", _lazy_modeling("models.JEPAWM"), "models.JEPAWM")
register_model("jepawm", _lazy_modeling("models.JEPAWM"), "models.JEPAWM")
register_model("DecoTac", _lazy_modeling("models.DecoTac"), "models.DecoTac")
register_model("VTACFormer", _lazy_modeling("models.vtacformer"), "models.vtacformer")

