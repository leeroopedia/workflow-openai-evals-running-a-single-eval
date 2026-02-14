"""
Registry system for resolving eval specs and completion functions.

The Registry loads YAML configuration files from one or more directories
and provides lookup methods to resolve string names into Python class
instances. It supports:

- Eval specs: mapping eval names to Eval subclasses and their arguments
- Completion function specs: mapping model names to CompletionFn classes
- Alias resolution: eval names can reference other eval names

Typical usage in the oaieval CLI:

    registry = Registry()
    eval_spec = registry.get_eval("test-match")
    completion_fn = registry.make_completion_fn("gpt-3.5-turbo")

In the OpenAI Evals codebase, this corresponds to:
    evals/registry.py (Registry class, make_completion_fn, get_eval)
"""

import importlib
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import yaml

logger = logging.getLogger(__name__)

# Chat-based models that use the chat completions API
CHAT_MODELS = {
    "gpt-3.5-turbo",
    "gpt-3.5-turbo-0301",
    "gpt-3.5-turbo-0613",
    "gpt-3.5-turbo-1106",
    "gpt-3.5-turbo-16k",
    "gpt-4",
    "gpt-4-0314",
    "gpt-4-0613",
    "gpt-4-1106-preview",
    "gpt-4-turbo",
    "gpt-4-turbo-preview",
    "gpt-4o",
    "gpt-4o-mini",
}


@dataclass
class CompletionFnSpec:
    """Specification for a completion function loaded from the registry.

    Attributes:
        cls: Fully qualified class name (e.g. "evals.completion_fns.openai.OpenAIChatCompletionFn")
        args: Constructor keyword arguments
        key: Registry lookup key
        group: Registry group for organization
    """

    cls: str
    args: Optional[Dict[str, Any]] = None
    key: Optional[str] = None
    group: Optional[str] = None


@dataclass
class EvalSpec:
    """Specification for an evaluation loaded from the registry.

    Attributes:
        cls: Fully qualified class name of the Eval subclass
        registry_path: Path to the registry directory containing the YAML file
        args: Constructor keyword arguments (includes dataset path, parameters)
        key: Registry lookup key (eval name)
        group: Registry group for organization
    """

    cls: str
    registry_path: Optional[Path] = None
    args: Optional[Dict[str, Any]] = None
    key: Optional[str] = None
    group: Optional[str] = None


@dataclass
class RunSpec:
    """Specification for a single evaluation run.

    Generated at the start of each oaieval invocation and passed to
    the recorder to track metadata about the run.

    Attributes:
        completion_fns: List of completion function names used
        eval_name: Full eval name (e.g. "test-match.dev.match-v1")
        base_eval: Base eval name (before first ".")
        split: Split name (after first ".")
        run_config: Full configuration dict
        created_by: Username who initiated the run
        run_id: Auto-generated unique identifier
        created_at: ISO timestamp of run creation
    """

    completion_fns: List[str]
    eval_name: str
    base_eval: str
    split: str
    run_config: Dict[str, Any]
    created_by: str = ""
    run_id: str = ""
    created_at: str = ""

    def __post_init__(self) -> None:
        import datetime

        now = datetime.datetime.now(datetime.timezone.utc)
        self.run_id = now.strftime("%y%m%d%H%M%S") + str(id(self))[-5:]
        self.created_at = now.isoformat()


def is_chat_model(model_name: str) -> bool:
    """Check if a model name corresponds to a chat-based model.

    In the evals framework, chat models are handled differently because
    they expect messages in [{"role": ..., "content": ...}] format rather
    than plain text prompts.

    Args:
        model_name: The model identifier to check.

    Returns:
        True if the model uses the chat completions API.
    """
    if model_name in CHAT_MODELS:
        return True
    # Heuristic: models with "gpt-3.5-turbo" or "gpt-4" prefix are chat models
    for prefix in ("gpt-3.5-turbo", "gpt-4", "gpt-4o"):
        if model_name.startswith(prefix):
            return True
    return False


def make_object(cls_path: str, **kwargs: Any) -> Any:
    """Instantiate a class from its fully qualified path.

    This is the core factory function used by the registry to turn a
    class path string (e.g. "evals.elsuite.basic.match.Match") into
    an actual Python object.

    Args:
        cls_path: Dotted path to the class (e.g. "module.submodule.ClassName").
        **kwargs: Constructor keyword arguments.

    Returns:
        An instance of the specified class.

    Raises:
        ImportError: If the module cannot be found.
        AttributeError: If the class doesn't exist in the module.
    """
    module_path, _, class_name = cls_path.rpartition(".")
    module = importlib.import_module(module_path)
    cls = getattr(module, class_name)
    return cls(**kwargs)


class Registry:
    """Central registry for looking up evals and completion functions.

    The registry reads YAML files from configured directories and provides
    methods to resolve string names into specs and class instances.

    In the OpenAI Evals codebase:
        - Default paths: {package}/registry and ~/.evals
        - Eval YAML files: evals/registry/evals/*.yaml
        - Completion fn YAML files: evals/registry/completion_fns/*.yaml

    Example YAML entry for an eval::

        test-match:
          id: test-match.dev.match-v1

        test-match.dev.match-v1:
          class: evals.elsuite.basic.match:Match
          args:
            samples_jsonl: test/test_match.jsonl

    Args:
        registry_paths: Directories to scan for YAML configuration files.
    """

    SPEC_RESERVED_KEYWORDS = {"key", "group", "cls"}

    def __init__(self, registry_paths: Optional[Sequence[Path]] = None) -> None:
        self.registry_paths = list(registry_paths) if registry_paths else []
        self._evals: Dict[str, dict] = {}
        self._completion_fns: Dict[str, dict] = {}

    def add_registry_paths(self, paths: Sequence[Path]) -> None:
        """Add additional directories to search for YAML registry files."""
        self.registry_paths.extend(paths)

    def load_directory(self, directory: Path, resource_type: str = "evals") -> None:
        """Load all YAML files from a directory into the registry.

        Args:
            directory: Path to scan for YAML files.
            resource_type: One of "evals", "completion_fns", "solvers".
        """
        target = self._evals if resource_type == "evals" else self._completion_fns
        yaml_dir = directory / resource_type
        if not yaml_dir.exists():
            logger.debug("Registry directory does not exist: %s", yaml_dir)
            return

        for yaml_file in sorted(yaml_dir.glob("*.yaml")):
            with open(yaml_file) as f:
                data = yaml.safe_load(f)
            if data:
                for key, value in data.items():
                    if isinstance(value, dict):
                        value["key"] = key
                        value["registry_path"] = str(yaml_dir)
                    target[key] = value
        logger.info(
            "Loaded %d %s entries from %s", len(target), resource_type, directory
        )

    def get_eval(self, name: str) -> Optional[EvalSpec]:
        """Look up an eval by name, resolving alias chains.

        The registry supports aliases where one eval name points to another
        via the "id" field. This method follows the chain until it finds
        a concrete spec with a "class" (cls) field.

        In the source: evals/registry.py:L210-211

        Args:
            name: The eval name to look up (e.g. "test-match").

        Returns:
            An EvalSpec if found, or None.
        """
        spec_data = self._evals.get(name)
        if spec_data is None:
            return None

        # Follow alias chain
        visited = set()
        while isinstance(spec_data, dict) and "id" in spec_data:
            alias = spec_data["id"]
            if alias in visited:
                logger.error("Circular alias detected for eval: %s", name)
                return None
            visited.add(alias)
            spec_data = self._evals.get(alias)

        if not isinstance(spec_data, dict) or "class" not in spec_data:
            return None

        args = {
            k: v
            for k, v in spec_data.items()
            if k not in self.SPEC_RESERVED_KEYWORDS and k not in ("class", "id", "registry_path")
        }
        return EvalSpec(
            cls=spec_data["class"],
            registry_path=Path(spec_data.get("registry_path", "")),
            args=args if args else None,
            key=spec_data.get("key"),
            group=spec_data.get("group"),
        )

    def make_completion_fn(self, name: str, **kwargs: Any) -> Any:
        """Create a completion function instance from a name.

        This is the primary factory method. It handles three cases:
        1. The name is a known chat model -> OpenAIChatCompletionFn
        2. The name is a registered completion function -> instantiate from spec
        3. The name is an unknown model -> OpenAIChatCompletionFn (default)

        In the source: evals/registry.py:L120-151

        Args:
            name: Model name (e.g. "gpt-4") or registered completion fn key.
            **kwargs: Additional arguments passed to the constructor.

        Returns:
            A CompletionFn instance ready for evaluation.
        """
        from src.completion_fns.openai_fn import OpenAIChatCompletionFn

        if name == "dummy":
            from src.completion_fns.protocol import DummyCompletionFn
            return DummyCompletionFn()

        if is_chat_model(name):
            return OpenAIChatCompletionFn(model=name, **kwargs)

        # Check registered completion functions
        spec_data = self._completion_fns.get(name)
        if spec_data and isinstance(spec_data, dict) and "class" in spec_data:
            args = spec_data.get("args", {})
            args.update(kwargs)
            return make_object(spec_data["class"], **args)

        # Default: assume it's a chat model
        logger.info("Assuming '%s' is a chat model", name)
        return OpenAIChatCompletionFn(model=name, **kwargs)

    def get_class(self, spec: EvalSpec) -> type:
        """Get the Python class referenced by an EvalSpec.

        Args:
            spec: An EvalSpec with a cls field.

        Returns:
            The class object (not an instance).
        """
        module_path, _, class_name = spec.cls.rpartition(":")
        if not module_path:
            module_path, _, class_name = spec.cls.rpartition(".")
        module = importlib.import_module(module_path)
        return getattr(module, class_name)

    def list_evals(self) -> List[str]:
        """Return all registered eval names."""
        return sorted(self._evals.keys())

    def list_completion_fns(self) -> List[str]:
        """Return all registered completion function names."""
        return sorted(self._completion_fns.keys())
