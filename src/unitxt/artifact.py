import importlib
import inspect
import json
import os
import pkgutil
import re
import subprocess
import warnings
from abc import abstractmethod
from typing import Any, Dict, List, Optional, Tuple, Union, final

from .dataclass import (
    AbstractField,
    Dataclass,
    Field,
    InternalField,
    NonPositionalField,
    fields,
)
from .error_utils import Documentation, UnitxtError, UnitxtWarning, error_context
from .logging_utils import get_logger
from .parsing_utils import (
    separate_inside_and_outside_square_brackets,
)
from .settings_utils import get_constants, get_settings
from .text_utils import camel_to_snake_case, is_camel_case, snake_to_camel_case
from .type_utils import isoftype, issubtype
from .utils import (
    artifacts_json_cache,
    json_dump,
    lru_cache_decorator,
    save_to_file,
    shallow_copy,
)

logger = get_logger()
settings = get_settings()
constants = get_constants()


def import_module_from_file(file_path):
    # Get the module name (file name without extension)
    module_name = os.path.splitext(os.path.basename(file_path))[0]
    # Create a module specification
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    # Create a new module based on the specification
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# snake_case_class_name is read from a catelog entry, the value of a key "__type__"
# this method replaces the Artifact._class_register lookup, for all unitxt classes defined
# top level in any of the src/unitxt/*.py modules, which are all the classes that were registered
# by register_all_artifacts
def get_class_from_artifact_type(snake_case_class_name: str):
    if snake_case_class_name in Artifact._class_register:
        return Artifact._class_register[snake_case_class_name]

    module_path, class_name = find_unitxt_module_and_class_by_classname(
        snake_to_camel_case(snake_case_class_name)
    )

    module = importlib.import_module(module_path)

    if hasattr(module, class_name) and inspect.isclass(getattr(module, class_name)):
        klass = getattr(module, class_name)
        Artifact._class_register[
            snake_case_class_name
        ] = klass  # use _class_register as a cache
        return klass

    raise ValueError(
        f"Could not find the definition of class whose name, snake-cased is {snake_case_class_name}"
    )


def is_name_legal_for_catalog(name):
    return re.match(r"^[\w" + constants.catalog_hierarchy_sep + "]+$", name)


def verify_legal_catalog_name(name):
    assert is_name_legal_for_catalog(
        name
    ), f'Artifict name ("{name}") should be alphanumeric. Use "." for nesting (e.g. myfolder.my_artifact)'


class IllegalCatalogNameError(ValueError):
    """Raised when an artifact reference is not an available catalog entry.

    Used by :func:`sanitize_catalog_identifier` so callers that accept an
    artifact reference from an untrusted source can tell "this is not a usable
    catalog name" apart from any other failure, and answer accordingly. Covers
    both a malformed name and a well-formed one the catalogs do not publish;
    the two are deliberately not distinguished, so the error cannot be used to
    probe which names exist.
    """

    def __init__(self, name):
        self.name = name
        super().__init__(
            f'Artifact reference ("{name}") is not an available catalog entry. A '
            'catalog name is alphanumeric, uses "'
            + constants.catalog_hierarchy_sep
            + '" for nesting (e.g. metrics.accuracy), may carry overrides in '
            "square brackets (e.g. metrics.f1_macro[average=macro]), and must "
            "name an entry the catalogs publish. File paths are not accepted."
        )


@lru_cache_decorator(max_size=1)
def _catalog_name_index(generation: int) -> Dict[str, str]:
    """Maps each catalog name to the catalog's own copy of that string.

    Keyed on a generation counter so that registering a new artifact
    invalidates it; see :func:`invalidate_catalog_name_index`. Values are the
    strings produced by walking the catalogs, so a lookup hands back catalog
    data instead of anything derived from a caller's input.

    Only *local* catalogs are indexed, because ``ls`` walks the filesystem. A
    name published solely by a remote catalog is therefore not resolvable here,
    and a caller that only accepts indexed names (the metrics service) will
    reject it. That is deliberate: consulting a remote catalog would mean an
    HTTP request per lookup, and the name it vouched for would once again be
    one rebuilt from the request rather than catalog data. The remote catalog
    mirrors this repository at the release tag, so the practical gap is a name
    newer than the installed release, or one in an operator's own remote
    catalog.
    """
    from .catalog import ls

    return {name: name for name in ls(to_file=os.devnull)}


_catalog_name_generation = 0


def invalidate_catalog_name_index():
    """Forces the catalog name index to be rebuilt on next use.

    Called when an artifact is added to a catalog at runtime, so a name saved
    during the process's lifetime is still resolvable.
    """
    global _catalog_name_generation
    _catalog_name_generation += 1


def _lookup_catalog_name(name: str) -> Optional[str]:
    """Returns the catalog's own string for ``name``, or None if unknown."""
    index = _catalog_name_index(_catalog_name_generation)
    return index.get(name)


def sanitize_catalog_identifier(
    identifier: str,
) -> Tuple[str, Optional[Dict[str, Any]]]:
    """Validates an artifact reference as a catalog name, returning its parts.

    Intended for references that arrive from an untrusted source (a request URL,
    for example). :func:`fetch_artifact` deliberately accepts filesystem paths as
    well as catalog names, which is right for library callers but not for a value
    an outside caller controls -- there, a path would let that caller name any
    file on the host (CWE-22).

    The name is resolved against the names the catalogs publish, and what comes
    back is the catalog's own string, not a value built from the caller's. That
    distinction is the whole point: a name rebuilt from its validated parts is
    still derived from the request, so it is only ever as good as the checks
    applied to it. Returning catalog data instead means a caller can pass the
    result to a loader without re-validating it.

    The bracketed overrides are returned already parsed, to be applied as
    keyword overrides instead of being re-serialized into the name.

    :param identifier: the artifact reference to validate.
    :return: a tuple ``(name, overrides)``, where ``name`` is the catalog's own
        copy of the resolved name and ``overrides`` is the parsed contents of
        the square brackets, or ``None`` if there were none.
    :raises IllegalCatalogNameError: if ``identifier`` is not a legal catalog
        name, or names nothing the catalogs publish.
    """
    if not isinstance(identifier, str):
        raise IllegalCatalogNameError(identifier)

    try:
        name, args = separate_inside_and_outside_square_brackets(identifier)
    except ValueError as e:
        # Malformed brackets. Reported as an illegal name so the caller can
        # answer with a client error instead of an unhandled failure.
        raise IllegalCatalogNameError(identifier) from e

    if not is_name_legal_for_catalog(name):
        raise IllegalCatalogNameError(identifier)

    # Resolve the request against the names the catalogs actually publish, and
    # return the catalog's own string rather than anything built from the
    # caller's. Rebuilding the name from its validated parts is not enough: the
    # result is still a value derived from the request, so it cannot be any
    # safer than the checks applied to it, and both static analysis and a
    # reviewer are right to treat it as untrusted. Looking the name up replaces
    # it with a string that originates in the catalog listing, which is what
    # lets everything downstream open it without re-validating.
    canonical = _lookup_catalog_name(name)
    if canonical is None:
        raise IllegalCatalogNameError(identifier)

    return canonical, args


def dict_diff_string(dict1, dict2, max_diff=200):
    keys_in_both = dict1.keys() & dict2.keys()
    added = {k: dict2[k] for k in dict2.keys() - dict1.keys()}
    removed = {k: dict1[k] for k in dict1.keys() - dict2.keys()}
    changed = {}
    for k in keys_in_both:
        if str(dict1[k]) != str(dict2[k]):
            changed[k] = (dict1[k], dict2[k])
    result = []

    def format_with_value(k, value, label):
        value_str = str(value)
        return (
            f" - {k} ({label}): {value_str}"
            if len(value_str) <= max_diff
            else f" - {k} ({label})"
        )

    result.extend(format_with_value(k, added[k], "added") for k in added)
    result.extend(format_with_value(k, removed[k], "removed") for k in removed)
    result.extend(
        f" - {k} (changed): {dict1[k]!s} -> {dict2[k]!s}"
        if len(str(dict1[k])) <= max_diff and len(str(dict2[k])) <= 200
        else f" - {k} (changed)"
        for k in changed
    )

    return "\n".join(result)


class Catalogs:
    def __new__(cls):
        if not hasattr(cls, "instance"):
            cls.instance = super().__new__(cls)
            cls.instance.catalogs = []

        return cls.instance

    def __iter__(self):
        self._index = 0  # Initialize/reset the index for iteration
        return self

    def __next__(self):
        while self._index < len(self.catalogs):
            catalog = self.catalogs[self._index]
            self._index += 1
            if (
                settings.use_only_local_catalogs and not catalog.is_local
            ):  # Corrected typo from 'is_loacl' to 'is_local'
                continue
            return catalog
        raise StopIteration

    def register(self, catalog):
        assert isinstance(
            catalog, AbstractCatalog
        ), "catalog must be an instance of AbstractCatalog"
        assert hasattr(catalog, "__contains__"), "catalog must have __contains__ method"
        assert hasattr(catalog, "__getitem__"), "catalog must have __getitem__ method"
        self.catalogs = [catalog, *self.catalogs]

    def unregister(self, catalog):
        assert isinstance(
            catalog, AbstractCatalog
        ), "catalog must be an instance of Catalog"
        assert hasattr(catalog, "__contains__"), "catalog must have __contains__ method"
        assert hasattr(catalog, "__getitem__"), "catalog must have __getitem__ method"
        self.catalogs.remove(catalog)

    def reset(self):
        self.catalogs = []


def maybe_recover_artifacts_structure(obj):
    if Artifact.is_possible_identifier(obj):
        return verbosed_fetch_artifact(obj)
    if isinstance(obj, dict):
        for key, value in obj.items():
            obj[key] = maybe_recover_artifact(value)
        return obj
    if isinstance(obj, list):
        for i in range(len(obj)):
            obj[i] = maybe_recover_artifact(obj[i])
        return obj
    return obj


class UnrecognizedArtifactTypeError(ValueError):
    def __init__(self, type) -> None:
        maybe_class = "".join(word.capitalize() for word in type.split("_"))
        message = f"'{type}' is not a recognized artifact 'type'. Make sure a the class defined this type (Probably called '{maybe_class}' or similar) is defined and/or imported anywhere in the code executed."
        super().__init__(message)


class MissingArtifactTypeError(ValueError):
    def __init__(self, dic) -> None:
        message = (
            f"Missing '__type__' parameter. Expected 'type' in artifact dict, got {dic}"
        )
        super().__init__(message)


class Artifact(Dataclass):
    _class_register = {}

    __type__: str = Field(default=None, final=True, init=False)
    __title__: str = NonPositionalField(
        default=None, required=False, also_positional=False
    )
    __description__: str = NonPositionalField(
        default=None, required=False, also_positional=False
    )
    __tags__: Dict[str, str] = NonPositionalField(
        default_factory=dict, required=False, also_positional=False
    )
    __id__: str = InternalField(default=None, required=False, also_positional=False)

    # if not None, the artifact is deprecated, and once instantiated, that msg
    # is logged as a warning
    __deprecated_msg__: str = NonPositionalField(
        default=None, required=False, also_positional=False
    )

    data_classification_policy: List[str] = NonPositionalField(
        default=None, required=False, also_positional=False
    )

    @classmethod
    def is_artifact_dict(cls, obj):
        return isinstance(obj, dict) and "__type__" in obj

    @classmethod
    def is_possible_identifier(cls, obj):
        return isinstance(obj, str) or cls.is_artifact_dict(obj)

    @classmethod
    def verify_artifact_dict(cls, d):
        if not isinstance(d, dict):
            raise ValueError(
                f"Artifact dict <{d}> must be of type 'dict', got '{type(d)}'."
            )
        if "__type__" not in d:
            raise MissingArtifactTypeError(d)

    @classmethod
    def get_artifact_type(cls):
        return camel_to_snake_case(cls.__name__)

    @classmethod
    def register_class(cls, artifact_class):
        assert issubclass(
            artifact_class, Artifact
        ), f"Artifact class must be a subclass of Artifact, got '{artifact_class}'"
        assert is_camel_case(
            artifact_class.__name__
        ), f"Artifact class name must be legal camel case, got '{artifact_class.__name__}'"

        snake_case_key = camel_to_snake_case(artifact_class.__name__)

        cls._class_register[snake_case_key] = artifact_class

        return snake_case_key

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        cls.register_class(cls)

    @classmethod
    def is_artifact_file(cls, path):
        if not os.path.exists(path) or not os.path.isfile(path):
            return False
        with open(path) as f:
            d = json.load(f)
        return cls.is_artifact_dict(d)

    @classmethod
    def _recursive_load(cls, obj):
        if isinstance(obj, dict):
            new_d = {}
            for key, value in obj.items():
                new_d[key] = cls._recursive_load(value)
            obj = new_d
        elif isinstance(obj, list):
            obj = [cls._recursive_load(value) for value in obj]
        else:
            pass
        if cls.is_artifact_dict(obj):
            cls.verify_artifact_dict(obj)
            artifact_class = get_class_from_artifact_type(obj.pop("__type__"))
            obj = artifact_class.process_data_after_load(obj)
            return artifact_class(**obj)

        return obj

    @classmethod
    def from_dict(cls, d, overwrite_args=None):
        if overwrite_args is not None:
            d = {**d, **overwrite_args}
        cls.verify_artifact_dict(d)
        return cls._recursive_load(d)

    @classmethod
    def load(cls, path, artifact_identifier=None, overwrite_args=None):
        d = artifacts_json_cache(path)
        if "__type__" in d and d["__type__"] == "artifact_link":
            cls.from_dict(d)  # for verifications and warnings
            catalog, artifact_rep, _ = get_catalog_name_and_args(name=d["to"])
            return catalog.get_with_overwrite(
                artifact_rep, overwrite_args=overwrite_args
            )

        new_artifact = cls.from_dict(d, overwrite_args=overwrite_args)
        new_artifact.__id__ = artifact_identifier
        return new_artifact

    def get_pretty_print_name(self):
        if self.__id__ is not None:
            return self.__id__
        return self.__class__.__name__

    def prepare(self):
        if self.__deprecated_msg__:
            warnings.warn(self.__deprecated_msg__, DeprecationWarning, stacklevel=2)

    def prepare_args(self):
        pass

    def verify(self):
        pass

    @final
    def __pre_init__(self, **kwargs):
        self._init_dict = get_raw(kwargs)

    @final
    def verify_data_classification_policy(self):
        if self.data_classification_policy is not None:
            if not isinstance(self.data_classification_policy, list) or not all(
                isinstance(data_classification, str)
                for data_classification in self.data_classification_policy
            ):
                raise ValueError(
                    f"The 'data_classification_policy' of {self.get_pretty_print_name()} "
                    f"must be either None - in case when no policy applies - or a list of "
                    f"strings, for example: ['public']. However, '{self.data_classification_policy}' "
                    f"of type {type(self.data_classification_policy)} was provided instead."
                )

    @final
    def __post_init__(self):
        self.__type__ = self.register_class(self.__class__)

        for field in fields(self):
            if issubtype(
                field.type, Union[Artifact, List[Artifact], Dict[str, Artifact]]
            ):
                value = getattr(self, field.name)
                value = maybe_recover_artifacts_structure(value)
                setattr(self, field.name, value)

        self.verify_data_classification_policy()
        self.prepare_args()
        if not settings.skip_artifacts_prepare_and_verify:
            with error_context(self, action="Prepare Object"):
                self.prepare()
            with error_context(self, action="Verify Object"):
                self.verify()

    def _to_raw_dict(self):
        return {
            "__type__": self.__type__,
            **self.process_data_before_dump(self._init_dict),
        }

    def __deepcopy__(self, memo):
        if id(self) in memo:
            return memo[id(self)]
        new_obj = Artifact.from_dict(self.to_dict())
        memo[id(self)] = new_obj
        return new_obj

    def process_data_before_dump(self, data):
        return data

    @classmethod
    def process_data_after_load(cls, data):
        return data

    def to_json(self):
        data = self.to_dict()

        return json_dump(data)

    def to_yaml(self):
        import yaml

        data = self.to_dict()
        return yaml.dump(data)

    def serialize(self):
        if self.__id__ is not None:
            return self.__id__
        return self.to_json()

    def save(self, path):
        original_args = Artifact.from_dict(self.to_dict()).get_repr_dict()
        current_args = self.get_repr_dict()
        diffs = dict_diff_string(original_args, current_args)
        if diffs:
            raise UnitxtError(
                f"Cannot save catalog artifacts that have changed since initialization. Detected differences in the following fields:\n{diffs}"
            )
        save_to_file(path, self.to_json())

    def verify_instance(
        self, instance: Dict[str, Any], name: Optional[str] = None
    ) -> Dict[str, Any]:
        """Checks if data classifications of an artifact and instance are compatible.

        Raises an error if an artifact's data classification policy does not include that of
        processed data. The purpose is to ensure that any sensitive data is handled in a
        proper way (for example when sending it to some external services).

        Args:
            instance (Dict[str, Any]): data which should contain its allowed data classification policies under key 'data_classification_policy'.

            name (Optional[str]): name of artifact which should be used to retrieve data classification from env. If not specified, then either ``__id__`` or ``__class__.__name__``, are used instead, respectively.

        Returns:
            Dict[str, Any]: unchanged instance.

        :Examples:

        .. code-block:: python

            instance = {"x": "some_text", "data_classification_policy": ["pii"]}

            # Will raise an error as "pii" is not included policy
            metric = Accuracy(data_classification_policy=["public"])
            metric.verify_instance(instance)

            # Will not raise an error
            template = SpanLabelingTemplate(data_classification_policy=["pii", "propriety"])
            template.verify_instance(instance)

            # Will not raise an error since the policy was specified in environment variable:
            UNITXT_DATA_CLASSIFICATION_POLICY = json.dumps({"metrics.accuracy": ["pii"]})
            metric = fetch_artifact("metrics.accuracy")
            metric.verify_instance(instance)

        """
        name = name or self.get_pretty_print_name()
        data_classification_policy = get_artifacts_data_classification(name)
        if not data_classification_policy:
            data_classification_policy = self.data_classification_policy

        if not data_classification_policy:
            return instance

        if not isoftype(instance, Dict[str, Any]):
            raise ValueError(
                f"The instance passed to inference engine is not a dictionary. Instance:\n{instance}"
            )
        instance_data_classification = instance.get("data_classification_policy")
        if not instance_data_classification:
            UnitxtWarning(
                f"The data does not provide information if it can be used by "
                f"'{name}' with the following data classification policy "
                f"'{data_classification_policy}'. This may lead to sending of undesired "
                f"data to external service. Set the 'data_classification_policy' "
                f"of the data to ensure a proper handling of sensitive information.",
                Documentation.DATA_CLASSIFICATION_POLICY,
            )
            return instance

        with error_context(
            self,
            action="Sensitive Data Verification",
            help="https://www.unitxt.ai/en/latest/docs/data_classification_policy.html",
        ):
            if not any(
                data_classification in data_classification_policy
                for data_classification in instance_data_classification
            ):
                raise UnitxtError(
                    f"The instance '{instance} 'has the following data classification policy "
                    f"'{instance_data_classification}', however, the artifact '{name}' "
                    f"is only configured to support the data with classification "
                    f"'{data_classification_policy}'. To enable this either change "
                    f"the 'data_classification_policy' attribute of the artifact, "
                    f"or modify the environment variable "
                    f"'UNITXT_DATA_CLASSIFICATION_POLICY' accordingly.",
                    Documentation.DATA_CLASSIFICATION_POLICY,
                )

        return instance

    def __repr__(self):
        if self.__id__ is not None:
            return self.__id__
        return super().__repr__()


class ArtifactLink(Artifact):
    to: Artifact

    def verify(self):
        if self.to.__id__ is None:
            raise UnitxtError("ArtifactLink must link to existing catalog entry.")


def get_raw(obj):
    if isinstance(obj, Artifact):
        if obj.__id__ is not None:
            return obj.__id__
        return obj._to_raw_dict()

    if isinstance(obj, tuple) and hasattr(obj, "_fields"):  # named tuple
        return type(obj)(*[get_raw(v) for v in obj])

    if isinstance(obj, (list, tuple)):
        return type(obj)([get_raw(v) for v in obj])

    if isinstance(obj, dict):
        return type(obj)({get_raw(k): get_raw(v) for k, v in obj.items()})

    return shallow_copy(obj)


class ArtifactList(list, Artifact):
    def prepare(self):
        for artifact in self:
            artifact.prepare()


class AbstractCatalog(Artifact):
    is_local: bool = AbstractField()

    @abstractmethod
    def __contains__(self, name: str) -> bool:
        pass

    @abstractmethod
    def __getitem__(self, name) -> Artifact:
        pass

    @abstractmethod
    def get_with_overwrite(self, name, overwrite_args) -> Artifact:
        pass


class UnitxtArtifactNotFoundError(UnitxtError):
    def __init__(self, name, catalogs):
        self.name = name
        self.catalogs = catalogs
        msg = (
            f"Artifact {self.name} does not exist, in Unitxt catalogs: {self.catalogs}."
        )
        if settings.use_only_local_catalogs:
            msg += f"\nNotice that unitxt.settings.use_only_local_catalogs is set to True, if you want to use remote catalogs set this settings or the environment variable {settings.use_only_local_catalogs_key}."
        super().__init__(msg)


def fetch_artifact(
    artifact_rep, overwrite_kwargs: Optional[Dict[str, Any]] = None
) -> Tuple[Artifact, Union[AbstractCatalog, None]]:
    """Loads an artifict from one of possible representations.

    (1) If artifact representation is already an Artifact object, return it.
    (2) If artifact representation is a string location of a local file, load the Artifact from the local file.
    (3) If artifact representation is a string name in the catalog, load the Artifact from the catalog.
    (4) If artifact representation is a json string, create a dictionary representation from the string and build an Artifact object from it.
    (5) Otherwise, check that the artifact representation is a dictionary and build an Artifact object from it.
    """
    if isinstance(artifact_rep, Artifact):
        if isinstance(artifact_rep, ArtifactLink):
            return fetch_artifact(artifact_rep.to)
        return artifact_rep, None

    # If local file
    if isinstance(artifact_rep, str) and Artifact.is_artifact_file(artifact_rep):
        artifact_to_return = Artifact.load(artifact_rep)

        return artifact_to_return, None

    # if artifact is a name of a catalog entry
    if isinstance(artifact_rep, str):
        name, _ = separate_inside_and_outside_square_brackets(artifact_rep)
        if is_name_legal_for_catalog(name):
            catalog, artifact_rep, args = get_catalog_name_and_args(name=artifact_rep)
            if overwrite_kwargs is not None:
                if args is None:
                    args = overwrite_kwargs
                else:
                    args.update(overwrite_kwargs)
            artifact_to_return = catalog.get_with_overwrite(
                artifact_rep, overwrite_args=args
            )
            return artifact_to_return, catalog

    # If Json string, first load into dictionary
    if isinstance(artifact_rep, str):
        artifact_rep = json.loads(artifact_rep)
    # Load from dictionary (fails if not valid dictionary)
    return Artifact.from_dict(artifact_rep), None


def get_catalog_name_and_args(
    name: str, catalogs: Optional[List[AbstractCatalog]] = None
):
    name, args = separate_inside_and_outside_square_brackets(name)

    if catalogs is None:
        catalogs = list(Catalogs())

    for catalog in catalogs:
        if name in catalog:
            return catalog, name, args

    raise UnitxtArtifactNotFoundError(name, catalogs)


def verbosed_fetch_artifact(identifier):
    artifact, catalog = fetch_artifact(identifier)
    logger.debug(f"Artifact {identifier} is fetched from {catalog}")
    return artifact


def reset_artifacts_json_cache():
    artifacts_json_cache.cache_clear()


def maybe_recover_artifact(obj):
    if Artifact.is_possible_identifier(obj):
        return verbosed_fetch_artifact(obj)
    return obj


def register_all_artifacts(path):
    for loader, module_name, _is_pkg in pkgutil.walk_packages(path):
        logger.info(__name__)
        if module_name == __name__:
            continue
        logger.info(f"Loading {module_name}")
        # Import the module
        module = loader.find_module(module_name).load_module(module_name)

        # Iterate over every object in the module
        for _name, obj in inspect.getmembers(module):
            # Make sure the object is a class
            if inspect.isclass(obj):
                # Make sure the class is a subclass of Artifact (but not Artifact itself)
                if issubclass(obj, Artifact) and obj is not Artifact:
                    logger.info(obj)


def get_artifacts_data_classification(artifact: str) -> Optional[List[str]]:
    """Loads given artifact's data classification policy from an environment variable.

    Args:
        artifact (str): Name of the artifact which the data classification policy
            should be retrieved for. For example "metrics.accuracy".

    Returns:
        Optional[List[str]] - Data classification policies for the specified artifact
            if they were found, or None otherwise.
    """
    data_classification = settings.data_classification_policy
    if data_classification is None:
        return None

    error_msg = (
        f"If specified, the value of 'UNITXT_DATA_CLASSIFICATION_POLICY' "
        f"should be a valid json dictionary. Got '{data_classification}' "
        f"instead."
    )

    try:
        data_classification = json.loads(data_classification)
    except json.decoder.JSONDecodeError as e:
        raise RuntimeError(error_msg) from e

    if not isinstance(data_classification, dict):
        raise RuntimeError(error_msg)

    for artifact_name, artifact_data_classifications in data_classification.items():
        if (
            not isinstance(artifact_name, str)
            or not isinstance(artifact_data_classifications, list)
            or not all(
                isinstance(artifact_data_classification, str)
                for artifact_data_classification in artifact_data_classifications
            )
        ):
            raise UnitxtError(
                "'UNITXT_DATA_CLASSIFICATION_POLICY' should be of type "
                "'Dict[str, List[str]]', where a artifact's name is a key, and a "
                "value is a list of data classifications used by that artifact.",
                Documentation.DATA_CLASSIFICATION_POLICY,
            )

    if artifact not in data_classification.keys():
        return None

    return data_classification.get(artifact)


def find_unitxt_module_and_class_by_classname(camel_case_class_name: str):
    """Find a module, a member of src/unitxt, that contains the definition of the class."""
    dir = os.path.dirname(__file__)  # dir  src/unitxt
    try:
        result = subprocess.run(
            ["grep", "-irwE", "^class +" + camel_case_class_name, dir],
            capture_output=True,
        ).stdout.decode("ascii")
        results = result.split("\n")
        assert len(results) == 2, f"returned: {results}"
        assert results[-1] == "", f"last result is {results[-1]} rather than ''"
        to_return_module = (
            results[0].split(":")[0][:-3].replace("/", ".")
        )  # trim the .py and replace
        to_return_class_name = results[0].split(":")[1][
            6 : 6 + len(camel_case_class_name)
        ]
        return to_return_module[
            to_return_module.rfind("unitxt.") :
        ], to_return_class_name
    except Exception as e:
        raise ValueError(
            f"Could not find the unitxt module, under unitxt/src/unitxt, in which class {camel_case_class_name} is defined"
        ) from e
