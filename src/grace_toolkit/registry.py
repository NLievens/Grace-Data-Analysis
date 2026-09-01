"""
Procedure registry.

Each procedure module registers itself with @register("name").
main.py looks procedures up here by the 'name' given in a config's
[procedure] section, so adding a new procedure never requires touching
main.py — just add a new file under procedures/ and import it below.
"""

# External Imports
from typing import Callable, Dict, Type


# Initialize the registry dictionary (Key = procedure name, Value = procedure class)
_REGISTRY: Dict[str, Type] = {}


# Define the register decorator to add a procedure class to the registry
def register(name: str) -> Callable[[Type], Type]:
    def wrapper(cls: Type) -> Type:
        # Check if the procedure name is already registered to avoid duplicates
        if name in _REGISTRY:
            raise ValueError(f"Procedure '{name}' is already registered.")

        # Add the class to the registry under the specified name
        _REGISTRY[name] = cls

        return cls
    
    return wrapper


# Define a function to retrieve a procedure class by name from the registry
def get_procedure(name: str) -> Type:
    # Check if the requested procedure name exists in the registry
    if name not in _REGISTRY:
        available = ", ".join(sorted(_REGISTRY)) or "(none registered)"
        raise KeyError(f"Unknown procedure '{name}'. Available: {available}")
    
    return _REGISTRY[name]


# Import Procedure Modules (@register decorators run and populate the registry)
from grace_toolkit.procedures.gravity_maps import baseline              # noqa: E402,F401
from grace_toolkit.procedures.gravity_maps import single_data_file      # noqa: E402,F401
from grace_toolkit.procedures.gravity_maps import double_data_file      # noqa: E402,F401

from grace_toolkit.procedures.filters import double_data_filter         # noqa: E402,F401

