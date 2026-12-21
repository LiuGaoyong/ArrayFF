"""Modified embedded atom method."""

from typing import TYPE_CHECKING

from arrayff.models.meam.meam import MEAM

if TYPE_CHECKING:
    from arrayff.models.meam._torch import MEAMTorch

__all__ = ["MEAM", "MEAMTorch"]


def __getattr__(name: str):
    if name == "MEAMTorch":
        from arrayff.models.meam._torch import MEAMTorch

        return MEAMTorch
    raise AttributeError(name)
