"""List-compatible sequence metadata protected against in-place edits."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, List, NoReturn, SupportsIndex, Tuple


class _ReadOnlyList(list):
    """A list-compatible snapshot. Augmentation builds a replacement for validation."""

    __slots__ = ()

    @staticmethod
    def _refuse() -> NoReturn:
        raise TypeError("this stored vector is read-only; assign a new vector to change it")

    def __setitem__(self, *args: Any) -> None:
        self._refuse()

    def __delitem__(self, *args: Any) -> None:
        self._refuse()

    def append(self, *args: Any) -> None:
        self._refuse()

    def extend(self, *args: Any) -> None:
        self._refuse()

    def insert(self, *args: Any) -> None:
        self._refuse()

    def pop(self, *args: Any) -> Any:
        self._refuse()

    def remove(self, *args: Any) -> None:
        self._refuse()

    def clear(self) -> None:
        self._refuse()

    def sort(self, *args: Any, **kwargs: Any) -> None:
        self._refuse()

    def reverse(self) -> None:
        self._refuse()

    def __iadd__(self, other: Iterable[Any]) -> List[Any]:  # type: ignore[override,misc]
        return list(self) + list(other)

    def __imul__(self, count: SupportsIndex) -> List[Any]:  # type: ignore[override]
        return list(self) * count

    def __reduce__(self) -> Tuple[type, Tuple[List[Any]]]:
        return (type(self), (list(self),))
