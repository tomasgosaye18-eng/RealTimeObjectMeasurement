"""
yolo.class_filter
-----------------
Filters YOLO detections by class ID or class name.

When ``allowed_classes`` is specified in ``YOLOConfig``, only detections
matching the allowed list are retained.  When the list is empty or
``None``, all detections pass through.

The filter supports both numeric IDs (e.g. ``[0, 2, 3]``) and string names
(e.g. ``["person", "car"]``).  String names are resolved to IDs using the
model's class vocabulary at construction time.

Usage
-----
    from src.yolo import YOLOConfig, ClassFilter

    cfg = YOLOConfig(allowed_classes=["person", "car", "truck"])
    class_map = {0: "person", 2: "car", 7: "truck", 5: "bus"}  # from model

    filt = ClassFilter(cfg, class_map)
    print(filt.is_allowed(0))      # True  (person)
    print(filt.is_allowed(5))      # False (bus)
    print(filt.allowed_ids)        # {0, 2, 7}
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Set, Union

from src.yolo.exceptions import ConfigurationError
from src.yolo.yolo_config import YOLOConfig
from src.utils.logger import get_logger

logger = get_logger(__name__)


class ClassFilter:
    """
    Filters detections to a specified set of allowed classes.

    Parameters
    ----------
    config : YOLOConfig
        Configuration supplying ``allowed_classes`` (list of int or str).
    class_names : dict[int, str]
        Class ID → class name mapping from the loaded YOLO model.

    Attributes
    ----------
    allowed_ids : set[int]
        Set of class IDs that are allowed.  Empty when no filtering is
        active (all classes pass through).
    is_active : bool
        True when at least one class filter is configured.
    """

    def __init__(self, config: YOLOConfig, class_names: Dict[int, str]) -> None:
        self.config = config
        self.class_names = class_names
        self.allowed_ids: Set[int] = self._resolve_allowed_ids()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _resolve_allowed_ids(self) -> Set[int]:
        """
        Convert the config's allowed_classes list into a set of class IDs.

        Returns
        -------
        set[int]
            Empty when no filtering is active (all classes allowed).
        """
        allowed = self.config.allowed_classes
        if not allowed:
            return set()

        ids: Set[int] = set()
        for item in allowed:
            if isinstance(item, int):
                ids.add(item)
            elif isinstance(item, str):
                # Resolve string name → ID
                resolved = self._name_to_id(item)
                if resolved is not None:
                    ids.add(resolved)
                else:
                    logger.warning(
                        "Class name '%s' not found in model vocabulary; ignoring. "
                        "Available classes: %s",
                        item,
                        list(self.class_names.values()),
                    )
            else:
                raise ConfigurationError(
                    f"allowed_classes items must be int or str; got {type(item)}: {item}"
                )

        logger.info("Class filter active: allowed IDs = %s", sorted(ids))
        return ids

    def _name_to_id(self, name: str) -> Optional[int]:
        """Return the class ID matching *name*, or None."""
        name_lower = name.lower().strip()
        for cid, cname in self.class_names.items():
            if cname.lower().strip() == name_lower:
                return cid
        return None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def is_active(self) -> bool:
        """True when class filtering is configured (non-empty allowed_ids)."""
        return len(self.allowed_ids) > 0

    def is_allowed(self, class_id: int) -> bool:
        """
        Return True when the given class ID is allowed.

        Parameters
        ----------
        class_id : int
            Numeric class ID from a detection.

        Returns
        -------
        bool
            True when ``is_active`` is False (no filter) or when
            ``class_id`` is in the allowed set.
        """
        if not self.is_active:
            return True
        return class_id in self.allowed_ids

    def filter_detections(self, detections: List) -> List:
        """
        Return a filtered list containing only allowed detections.

        Parameters
        ----------
        detections : list
            List of detection objects with a ``class_id`` attribute.

        Returns
        -------
        list
            Filtered list (same type as input).  When no filter is active,
            returns the original list unmodified.
        """
        if not self.is_active:
            return detections

        return [det for det in detections if self.is_allowed(det.class_id)]

    def get_allowed_names(self) -> List[str]:
        """
        Return a sorted list of allowed class names.

        Returns
        -------
        list[str]
            All class names matching the allowed IDs.  Empty when no
            filtering is active.
        """
        if not self.is_active:
            return []
        names = [
            self.class_names[cid] for cid in self.allowed_ids
            if cid in self.class_names
        ]
        return sorted(names)

    def __repr__(self) -> str:
        if not self.is_active:
            return "ClassFilter(active=False, all classes allowed)"
        return (
            f"ClassFilter(active=True, allowed_ids={sorted(self.allowed_ids)}, "
            f"allowed_names={self.get_allowed_names()})"
        )
