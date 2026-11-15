# SPDX-License-Identifier: Apache-2.0
"""CPU control-plane contracts for ASU snapshots and P/D dense-slot binding.

Device directories belong to the backend. Bind/release only at request boundaries,
with outstanding transfers drained before a destination is reused.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

LAYOUT_VERSION = 1
INVALID_DENSE_SLOT = -1
MAX_DENSE_SLOT = (1 << 31) - 1
MAX_INT64 = (1 << 63) - 1


def _integer(value, name, *, minimum=0, maximum=MAX_INT64):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{name} must be an integer in [{minimum}, {maximum}]")


def _namespace(value):
    _integer(value, "namespace")


@dataclass(frozen=True)
class PlaneLayout:
    layer_id: int
    plane: int
    token_bytes: int
    region_id: int = 0
    base_offset: int = 0

    def __post_init__(self):
        _integer(self.layer_id, "layer_id")
        _integer(self.plane, "plane", maximum=1)
        _integer(self.token_bytes, "token_bytes", minimum=1)
        _integer(self.region_id, "region_id")
        _integer(self.base_offset, "base_offset")


@dataclass(frozen=True)
class RegionBinding:
    """Logical local registration extent; runtime owns addresses and MR lifetime."""

    region_id: int
    bytes: int

    def __post_init__(self):
        _integer(self.region_id, "region_id")
        _integer(self.bytes, "region bytes", minimum=1)


@dataclass(frozen=True)
class KVLayout:
    version: int
    block_size: int
    capacity_slots: int
    remote_block_stride: int
    planes: tuple[PlaneLayout, ...]

    def __post_init__(self):
        if type(self.version) is not int or self.version != LAYOUT_VERSION:
            raise ValueError("Unsupported ASU layout version")
        _integer(self.block_size, "block_size", minimum=1)
        _integer(self.capacity_slots, "capacity_slots", minimum=1, maximum=MAX_DENSE_SLOT + 1)
        _integer(self.remote_block_stride, "remote_block_stride", minimum=1)
        object.__setattr__(self, "planes", tuple(self.planes))
        if not self.planes or any(not isinstance(plane, PlaneLayout) for plane in self.planes):
            raise ValueError("layout requires PlaneLayout entries")
        keys = [(plane.layer_id, plane.plane) for plane in self.planes]
        if len(set(keys)) != len(keys):
            raise ValueError("Duplicate layer/plane layout")
        for layer in {plane.layer_id for plane in self.planes}:
            if (layer, 0) not in keys:
                raise ValueError("Each layer requires a K plane")
        for plane in self.planes:
            if self.block_bytes(plane) > self.remote_block_stride:
                raise ValueError("Remote stride is smaller than a plane block")
        _integer(self.capacity_slots * self.remote_block_stride, "remote capacity bytes", minimum=1)

    def block_bytes(self, plane):
        return self.block_size * plane.token_bytes

    def plane(self, layer_id, plane):
        _integer(layer_id, "layer_id")
        _integer(plane, "plane", maximum=1)
        return next((item for item in self.planes if (item.layer_id, item.plane) == (layer_id, plane)), None)

    def planes_for_layer(self, layer_id):
        _integer(layer_id, "layer_id")
        result = tuple(sorted((item for item in self.planes if item.layer_id == layer_id), key=lambda item: item.plane))
        if not result:
            raise ValueError(f"Unknown layer {layer_id}")
        return result

    def validate_regions(self, regions: Sequence[RegionBinding], local_num_blocks: int):
        _integer(local_num_blocks, "local_num_blocks", minimum=1)
        regions = tuple(regions)
        if any(not isinstance(region, RegionBinding) for region in regions):
            raise ValueError("regions must contain RegionBinding entries")
        mapping = {region.region_id: region.bytes for region in regions}
        if len(mapping) != len(regions):
            raise ValueError("Duplicate logical region ID")
        spans = {}
        for plane in self.planes:
            end = plane.base_offset + local_num_blocks * self.block_bytes(plane)
            if end > mapping.get(plane.region_id, 0):
                raise ValueError("Plane block capacity exceeds its logical region")
            for start, previous_end in spans.setdefault(plane.region_id, []):
                if plane.base_offset < previous_end and start < end:
                    raise ValueError("Local plane bindings overlap")
            spans[plane.region_id].append((plane.base_offset, end))

    @property
    def storage_signature(self):
        """Remote byte contract, independent of P/D local registration placement."""
        return (
            self.version,
            self.block_size,
            self.capacity_slots,
            self.remote_block_stride,
            tuple(sorted((p.layer_id, p.plane, p.token_bytes) for p in self.planes)),
        )

    def storage_compatible_with(self, other):
        return isinstance(other, KVLayout) and self.storage_signature == other.storage_signature

    def to_manifest(self, *, storage_only=False):
        planes = [dict(layer_id=p.layer_id, plane=p.plane, token_bytes=p.token_bytes) for p in self.planes]
        if not storage_only:
            for value, plane in zip(planes, self.planes):
                value.update(region_id=plane.region_id, base_offset=plane.base_offset)
        return dict(
            version=self.version,
            block_size=self.block_size,
            capacity_slots=self.capacity_slots,
            remote_block_stride=self.remote_block_stride,
            planes=planes,
        )

    @classmethod
    def from_manifest(cls, value):
        if not isinstance(value, Mapping):
            raise ValueError("layout manifest must be a mapping")
        try:
            return cls(
                version=value["version"],
                block_size=value["block_size"],
                capacity_slots=value["capacity_slots"],
                remote_block_stride=value["remote_block_stride"],
                planes=tuple(PlaneLayout(**plane) for plane in value["planes"]),
            )
        except (KeyError, TypeError) as error:
            raise ValueError("Incomplete or invalid layout manifest") from error


@dataclass(frozen=True)
class StorageSnapshot:
    version: int
    namespace: int
    model_id: int
    generation: int
    layout: KVLayout
    slot_map: Mapping[str, int]
    legacy: bool = False

    def __post_init__(self):
        if type(self.version) is not int or self.version != LAYOUT_VERSION:
            raise ValueError("Unsupported ASU snapshot version")
        _namespace(self.namespace)
        _integer(self.model_id, "model_id")
        _integer(self.generation, "generation")
        if not isinstance(self.layout, KVLayout):
            raise ValueError("snapshot requires a KVLayout")
        if not isinstance(self.slot_map, Mapping) or not self.slot_map:
            raise ValueError("snapshot requires a nonempty dense slot map")
        slots = dict(self.slot_map)
        for key, slot in slots.items():
            try:
                parts = key.split(":")
                layer, plane, source = (int(part) for part in parts)
                if key != f"{layer}:{plane}:{source}":
                    raise ValueError("Noncanonical storage key")
                _integer(source, "source physical block")
                if self.layout.plane(layer, plane) is None:
                    raise ValueError("Unknown storage layer/plane")
                _integer(slot, "dense slot", maximum=min(MAX_DENSE_SLOT, self.layout.capacity_slots - 1))
            except (AttributeError, TypeError, ValueError) as error:
                raise ValueError(f"Invalid storage entry {key!r}") from error
        if len(set(slots.values())) != len(slots):
            raise ValueError("Duplicate dense slot assignment")
        object.__setattr__(self, "slot_map", MappingProxyType(slots))

    def __deepcopy__(self, memo):
        # Frozen layout/planes and a copied read-only slot map may be shared by
        # directory candidates; only their mutable bindings must be copied.
        return self

    def verify_identity(self, namespace, model_id, generation):
        _namespace(namespace)
        _integer(model_id, "model_id")
        _integer(generation, "generation")
        if (self.namespace, self.model_id, self.generation) != (namespace, model_id, generation):
            raise ValueError("Snapshot namespace/model_id/generation mismatch")

    def to_manifest(self):
        return dict(
            version=self.version,
            namespace=self.namespace,
            model_id=self.model_id,
            generation=self.generation,
            layout=self.layout.to_manifest(storage_only=True),
            slot_map=dict(self.slot_map),
        )

    @classmethod
    def from_manifest(cls, value, *, allow_legacy=False, layout=None, namespace=None, model_id=None, generation=None):
        if not isinstance(value, Mapping):
            raise ValueError("snapshot manifest must be a mapping")
        if "version" not in value:
            if not allow_legacy:
                raise ValueError("Legacy manifest requires explicit allow_legacy")
            if layout is None or namespace is None or model_id is None or generation is None:
                raise ValueError("Legacy manifest requires explicit layout, namespace, model_id and generation")
            stride = value.get("remote_block_stride", layout.remote_block_stride)
            if stride != layout.remote_block_stride:
                raise ValueError("Legacy remote stride mismatch")
            slots = value.get("slot_map", value.get("block_slots", value.get("slots", value)))
            return cls(LAYOUT_VERSION, namespace, model_id, generation, layout, slots, legacy=True)
        try:
            snapshot = cls(
                value["version"],
                value["namespace"],
                value["model_id"],
                value["generation"],
                KVLayout.from_manifest(value["layout"]),
                value["slot_map"],
            )
        except KeyError as error:
            raise ValueError("Incomplete versioned snapshot") from error
        if layout is not None:
            if not snapshot.layout.storage_compatible_with(layout):
                raise ValueError("Snapshot layout mismatch")
            snapshot = cls(
                snapshot.version, snapshot.namespace, snapshot.model_id, snapshot.generation, layout, snapshot.slot_map
            )
        if any(item is not None for item in (namespace, model_id, generation)):
            snapshot.verify_identity(namespace, model_id, generation)
        return snapshot


class DenseSlotDirectory:
    """CPU directory. Device copies and completion ordering are backend duties."""

    def __init__(self, snapshot, *, namespace, model_id, generation, num_blocks):
        if not isinstance(snapshot, StorageSnapshot):
            raise ValueError("directory requires a StorageSnapshot")
        snapshot.verify_identity(namespace, model_id, generation)
        _integer(num_blocks, "num_blocks", minimum=1)
        self.snapshot, self.num_blocks = snapshot, num_blocks
        self._rows, self._active, self.revision = {}, True, 0

    def fork(self):
        """Create an independent transaction candidate sharing immutable storage metadata."""
        candidate = object.__new__(type(self))
        candidate.snapshot, candidate.num_blocks = self.snapshot, self.num_blocks
        candidate._rows = dict(self._rows)
        candidate._active, candidate.revision = self._active, self.revision
        return candidate

    def copy(self):
        return self.fork()

    def _require_active(self):
        if not self._active:
            raise RuntimeError("Dense slot directory has been invalidated")

    def _destinations(self, blocks):
        blocks = tuple(blocks)
        for block in blocks:
            _integer(block, "destination physical block", maximum=self.num_blocks - 1)
        if len(set(blocks)) != len(blocks):
            raise ValueError("Duplicate destination blocks")
        return blocks

    def bind_blocks(self, layer_id, source_blocks, destination_blocks):
        self._require_active()
        planes = self.snapshot.layout.planes_for_layer(layer_id)
        sources, destinations = tuple(source_blocks), self._destinations(destination_blocks)
        if len(sources) != len(destinations):
            raise ValueError("Source and destination block counts differ")
        for source in sources:
            _integer(source, "source physical block")
        if len(set(sources)) != len(sources):
            raise ValueError("Duplicate source physical blocks")
        pending = []
        for source, destination in zip(sources, destinations):
            _integer(source, "source physical block")
            row = [INVALID_DENSE_SLOT, INVALID_DENSE_SLOT]
            for plane in planes:
                key = f"{layer_id}:{plane.plane}:{source}"
                if key not in self.snapshot.slot_map:
                    raise ValueError(f"Missing dense slot for {key}")
                row[plane.plane] = self.snapshot.slot_map[key]
            current = self._rows.get((layer_id, destination))
            if current is not None and current != tuple(row):
                raise ValueError("Release destination before rebinding a different source")
            pending.append((destination, tuple(row)))
        # Validate the whole plan before publishing any mapping.
        self._rows.update({(layer_id, destination): row for destination, row in pending})
        if pending:
            self.revision += 1
        return tuple(row for _, row in pending)

    def rows(self, layer_id, destination_blocks):
        self._require_active()
        self.snapshot.layout.planes_for_layer(layer_id)
        destinations = self._destinations(destination_blocks)
        try:
            return tuple(self._rows[(layer_id, block)] for block in destinations)
        except KeyError as error:
            raise ValueError("Destination block is unbound or released") from error

    def release(self, blocks):
        self._require_active()
        destinations = set(self._destinations(blocks))
        self._rows = {key: row for key, row in self._rows.items() if key[1] not in destinations}
        if destinations:
            self.revision += 1

    def invalidate(self):
        self._rows.clear()
        self._active = False
        self.revision += 1
