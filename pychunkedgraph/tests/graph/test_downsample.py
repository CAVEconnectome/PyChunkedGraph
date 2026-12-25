"""Tests for pychunkedgraph.graph.ocdbt.downsample."""

from types import SimpleNamespace

import numpy as np
import pytest

from pychunkedgraph.graph.ocdbt import downsample as ds


def _make_meta(local_ocdbt_, voxel_bounds=None):
    """Minimal ChunkedGraphMeta stand-in with only the attributes downsample reads."""
    scales = local_ocdbt_["scales"]
    if voxel_bounds is None:
        # Full volume from scale 0.
        dom = scales[0].domain
        voxel_bounds = np.array(
            [
                [dom[0].inclusive_min, dom[0].exclusive_max],
                [dom[1].inclusive_min, dom[1].exclusive_max],
                [dom[2].inclusive_min, dom[2].exclusive_max],
            ],
            dtype=int,
        )
    return SimpleNamespace(
        ws_ocdbt_scales=scales,
        ws_ocdbt_resolutions=local_ocdbt_["resolutions"],
        voxel_bounds=voxel_bounds,
    )


class TestBlockGeometry:
    def test_num_output_mips(self, local_ocdbt):
        meta = _make_meta(local_ocdbt)
        assert ds.num_output_mips(meta) == 2

    def test_uniform_factor(self, local_ocdbt):
        meta = _make_meta(local_ocdbt)
        assert ds.uniform_factor(meta) == (2, 2, 1)

    def test_non_uniform_factor_asserts(self, local_ocdbt):
        meta = _make_meta(local_ocdbt)
        meta.ws_ocdbt_resolutions = [[4, 4, 40], [8, 8, 40], [8, 16, 40]]
        with pytest.raises(AssertionError):
            ds.uniform_factor(meta)

    def test_block_shape_covers_one_coarsest_chunk(self, local_ocdbt):
        # coarsest chunk = 32 mip-2 voxels per axis; factor^2 = (4,4,1).
        # Block = 32 * (4,4,1) = (128, 128, 32) base voxels.
        meta = _make_meta(local_ocdbt)
        assert tuple(ds.block_shape(meta).tolist()) == (128, 128, 32)

    def test_blocks_for_bbox_single(self, local_ocdbt):
        meta = _make_meta(local_ocdbt)
        # Tiny bbox entirely inside block (0,0,0).
        blocks = ds.blocks_for_bbox(meta, [10, 10, 5], [20, 20, 10])
        assert blocks == [(0, 0, 0)]

    def test_blocks_for_bbox_spans_block_boundary(self, local_ocdbt):
        meta = _make_meta(local_ocdbt)
        # Block shape = (128,128,32). Bbox from (120,0,0) to (200,50,10)
        # crosses the x-axis boundary at 128.
        blocks = ds.blocks_for_bbox(meta, [120, 0, 0], [200, 50, 10])
        assert blocks == sorted([(0, 0, 0), (1, 0, 0)])

    def test_block_base_bbox_roundtrip(self, local_ocdbt):
        meta = _make_meta(local_ocdbt)
        lo, hi = ds.block_base_bbox(meta, (0, 0, 0))
        assert tuple(lo.tolist()) == (0, 0, 0)
        assert tuple(hi.tolist()) == (128, 128, 32)

        lo, hi = ds.block_base_bbox(meta, (2, 1, 0))
        assert tuple(lo.tolist()) == (256, 128, 0)
        assert tuple(hi.tolist()) == (384, 256, 32)


class TestProcessBlockInMemory:
    def test_writes_to_every_non_base_scale(self, local_ocdbt):
        """Base region intersected by bbox propagates to mip 1 and mip 2."""
        scales = local_ocdbt["scales"]
        # Seed base with a constant label.
        data = np.full((32, 32, 32), 7, dtype=np.uint64)
        scales[0][0:32, 0:32, 0:32, :].write(data[..., np.newaxis]).result()

        meta = _make_meta(local_ocdbt)
        # Block (0,0,0) has shape (128,128,32); only its (0..32, 0..32, 0..32)
        # subregion has real data — the rest is zeros.
        ds.process_block(
            meta, (0, 0, 0), [(np.array([0, 0, 0]), np.array([32, 32, 32]))]
        )

        mip1 = scales[1][0:16, 0:16, 0:32, :].read().result()
        mip2 = scales[2][0:8, 0:8, 0:32, :].read().result()
        assert (mip1 == 7).all()
        assert (mip2 == 7).all()

    def test_region_outside_bbox_stays_zero(self, local_ocdbt):
        """Mip tiles whose base footprint misses the bbox are not written."""
        scales = local_ocdbt["scales"]
        # Seed base with 3 inside the edit bbox only.
        edit_data = np.full((16, 16, 16), 3, dtype=np.uint64)
        scales[0][0:16, 0:16, 0:16, :].write(edit_data[..., np.newaxis]).result()

        meta = _make_meta(local_ocdbt)
        ds.process_block(
            meta, (0, 0, 0), [(np.array([0, 0, 0]), np.array([16, 16, 16]))]
        )

        # Tile inside edit: written with label 3.
        mip1_inside = scales[1][0:8, 0:8, 0:16, :].read().result()
        assert (mip1_inside == 3).all()
        # Tile outside edit (far corner of block): still zero.
        mip1_outside = scales[1][12:16, 12:16, 16:32, :].read().result()
        assert (mip1_outside == 0).all()


@pytest.mark.parametrize(
    "size, budget, path",
    [
        ([16, 16, 16], {}, "_process_block_in_memory"),
        ([128, 128, 32], {"memory_budget_bytes": 1}, "_process_block_per_mip"),
    ],
)
def test_a_block_past_its_memory_budget_is_read_a_mip_at_a_time(
    local_ocdbt, monkeypatch, size, budget, path
):
    taken = []
    for name in ("_process_block_in_memory", "_process_block_per_mip"):
        monkeypatch.setattr(ds, name, lambda *_, name=name, **__: taken.append(name))
    box = np.zeros(3, dtype=int), np.array(size)
    ds.process_block(_make_meta(local_ocdbt), (0, 0, 0), [box], **budget)
    assert taken == [path]
