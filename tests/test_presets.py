from __future__ import annotations

from fastapi.testclient import TestClient

from firefly.server import create_app


def test_cluster_presets_are_runnable() -> None:
    client = TestClient(create_app())
    presets = client.get("/api/presets").json()
    assert len(presets) >= 4
    assert len({p["id"] for p in presets}) == len(presets)

    for preset in presets:
        topo = {
            k: preset[k]
            for k in ("world_size", "gpus_per_node", "gpu_sku", "intra_node_link", "inter_node_link")
        }
        resp = client.post("/api/collectives/run", json={**topo, "num_elements": 1024})
        assert resp.status_code == 200, preset["id"]
        assert resp.json()["passed_verification"] is True
