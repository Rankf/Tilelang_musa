import json
import pytest
from tilesight.tilelang import evidence as e
from tilesight.tilelang.mcu import Kernel, Observation, Counters

K = Kernel("test", (1, 1, 1), (128, 1, 1), "a"*64)
O = Observation(K, Counters(10, 20, 8, 1, 0, 55., 0, 0))


def test_read_pair(tmp_path):
    root = tmp_path / "kernels/kernel_aa"
    root.mkdir(parents=True)
    def put(name, value):
        (root / name).write_text(json.dumps(value))
    axes = {p + "_axes": {q + "." + axis: size for axis, size in zip("xyz", sizes)}
            for p, q, sizes in [("thread", "threadIdx", K.block), ("block", "blockIdx", K.grid)]}
    put("baseline_manifest.json", dict(kernel_id=root.name, primfunc_sha256="b", launch_context=axes,
                                       kernel_source_sha256=K.source_sha256))
    slots = [dict(slot=i, boundary=b) for i, b in enumerate(("begin", "end"))]
    put("instrumentation_plan.json", dict(baseline_primfunc_sha256="b", plan_sha256="p",
                                           slot_layout=slots, launch_context=axes))
    put("compiler_lineage.json", dict(baseline_primfunc_sha256="b", plan_sha256="p"))
    rows = [dict(**slot, kernel_id=root.name, valid=True, schema="online-tile-trace-v1", plan_sha256="p",
                 block=[0, 0, 0], lowered_instance_index=None, launch_index=0, generation=1, device_id=0,
                 stream_id=0, process_id=1, op_id="x", source_kind="gemm", tileop=dict(op_id="x", kind="gemm"),
                 clock_cycles=100+i*5, interval_cycles=5, interval_semantics="lane0_issue_boundary_envelope")
            for i, slot in enumerate(slots)]
    pair, = e._pairs(root, rows)
    assert pair["issue_cycles"] == 5
    groups = e.summarize_tiles([pair, dict(pair, issue_cycles=7), dict(pair, launch_index=1)])
    assert len(groups) == 2 and groups[0]["blocks"][0]["mean_cycles"] == 6
    assert groups[1]["intervals"] == 1
    for bad in [rows[:1], rows+rows, [rows[0], dict(rows[1], interval_cycles=4)],
                [rows[0], dict(rows[1], plan_sha256="xyz")], [rows[0], dict(rows[1], launch_index=1)]]:
        with pytest.raises(ValueError):
            list(e._pairs(root, bad))


def test_link():
    op = dict(kind="gemm", loop_context=[], condition_context=[], reads=[dict(buffer="a", shape=["4"])],
              writes=[dict(buffer="b", shape=["8"])])
    event = dict(tileop=op, source_sha256=K.source_sha256, grid=K.grid, block_dims=K.block,
                 op_id="x", plan_sha256="p")
    item = dict(op="g", kind="gemm", inputs=["a"], output="b")
    payload = dict(program=dict(tensors={}, buffers=dict(a=dict(shape=[4]), b=dict(shape=[8])), items=[item]),
                   ops=[dict(path="main/g", latency_s=2e-7)])
    assert e._match(event, payload, K, None)["association"] == "same_build"
    event["source_sha256"] = "b"*64
    assert e._match(event, payload, K, None)["association"] == "source_mismatch"
    review = dict(model_sha256=K.source_sha256, capture_sha256="b"*64, plan_sha256="p", paths={"x": "main/g"})
    assert e._match(event, payload, K, review)["association"] == "reviewed_cross_build"
    assert "path" not in e._match(event, payload, K, dict(review, paths={}))
    payload["ops"] *= 2
    assert "path" not in e._match(event, payload, K, review)


def test_timing():
    report = dict(kernel=e.asdict(K), static_us=15, mcu=dict(step="C0", joint_us=10), diagnoses=[])
    receipt = dict(kernel=e.asdict(K), us=10, status="ok", meta=dict(timing="mupti", dropped_records=0,
                   drop_counter_proven_live=True, all_iterations_attributed=True))
    e.compare_time(report, receipt)
    assert report["comparison"]["ape_pct"] == dict(static=50, C0=0)
    for bad in [dict(receipt, us=0), dict(receipt, kernel={}),
                dict(receipt, meta=dict(receipt["meta"], dropped_records=1))]:
        with pytest.raises(ValueError):
            e.compare_time(report, bad)


def test_modes(monkeypatch):
    from types import SimpleNamespace
    profile = SimpleNamespace(predicted_s=1e-6, payload=lambda: dict(ops=[], diagnoses=[]))
    monkeypatch.setattr(e.mcu_joint, "kernel_identity", lambda p: K)
    monkeypatch.setattr(e.mcu_joint, "predict_us", lambda *args, **kwargs: 3.)
    assert e.build_report(profile)["mode"] == "model"
    assert e.build_report(observations=[O])["mode"] == "capture"
    assert e.build_report(profile, observations=[O])["mcu"]["joint_us"] == 3
    sustained = e.build_report(profile, observations=[O], step="J-D-sustained")
    assert sustained["mcu"]["step"] == "J-D-sustained"
    with pytest.raises(ValueError):
        e.build_report(profile, step="J-D-sustained")
    with pytest.raises(ValueError):
        e.build_report(profile, observations=[O, O])
    with pytest.raises(ValueError):
        e.build_report()
