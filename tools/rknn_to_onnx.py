#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
把 RKNN 导出的非标准 YOLO11 检测 ONNX 重建成 ultralytics 可直接加载的标准 ONNX。

源模型 9 个输出（3 尺度 × {box DFL 分布, cls, 冗余 conf}）被重建成单输出
`[1, 4+nc, anchors]`，其中 anchors = sum(H*W)，按 stride 升序(8->16->32)拼接，
与 ultralytics Detect.forward 的输出布局一致。

后处理(DFL 解码 + dist2bbox + xywh + 乘 stride)以 ONNX 节点形式拼进原图，
所有节点/常量均兼容源模型的 opset(此处 12)。reg_max/nc/stride 全部从源模型
输出形状自动推断，不硬编码。

用法:
    python rknn_to_onnx.py --input 源.onnx --output 标准.onnx [--names a,b,c]
"""
import argparse
import sys

import numpy as np
import onnx
from onnx import numpy_helper, helper


# ---------------------------------------------------------------------------
# 输出分类：从 graph.output 名字/形状推断 box/cls/conf 并分组
# ---------------------------------------------------------------------------
def _tensor_shape(vi):
    dims = vi.type.tensor_type.shape.dim
    return [d.dim_value for d in dims]


def classify_outputs(model):
    """返回 [(stride, box_name, cls_name, sc), ...] 按 stride 升序。

    box: 名字为纯数字(如 462)且通道 %4==0 且 >4；reg_max = ch//4。
    cls: 名字含 'ReduceSum'。conf: 通道==1 的冗余输出，直接丢弃。
    stride = input_H / sc。
    """
    g = model.graph
    assert len(g.input) == 1, "源模型应只有 1 个输入 images"
    in_h = _tensor_shape(g.input[0])[2]

    box_out, cls_out = {}, {}
    for o in g.output:
        name = o.name
        ch = _tensor_shape(o)[1]
        if "ReduceSum" in name:
            cls_out[name] = ch
        elif ch % 4 == 0 and ch > 4:
            box_out[name] = ch
        # ch == 1 的 conf 输出直接忽略

    # box 与 cls 一一按空间尺寸配对，并确定 stride
    def sc_of(name):
        return _tensor_shape(next(o for o in g.output if o.name == name))[2]

    pairs = {}
    for bname, bch in box_out.items():
        sc = sc_of(bname)
        for cname, cch in cls_out.items():
            if sc_of(cname) == sc:
                pairs[bname] = (cname, cch, sc)
                break
        else:
            raise ValueError(f"找不到与 box 输出 {bname} 配对的 cls 输出")

    items = []
    for bname, (cname, cch, sc) in pairs.items():
        stride = in_h // sc
        assert stride * sc == in_h, f"stride 无法整除: {in_h}/{sc}"
        items.append((stride, bname, cname, sc, cch))

    items.sort(key=lambda t: t[0])
    reg_max = box_out[items[0][1]] // 4
    assert all(box_out[b] // 4 == reg_max for _, b, _, _, _ in items), "各尺度 reg_max 不一致"
    nc = items[0][4]
    assert all(c == nc for *_, c in items), "各尺度 cls 通道数不一致"
    return items, reg_max, nc, in_h


# ---------------------------------------------------------------------------
# 单尺度后处理子图
# ---------------------------------------------------------------------------
def build_scale_nodes(box_name, cls_name, sc, reg_max, nc, stride, prefix):
    """返回 (nodes, initializers) 以及本尺度展平后的输出名 [1,4+nc,sc*sc]."""
    p = prefix
    nodes, inits = [], []

    def const(name, arr):
        inits.append(numpy_helper.from_array(np.asarray(arr, dtype=np.float32), name))
        return name

    def const_i64(name, arr):
        inits.append(numpy_helper.from_array(np.asarray(arr, dtype=np.int64), name))
        return name

    # DFL 解码: box[1,64,sc,sc] -> dist[1,4,sc,sc] (l,t,r,b，单位=格子)
    proj = const(f"{p}_proj_{sc}", np.arange(reg_max, dtype=np.float32).reshape(1, 1, reg_max, 1, 1))
    dfl_shape = const_i64(f"{p}_dfl_shape_{sc}", [1, 4, reg_max, sc, sc])
    r1 = f"{p}_dfl_reshape_{sc}"
    nodes.append(helper.make_node("Reshape", [box_name, dfl_shape], [r1]))
    s1 = f"{p}_dfl_softmax_{sc}"
    nodes.append(helper.make_node("Softmax", [r1], [s1], axis=2))
    m1 = f"{p}_dfl_mul_{sc}"
    nodes.append(helper.make_node("Mul", [s1, proj], [m1]))
    dist = f"{p}_dist_{sc}"
    nodes.append(helper.make_node("ReduceSum", [m1], [dist], axes=[2], keepdims=0))

    # 拆分 l,t,r,b
    lt = f"{p}_l_{sc}"
    tt = f"{p}_t_{sc}"
    rt = f"{p}_r_{sc}"
    bt = f"{p}_b_{sc}"
    nodes.append(helper.make_node("Split", [dist], [lt, tt, rt, bt], axis=1))

    # anchor 网格中心 (单位格子): cx = w+0.5, cy = h+0.5
    cx = const(f"{p}_cx_{sc}", np.broadcast_to(
        (np.arange(sc, dtype=np.float32) + 0.5)[None, None, None, :], (1, 1, sc, sc)))
    cy = const(f"{p}_cy_{sc}", np.broadcast_to(
        (np.arange(sc, dtype=np.float32) + 0.5)[None, None, :, None], (1, 1, sc, sc)))
    half = const(f"{p}_half_{sc}", [2.0])

    # dist2bbox
    x1 = f"{p}_x1_{sc}"
    y1 = f"{p}_y1_{sc}"
    x2 = f"{p}_x2_{sc}"
    y2 = f"{p}_y2_{sc}"
    nodes.append(helper.make_node("Sub", [cx, lt], [x1]))
    nodes.append(helper.make_node("Sub", [cy, tt], [y1]))
    nodes.append(helper.make_node("Add", [cx, rt], [x2]))
    nodes.append(helper.make_node("Add", [cy, bt], [y2]))

    # 转 xywh 并乘 stride
    cx0 = f"{p}_cx0_{sc}"
    cy0 = f"{p}_cy0_{sc}"
    w0 = f"{p}_w0_{sc}"
    h0 = f"{p}_h0_{sc}"
    xsum = f"{p}_xsum_{sc}"
    ysum = f"{p}_ysum_{sc}"
    nodes.append(helper.make_node("Add", [x1, x2], [xsum]))
    nodes.append(helper.make_node("Add", [y1, y2], [ysum]))
    nodes.append(helper.make_node("Div", [xsum, half], [cx0]))
    nodes.append(helper.make_node("Div", [ysum, half], [cy0]))
    nodes.append(helper.make_node("Sub", [x2, x1], [w0]))
    nodes.append(helper.make_node("Sub", [y2, y1], [h0]))
    stride_c = const(f"{p}_stride_{sc}", [float(stride)])
    for name in (cx0, cy0, w0, h0):
        nodes.append(helper.make_node("Mul", [name, stride_c], [f"{name}s"]))

    # concat xywh + cls -> [1,4+nc,sc,sc] -> [1,4+nc,sc*sc]
    xywh = f"{p}_xywh_{sc}"
    nodes.append(helper.make_node("Concat",
                                  [f"{cx0}s", f"{cy0}s", f"{w0}s", f"{h0}s"], [xywh], axis=1))
    cat = f"{p}_cat_{sc}"
    nodes.append(helper.make_node("Concat", [xywh, cls_name], [cat], axis=1))
    out_shape = const_i64(f"{p}_out_shape_{sc}", [1, 4 + nc, sc * sc])
    out = f"{p}_out_{sc}"
    nodes.append(helper.make_node("Reshape", [cat, out_shape], [out]))
    return nodes, inits, out


def build_model(model, items, reg_max, nc):
    """把源模型 9 输出改为中间值，追加后处理节点，输出单张量 [1,4+nc,anchors]."""
    g = model.graph
    nodes = list(g.node)
    inits = list(g.initializer)
    prefix = "rknn_post"
    scale_outs = []
    for stride, bname, cname, sc, _cch in items:
        ns, ins, out = build_scale_nodes(bname, cname, sc, reg_max, nc, stride, prefix)
        nodes.extend(ns)
        inits.extend(ins)
        scale_outs.append(out)

    final = "output0"
    nodes.append(helper.make_node("Concat", scale_outs, [final], axis=2))
    anchors = sum(sc * sc for *_, sc, _ in items)
    out_vi = helper.make_tensor_value_info(final, onnx.TensorProto.FLOAT, [1, 4 + nc, anchors])

    new_graph = helper.make_graph(
        nodes,
        g.name,
        list(g.input),
        [out_vi],
        initializer=inits,
    )
    new_model = helper.make_model(
        new_graph,
        opset_imports=list(model.opset_import),
        producer_name="rknn_to_onnx",
    )
    new_model.ir_version = model.ir_version
    return new_model, anchors


def write_metadata(model, names, imgsz, nc, stride):
    """写 ultralytics 读取所需 metadata_props。"""
    props = {
        "task": "detect",
        "names": str({i: n for i, n in enumerate(names)}),
        "imgsz": str(list(imgsz)),
        "nc": str(nc),
        "stride": str(stride),
    }
    existing = {mp.key for mp in model.metadata_props}
    for k, v in props.items():
        if k in existing:
            continue
        mp = model.metadata_props.add()
        mp.key, mp.value = k, v


# ---------------------------------------------------------------------------
# 自验证
# ---------------------------------------------------------------------------
def verify(model_path, image_path, nc=None, anchors=None):
    import onnxruntime as ort

    img = _load_image(image_path)
    sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out = sess.run(None, {in_name: img})[0]

    assert out.ndim == 3, f"输出应为 [1,4+nc,anchors], 实际 {out.shape}"
    out_nc = out.shape[1] - 4
    assert out_nc >= 1, f"输出通道异常: {out.shape}"
    if nc is not None:
        assert out_nc == nc, f"输出 nc={out_nc} 与预期 {nc} 不一致"
    if anchors is not None:
        assert out.shape[2] == anchors, f"输出 anchors={out.shape[2]} 与预期 {anchors} 不一致"
    assert np.isfinite(out).all(), "输出含 NaN/inf"

    boxes = out[0, :4, :]            # xywh 像素
    cls_scores = out[0, 4:, :]       # out_nc 个类分数
    scores = cls_scores.max(axis=0)
    cls_ids = cls_scores.argmax(axis=0)
    order = np.argsort(-scores)

    print(f"输出形状: {out.shape}, dtype={out.dtype}, 数值有限={np.isfinite(out).all()}")
    print("Top 检测框 (xywh 像素 | score | cls):")
    shown = 0
    for i in order:
        if scores[i] < 0.25:
            break
        x, y, w, h = boxes[:, i]
        print(f"  #{i:5d} cls={int(cls_ids[i])} score={scores[i]:.3f} "
              f"x={x:.1f} y={y:.1f} w={w:.1f} h={h:.1f}")
        shown += 1
        if shown >= 10:
            break
    if shown == 0:
        print("  (无 score>0.25 的框) 前 3 个原始框:")
        for i in order[:3]:
            x, y, w, h = boxes[:, i]
            print(f"  #{i:5d} cls={int(cls_ids[i])} score={scores[i]:.3f} "
                  f"x={x:.1f} y={y:.1f} w={w:.1f} h={h:.1f}")
    return out


def _load_image(path, size=320):
    import cv2

    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"读不到测试图: {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_LINEAR)
    x = img.astype(np.float32) / 255.0
    return x.transpose(2, 0, 1)[None]


def main():
    ap = argparse.ArgumentParser(description="RKNN 非标准 YOLO11 ONNX -> 标准检测 ONNX")
    ap.add_argument("--input", required=True, help="源 RKNN 导出的 ONNX 路径")
    ap.add_argument("--output", required=True, help="输出标准 ONNX 路径")
    ap.add_argument("--names", default=None,
                    help="逗号分隔类别名，默认 class0,class1,...(按 nc 自动生成)")
    ap.add_argument("--image", default=None, help="自验证测试图，默认使用脚本目录上层 lg.png")
    args = ap.parse_args()

    model = onnx.load(args.input)
    items, reg_max, nc, in_h = classify_outputs(model)
    # items: [(stride, box_name, cls_name, sc, nc), ...] 按 stride 升序
    # reg_max： DFL 分布通道数 / 4
    # nc:类别
    # in_h: 输入图像高宽，默认 320 
    assert len(items) >= 1, "至少需要一个检测尺度"
    assert nc > 0 and reg_max > 0

    names = args.names.split(",") if args.names else [f"class{i}" for i in range(nc)]
    assert len(names) == nc, f"--names 给了 {len(names)} 个类，但模型 nc={nc}"

    new_model, anchors = build_model(model, items, reg_max, nc)
    # new_model : onnx.ModelProto, 重建后的标准 ONNX 
    # anchors : int, 所有尺度的 anchor 数量总和 = sum(sc*sc for sc in items)
    write_metadata(new_model, names, (in_h, in_h), nc, max(s for s, *_ in items))

    # 尽量补全 value_info（失败不影响可用性，ORT 可自行推断）
    try:
        new_model = onnx.shape_inference.infer_shapes(new_model)
    except Exception as e:  # noqa: BLE001
        print(f"[warn] shape inference 失败(忽略): {e}")

    try:
        onnx.checker.check_model(new_model, full_check=False)
    except Exception as e:  # noqa: BLE001
        print(f"[warn] checker 警告(忽略): {e}")

    onnx.save(new_model, args.output)
    print(f"[ok] 已生成: {args.output}")
    print(f"[info] 推断: reg_max={reg_max}, nc={nc}, stride={[s for s,*_ in items]}, "
          f"anchors={anchors}, 输入 H={in_h}")

    image = args.image or __import__("os").path.join(
        __import__("os").path.dirname(__file__), "..", "lg.png")
    verify(args.output, image, nc=nc, anchors=anchors)


if __name__ == "__main__":
    main()
