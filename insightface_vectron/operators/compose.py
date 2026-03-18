import onnx
from onnx import compose

import onnx
from onnx import compose, helper, numpy_helper

def merge_scrfd_pipeline(path_res, path_det, path_cat, path_nms, output_path):
    m1 = onnx.load(path_res)
    m2 = onnx.load(path_det)
    m3 = onnx.load(path_cat)
    m4 = onnx.load(path_nms)

    m1 = compose.add_prefix(m1, prefix="res_")
    m2 = compose.add_prefix(m2, prefix="det_")
    m3 = compose.add_prefix(m3, prefix="cat_")
    m4 = compose.add_prefix(m4, prefix="nms_")

    res_out_imgf = m1.graph.output[0].name
    res_out_scale = m1.graph.output[1].name
    det_in = m2.graph.input[0].name
    det_outs = [o.name for o in m2.graph.output]
    cat_ins = [i.name for i in m3.graph.input if "fh" not in i.name and "fw" not in i.name]
    
    fh_name = next(i.name for i in m3.graph.input if "fh" in i.name)
    fw_name = next(i.name for i in m3.graph.input if "fw" in i.name)

    # 1. 正常合并
    combined = compose.merge_models(m1, m2, io_map=[(res_out_imgf, det_in)])
    combined = compose.merge_models(combined, m3, io_map=list(zip(det_outs, cat_ins)))
    final_model = compose.merge_models(combined, m4, io_map=[
        (m3.graph.output[0].name, next(i.name for i in m4.graph.input if "merged" in i.name)),
        (res_out_scale, next(i.name for i in m4.graph.input if "scale" in i.name))
    ])

    graph = final_model.graph
    
    # --- 2. 手术节点：直接透传 Resize 后的 H 和 W ---
    c_h_idx = numpy_helper.from_array(np.array([2], dtype=np.int64), name="c_h_idx")
    c_w_idx = numpy_helper.from_array(np.array([3], dtype=np.int64), name="c_w_idx")
    c_rank1 = numpy_helper.from_array(np.array([1], dtype=np.int64), name="c_rank1")
    c_axes_0 = numpy_helper.from_array(np.array([0], dtype=np.int64), name="c_axes_0") # 用于 Squeeze
    graph.initializer.extend([c_h_idx, c_w_idx, c_rank1, c_axes_0])

    # 提取 Shape
    n_shape = helper.make_node("Shape", [res_out_imgf], ["img_shape"])
    
    # H 处理：不再 Div 8，直接 Reshape 成 Rank 1
    n_get_h = helper.make_node("Gather", ["img_shape", "c_h_idx"], ["h_raw"])
    n_res_h = helper.make_node("Squeeze", ["h_raw", "c_axes_0"], [fh_name])
    
    # W 处理：不再 Div 8，直接 Reshape 成 Rank 1
    n_get_w = helper.make_node("Gather", ["img_shape", "c_w_idx"], ["w_raw"])
    n_res_w = helper.make_node("Squeeze", ["w_raw", "c_axes_0"], [fw_name])

    # 3. 动态插入
    insertion_idx = 0
    for i, node in enumerate(graph.node):
        if res_out_imgf in node.output:
            insertion_idx = i + 1
            break
    
    nodes_to_add = [n_shape, n_get_h, n_res_h, n_get_w, n_res_w]
    for i, node in enumerate(nodes_to_add):
        graph.node.insert(insertion_idx + i, node)

    # 4. 清理输入和版本控制
    new_inputs = [i for i in graph.input if i.name not in [fh_name, fw_name]]
    del graph.input[:]
    graph.input.extend(new_inputs)

    final_model.ir_version = 8
    del final_model.opset_import[:]
    final_model.opset_import.add().version = 18

    try:
        final_model = shape_inference.infer_shapes(final_model)
        onnx.checker.check_model(final_model)
        print("✅ 维度透传手术成功！")
    except Exception as e:
        print(f"⚠️ 校验信息: {e}")

    onnx.save(final_model, output_path)
    print(f"最终输入: {[i.name for i in final_model.graph.input]}")
    
import onnx
from onnx import helper, numpy_helper, shape_inference
import numpy as np

def upgrade_unsqueeze_to_v13(model_path, save_path, target_ir=8, target_opset=18):
    """
    1. 将 IR Version 从 6 提升到 8 (解决版本不匹配)
    2. 将 Opset 从 11 提升到 target_opset (解决算子集合不匹配)
    3. 重构 Unsqueeze 算子，将 axes 属性转为第二个输入 (解决算子定义不匹配)
    """
    model = onnx.load(model_path)
    
    # --- 1. 对齐 IR 版本 ---
    model.ir_version = target_ir
    
    # --- 2. 对齐 Opset 版本 ---
    # 必须先清空，否则 merge_models 会报域冲突
    del model.opset_import[:]
    opset = model.opset_import.add()
    opset.domain = '' # 默认 ai.onnx 域
    opset.version = target_opset
    
    nodes = model.graph.node
    new_nodes = []
    initializer = model.graph.initializer
    
    # 用于追踪生成的常量名，防止冲突
    const_idx = 0

    # --- 3. 遍历并重构节点 ---
    for node in nodes:
        if node.op_type == "Unsqueeze":
            # 查找旧版的 axes 属性
            axes = None
            new_attributes = []
            for attr in node.attribute:
                if attr.name == "axes":
                    axes = list(attr.ints)
                else:
                    new_attributes.append(attr)
            
            # 如果是旧版 Unsqueeze (带 axes 属性)
            if axes is not None:
                # 创建 axes 常量输入
                axes_name = f"{node.name}_axes_{const_idx}"
                const_idx += 1
                axes_tensor = numpy_helper.from_array(
                    np.array(axes, dtype=np.int64), 
                    name=axes_name
                )
                initializer.append(axes_tensor)
                
                # 构造符合 Opset 13+ 规范的新节点
                new_node = helper.make_node(
                    "Unsqueeze",
                    inputs=[node.input[0], axes_name], # 两个输入：数据 + 轴
                    outputs=node.output,
                    name=node.name
                )
                # 保留除 axes 以外的其他属性（如果有的话）
                new_node.attribute.extend(new_attributes)
                new_nodes.append(new_node)
                continue
        
        # 非 Unsqueeze 节点或已是新版节点，直接保留
        new_nodes.append(node)
    
    # 替换原图节点
    del model.graph.node[:]
    model.graph.node.extend(new_nodes)
    
    # --- 4. 关键：形状推导 ---
    # 算子结构变化后，必须重新推导，否则后续 merge 时 io_map 可能找不到 shape 信息
    try:
        model = shape_inference.infer_shapes(model)
    except Exception as e:
        print(f"⚠️ 形状推导警告 (非致命): {e}")

    # --- 5. 校验并保存 ---
    try:
        onnx.checker.check_model(model)
        print(f"✅ 成功将模型升级至 IR {target_ir} / Opset {target_opset}")
    except Exception as e:
        print(f"❌ 校验失败: {e}")
        # 如果报错 Unsqueeze 相关的，说明可能还有 Squeeze 也要改
    
    onnx.save(model, save_path)
    return model

# --- 使用示例 ---
# 建议先看一眼你 resize.onnx 的版本，通常是 IR 8 / Opset 18
upgrade_unsqueeze_to_v13(
    '../model/scrfd_500m_bnkps.onnx', 
    './scrfd_v18_fixed.onnx', 
    target_ir=8, 
    target_opset=18
)


# 执行合并
merge_scrfd_pipeline(
    '../model/scrfd_resize.onnx', 
    './scrfd_v18_fixed.onnx', 
    '../model/scrfd_concat.onnx', 
    '../model/scrfd_nms.onnx', 
    '../model/scrfd_500m_one.onnx'
)
