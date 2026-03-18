import torch
import torch.nn as nn
import torch.nn.functional as F

def concat_scrfd_logic(s8, s16, s32, b8, b16, b32, k8, k16, k32, fh, fw, strides=[8, 16, 32]):
    scores_list, bboxes_list, kps_list = [s8, s16, s32], [b8, b16, b32], [k8, k16, k32]
    all_results = []
    
    # 强制转为浮点和长整型
    fh, fw = fh.to(torch.int64), fw.to(torch.int64)

    for i, stride in enumerate(strides):
        s, b, k = scores_list[i], bboxes_list[i], kps_list[i]
        B, N, _ = s.shape
        
        # 计算当前 Stride 下的网格尺寸
        curr_h, curr_w = fh // stride, fw // stride
        num_grid_points = curr_h * curr_w
        
        num_anchors = torch.div(N, num_grid_points, rounding_mode='floor')
        
        # 1. 生成基础网格坐标 (1, num_grid_points, 2)
        ax_y = torch.arange(curr_h, device=s.device).to(s.dtype)
        ax_x = torch.arange(curr_w, device=s.device).to(s.dtype)
        yy, xx = torch.meshgrid(ax_y, ax_x, indexing='ij')
        grid = torch.stack([xx, yy], dim=-1).reshape(1, -1, 2)
        
        grid = grid.view(1, num_grid_points, 1, 2).expand(1, num_grid_points, num_anchors, 2).reshape(1, N, 2)
        
        grid_px = grid * stride
        
        # 3. 还原 BBox
        x1y1 = grid_px - b[:, :, :2] * stride
        x2y2 = grid_px + b[:, :, 2:] * stride
        res_bbox = torch.cat([x1y1, x2y2], dim=-1)
        
        # 4. 还原 KPS
        # k 是 (B, N, 10), 变为 (B, N, 5, 2) 加上 grid (1, N, 1, 2)
        res_kps = (k.reshape(B, N, 5, 2) + grid.unsqueeze(2)) * stride
        res_kps = res_kps.reshape(B, N, 10)
        
        # 5. 合并
        batch_id = torch.arange(B, device=s.device).to(s.dtype).view(-1, 1, 1).expand(B, N, 1)
        combined = torch.cat([res_bbox, s, res_kps, batch_id], dim=-1)
        all_results.append(combined.reshape(-1, 16))
        
    return torch.cat(all_results, dim=0)

class SCRFD_ConcatModule(nn.Module):
    def forward(self, s8, s16, s32, b8, b16, b32, k8, k16, k32, fh, fw):
        # 注意：这里 fh, fw 直接传 resize 后的原尺寸，函数内会自己除 stride
        return concat_scrfd_logic(s8, s16, s32, b8, b16, b32, k8, k16, k32, fh, fw)


# ==========================================================
# 2. 过滤与 NMS 模型相关函数 (Model B: NMS)
# ==========================================================
def iou_matrix(boxes):
    b1, b2 = boxes.unsqueeze(1), boxes.unsqueeze(0)
    inter_min = torch.max(b1[:, :, :2], b2[:, :, :2])
    inter_max = torch.min(b1[:, :, 2:], b2[:, :, 2:])
    inter_wh = torch.clamp(inter_max - inter_min, min=0)
    inter_area = inter_wh[:, :, 0] * inter_wh[:, :, 1]
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    union_area = area.unsqueeze(1) + area.unsqueeze(0) - inter_area
    return inter_area / (union_area + 1e-7)

def graph_lut(iou_mat, scores, batch, iou_threshold=0.45):
    N = iou_mat.size(0)
    batch_match = (batch.unsqueeze(1) == batch.unsqueeze(0))
    iou_match = iou_mat > iou_threshold
    combined_mask = batch_match & iou_match
    score_mask = scores.unsqueeze(0) > scores.unsqueeze(1)
    potential_targets = combined_mask & score_mask
    weighted_scores = torch.where(potential_targets, scores.unsqueeze(0), torch.tensor(-1.0, device=scores.device))
    initial_lut = torch.argmax(weighted_scores, dim=1)
    no_target = torch.all(~potential_targets, dim=1)
    return torch.where(no_target, torch.arange(N, device=scores.device), initial_lut)

def nms_logic(merged_out, scale, conf_threshold, iou_threshold, top_k):
    # 1. 基础过滤
    f_boxes, f_scores, f_kps, f_batch = merged_out[:, :4], merged_out[:, 4], merged_out[:, 5:15], merged_out[:, 15]
    mask = f_scores > conf_threshold
    f_boxes, f_scores, f_kps, f_batch = f_boxes[mask], f_scores[mask], f_kps[mask], f_batch[mask]

    # Dummy Object 避免空输入
    device = merged_out.device
    d_box, d_score, d_kps, d_batch = torch.zeros((1, 4), device=device), torch.tensor([-1.0], device=device), \
                                     torch.zeros((1, 10), device=device), torch.zeros((1,), device=device, dtype=f_batch.dtype)
    f_boxes, f_scores = torch.cat([f_boxes, d_box]), torch.cat([f_scores, d_score])
    f_kps, f_batch = torch.cat([f_kps, d_kps]), torch.cat([f_batch, d_batch])

    # TopK
    k = torch.clamp(torch.tensor(top_k, device=device), max=f_scores.shape[0])
    scores_topk, idx = torch.topk(f_scores, k, sorted=False)
    boxes, kps, batch = f_boxes[idx], f_kps[idx], f_batch[idx]

    # 2. NMS
    M = boxes.size(0)
    ioumat = iou_matrix(boxes)
    lut = graph_lut(ioumat, scores_topk, batch, iou_threshold)
    for _ in range(4): lut = lut[lut] # 路径压缩

    # 3. 加权合并
    indices = torch.arange(M, device=device)
    score_sums = torch.zeros(M, device=device)
    score_sums.scatter_add_(0, lut, scores_topk)
    
    w_boxes = torch.zeros_like(boxes)
    w_kps = torch.zeros_like(kps)
    for i in range(4): w_boxes[:, i].scatter_add_(0, lut, boxes[:, i] * scores_topk)
    for i in range(10): w_kps[:, i].scatter_add_(0, lut, kps[:, i] * scores_topk)
    
    final_mask = (score_sums > 0) & (lut == indices)
    safe_sums = torch.clamp(score_sums, min=1e-7).view(-1, 1)
    
    res_boxes = (w_boxes / safe_sums)[final_mask] * torch.cat([scale, scale])
    res_kps = (w_kps / safe_sums)[final_mask] * scale.repeat(5)
    
    return res_boxes, scores_topk[final_mask], res_kps, batch[final_mask].to(torch.int32)

class SCRFD_NMSModule(nn.Module):
    def forward(self, merged_out, scale, conf_thr, iou_thr, top_k):
        return nms_logic(merged_out, scale, conf_thr, iou_thr, top_k)


if __name__ == '__main__':
    # --- 导出模型 A: Concat ---
    concat_mod = SCRFD_ConcatModule().eval()
    batch = 1
    # 模拟 640x480 分辨率
    dummy_concat = (
        torch.randn(batch, 4800, 1), torch.randn(batch, 1200, 1), torch.randn(batch, 300, 1), # scores
        torch.randn(batch, 4800, 4), torch.randn(batch, 1200, 4), torch.randn(batch, 300, 4), # boxes
        torch.randn(batch, 4800, 10), torch.randn(batch, 1200, 10), torch.randn(batch, 300, 10), # kps
        torch.tensor(60*8, dtype=torch.int64), torch.tensor(80*8, dtype=torch.int64) # h8, w8
    )
    c_in_names = ['s8', 's16', 's32', 'b8', 'b16', 'b32', 'k8', 'k16', 'k32', 'fh', 'fw']
    c_dyn_axes = {'merged_out': {0: 'total_n'}}
    for name in c_in_names[:9]:
        # 提取层级标识 (8, 16, 32)
        suffix = ''.join(filter(str.isdigit, name)) 
        c_dyn_axes[name] = {
            0: 'batch', 
            1: f'n_anchors_{suffix}'  # 比如 s8 对应 n_anchors_8, s16 对应 n_anchors_16
        }

    torch.onnx.export(concat_mod, dummy_concat, "../model/scrfd_concat.onnx", opset_version=18,
                      input_names=c_in_names, output_names=['merged_out'], dynamic_axes=c_dyn_axes)
    print("Model A (Concat) exported.")

    # --- 导出模型 B: NMS ---
    nms_mod = SCRFD_NMSModule().eval()
    dummy_nms = (
        torch.randn(6300, 16), # merged_out
        torch.tensor([1.0, 1.0]), torch.tensor(0.25), torch.tensor(0.45), torch.tensor(1024, dtype=torch.int32)
    )
    n_in_names = ['merged_out', 'scale', 'conf_thr', 'iou_thr', 'top_k']
    n_out_names = ['boxes', 'scores', 'kps', 'batchs']
    n_dyn_axes = {
        'merged_out': {0: 'total_n'},
        'boxes': {0: 'num_dets'}, 'scores': {0: 'num_dets'}, 
        'kps': {0: 'num_dets'}, 'batchs': {0: 'num_dets'}
    }

    torch.onnx.export(nms_mod, dummy_nms, "../model/scrfd_nms.onnx", opset_version=18,
                      input_names=n_in_names, output_names=n_out_names, dynamic_axes=n_dyn_axes)
    print("Model B (NMS) exported.")
