import torch
import torch.nn as nn
import torch.nn.functional as F

class FaceAligner(nn.Module):
    def __init__(self, target_size=(112, 112)):
        super().__init__()
        self.target_size = target_size
        
        static_pts = torch.tensor([
            [38.2946, 51.6963], # 左眼
            [73.5318, 51.5014], # 右眼
            [56.0252, 71.7366], # 鼻子
            [41.5493, 92.3655], # 左嘴角
            [70.7299, 92.2041]  # 右嘴角
        ], dtype=torch.float32)
        self.register_buffer('dst_pts', static_pts) 

        # 2. 预生成网格
        yy, xx = torch.meshgrid(
            torch.linspace(-1, 1, target_size[0]),
            torch.linspace(-1, 1, target_size[1]),
            indexing='ij'
        )
        grid_dst = torch.stack([xx.reshape(-1), yy.reshape(-1), torch.ones_like(xx.reshape(-1))], dim=0)
        self.register_buffer('grid_dst', grid_dst)

    def inverse_3x3(self, m):
        # (手动求逆逻辑保持不变)
        a11, a12, a13 = m[:, 0, 0], m[:, 0, 1], m[:, 0, 2]
        a21, a22, a23 = m[:, 1, 0], m[:, 1, 1], m[:, 1, 2]
        a31, a32, a33 = m[:, 2, 0], m[:, 2, 1], m[:, 2, 2]
        det = a11 * (a22 * a33 - a23 * a32) - a12 * (a21 * a33 - a23 * a31) + a13 * (a21 * a32 - a22 * a31)
        inv_det = 1.0 / (det + 1e-9)
        res = torch.empty_like(m)
        res[:, 0, 0], res[:, 0, 1], res[:, 0, 2] = (a22 * a33 - a23 * a32) * inv_det, (a13 * a32 - a12 * a33) * inv_det, (a12 * a23 - a13 * a22) * inv_det
        res[:, 1, 0], res[:, 1, 1], res[:, 1, 2] = (a23 * a31 - a21 * a33) * inv_det, (a11 * a33 - a13 * a31) * inv_det, (a13 * a21 - a11 * a23) * inv_det
        res[:, 2, 0], res[:, 2, 1], res[:, 2, 2] = (a21 * a32 - a22 * a31) * inv_det, (a12 * a31 - a11 * a32) * inv_det, (a11 * a22 - a12 * a21) * inv_det
        return res

    def forward(self, img_hwc, kps):
        img = img_hwc.permute(2, 0, 1).unsqueeze(0).to(torch.float32)
        N = kps.shape[0]
        H, W = img.shape[2], img.shape[3]

        # 坐标归一化
        src_pts = kps.view(N, 5, 2)
        src_norm = src_pts.clone()
        src_norm[..., 0] = (src_norm[..., 0] * 2.0 / (W - 1.0)) - 1.0
        src_norm[..., 1] = (src_norm[..., 1] * 2.0 / (H - 1.0)) - 1.0

        dst_norm = self.dst_pts.unsqueeze(0).expand(N, -1, -1).clone()
        dst_norm[..., 0] = (dst_norm[..., 0] * 2.0 / 111.0) - 1.0
        dst_norm[..., 1] = (dst_norm[..., 1] * 2.0 / 111.0) - 1.0

        # 求解 M
        X = torch.cat([dst_norm, torch.ones((N, 5, 1), device=kps.device)], dim=-1)
        XtX_inv = self.inverse_3x3(torch.bmm(X.transpose(1, 2), X))
        M = torch.bmm(XtX_inv, torch.bmm(X.transpose(1, 2), src_norm)).transpose(1, 2)

        # 采样
        grid_src = torch.matmul(M, self.grid_dst).permute(0, 2, 1).reshape(N, 112, 112, 2)
        faces = F.grid_sample(img.expand(N, -1, -1, -1), grid_src, align_corners=False)

        faces = faces / 255.0
        return faces

class BoxAligner(nn.Module):
    def __init__(self, target_size=192, padding_ratio=0.1):
        super().__init__()
        if isinstance(target_size, int):
            target_size = (target_size, target_size)
        
        self.target_size = target_size
        self.padding_ratio = padding_ratio
        
        # 1. 预生成目标空间的归一化网格 [-1, 1]
        yy, xx = torch.meshgrid(
            torch.linspace(-1, 1, self.target_size[0]),
            torch.linspace(-1, 1, self.target_size[1]),
            indexing='ij'
        )
        
        # 构造齐次坐标形式 [x, y, 1]
        grid_dst = torch.stack([
            xx.reshape(-1), 
            yy.reshape(-1), 
            torch.ones_like(xx.reshape(-1))
        ], dim=0)
        self.register_buffer('grid_dst', grid_dst)

    def forward(self, img_hwc, boxes):
        # 输入适配：HWC uint8 -> CHW float32
        img = img_hwc.permute(2, 0, 1).unsqueeze(0).to(torch.float32)
        N = boxes.shape[0]
        H_orig, W_orig = img.shape[2], img.shape[3]

        # 1. 计算 Box 的中心和裁剪边长
        x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        cx = (x1 + x2) * 0.5
        cy = (y1 + y2) * 0.5
        
        bw = x2 - x1
        bh = y2 - y1
        b_max = torch.max(bw, bh)
        # 这里的 crop_size 决定了视野范围
        crop_size = b_max * (1 + self.padding_ratio * 2)

        s_x = crop_size / (W_orig - 1.0)
        s_y = crop_size / (H_orig - 1.0)
        
        # 中心点映射：将原图坐标 [0, W-1] 映射到 [-1, 1]
        t_x = (cx * 2.0 / (W_orig - 1.0)) - 1.0
        t_y = (cy * 2.0 / (H_orig - 1.0)) - 1.0

        zeros = torch.zeros(N, device=boxes.device, dtype=torch.float32)
        row1 = torch.stack([s_x, zeros, t_x], dim=1)
        row2 = torch.stack([zeros, s_y, t_y], dim=1)
        M = torch.stack([row1, row2], dim=1)

        # 3. 映射网格并采样
        grid_src = torch.matmul(M, self.grid_dst).permute(0, 2, 1)
        grid_src = grid_src.reshape(N, self.target_size[0], self.target_size[1], 2)

        faces = F.grid_sample(
            img.expand(N, -1, -1, -1), 
            grid_src, 
            align_corners=False, 
            padding_mode='zeros'
        )

        return faces

class LandmarkInverser(nn.Module):
    def __init__(self, padding_ratio=0.1):
        super().__init__()
        self.padding_ratio = padding_ratio

    def forward(self, pts_norm, boxes):
        """
        pts_norm: (N, 106, 2) 范围 [-1, 1]
        boxes: (N, 4) [x1, y1, x2, y2]
        """
        # 1. 计算中心点和 Crop Size
        x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        cx = (x1 + x2) * 0.5
        cy = (y1 + y2) * 0.5
        
        bw = x2 - x1
        bh = y2 - y1
        # 这里的逻辑必须与 BoxAligner 完全一致
        b_max = torch.max(bw, bh)
        crop_size = b_max * (1 + self.padding_ratio * 2)

        # 2. 逆变换公式: 
        # 原图标注点 = 归一化点 * (裁剪半径) + 中心点
        # pts_norm 是 (N, 106, 2), crop_size 是 (N,)
        # 需要将 crop_size 扩展维度以支持广播
        half_crop = (crop_size * 0.5).view(-1, 1, 1)
        center = torch.stack([cx, cy], dim=-1).view(-1, 1, 2)

        # 执行变换
        pts_orig = pts_norm * half_crop + center
        
        return pts_orig
    
if __name__ == '__main__':
    model = FaceAligner().eval()
    # 注意：dummy_img 形状改为 (H, W, 3)
    dummy_img = torch.randint(0, 255, (640, 640, 3), dtype=torch.uint8)
    dummy_kps = torch.randn(1, 10)

    torch.onnx.export(
        model, (dummy_img, dummy_kps), "../model/face_aligner.onnx",
        opset_version=18,
        dynamo=False,
        input_names=["img", "kps"],
        output_names=["norm_faces"],
        dynamic_axes={
            "img": {0: "H", 1: "W"}, 
            "kps": {0: "N"}, 
            "norm_faces": {0: "N"}
        },
        do_constant_folding=True
    )
    print("success")


    device = torch.device("cpu")
    box_model = BoxAligner(target_size=192, padding_ratio=0.1).eval()

    # 模拟 HWC uint8 输入 (例如 1080p 图像)
    dummy_img_hwc = torch.randint(0, 255, (1080, 1920, 3), dtype=torch.uint8)
    # 模拟 N 个检测框
    dummy_boxes = torch.tensor([[100, 100, 300, 300], [400, 400, 600, 600]], dtype=torch.float32)

    torch.onnx.export(
        box_model,
        (dummy_img_hwc, dummy_boxes),
        "../model/box_aligner.onnx",
        dynamo=False,
        input_names=['img', 'boxes'],
        output_names=['norm_faces'],
        dynamic_axes={
            'img': {0: 'height', 1: 'width'}, # H, W 是动态的
            'boxes': {0: 'batch_size'},      # N 是动态的
            'norm_faces': {0: 'batch_size'}
        },
        opset_version=18,
        do_constant_folding=True
    )

    print("✅ BoxAligner ONNX 导出成功！输入格式为 HWC uint8。")


    model = LandmarkInverser(padding_ratio=0.1).eval()
    
    dummy_pts = torch.randn(2, 106, 2) 
    dummy_boxes = torch.tensor([
        [100, 100, 300, 300],
        [500, 200, 800, 500]
    ], dtype=torch.float32)

    torch.onnx.export(
        model,
        (dummy_pts, dummy_boxes),
        "../model/keypoint_inv.onnx",
        input_names=['pts_norm', 'boxes'],
        output_names=['pts_orig'],
        dynamic_axes={
            'pts_norm': {0: 'batch_size'},
            'boxes': {0: 'batch_size'},
            'pts_orig': {0: 'batch_size'}
        },
        opset_version=11, # 基础算子，opset 11 即可
        do_constant_folding=True
    )
    print("✅ LandmarkInverser ONNX 导出成功！")
