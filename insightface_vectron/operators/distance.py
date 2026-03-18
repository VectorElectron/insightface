import torch
import torch.nn as nn
import torch.nn.functional as F

class CosineCartesianProduct(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        x1_norm = F.normalize(x1, p=2, dim=1)
        x2_norm = F.normalize(x2, p=2, dim=1)
        sim_matrix = torch.matmul(x1_norm, x2_norm.transpose(0, 1))
        return sim_matrix

if __name__ == '__main__':
    model = CosineCartesianProduct().eval()
    
    # Dummy inputs: 假设 A 有 5 个人，B 有 2 个模板，特征维度 512
    dummy_x1 = torch.randn(5, 512)
    dummy_x2 = torch.randn(2, 512)
    
    save_path = "../model/dist_cosine.onnx"
    
    torch.onnx.export(
        model,
        (dummy_x1, dummy_x2),
        save_path,
        input_names=['x1', 'x2'],
        output_names=['sim_matrix'],
        dynamic_axes={
            'x1': {0: 'num_faces'},
            'x2': {0: 'num_templates'},
            'sim_matrix': {0: 'num_faces', 1: 'num_templates'}
        },
        opset_version=11
    )
    print(f"✅ 余弦计算模型已导出至: {save_path}")
