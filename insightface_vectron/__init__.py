import numpy as np
import onnxruntime as ort

root = __file__.replace('\\', '/').rsplit('/', 1)[0] + '/model/'

net_res = ort.InferenceSession(root + 'scrfd_resize.onnx')    
net_det = ort.InferenceSession(root + 'scrfd_500m_bnkps.onnx')
net_cat = ort.InferenceSession(root + 'scrfd_concat.onnx')
net_nms = ort.InferenceSession(root + 'scrfd_nms.onnx')
net_box_aln = ort.InferenceSession(root + 'box_aligner.onnx') 
net_key = ort.InferenceSession(root + '2d106det.onnx')
net_aln = ort.InferenceSession(root + 'face_aligner.onnx')
net_key_inv = ort.InferenceSession(root + 'keypoint_inv.onnx')
embed_net = ort.InferenceSession(root + 'w600k_mbf.onnx')
net_dist = ort.InferenceSession(root + 'dist_cosine.onnx')

def detect(img, dial=1024, conf_thr=0.7, iou_thr=0.25, top_k=1024):
    dial_arr = np.array(dial, dtype=np.int32)
    conf_arr = np.array(conf_thr, dtype=np.float32)
    iou_arr = np.array(iou_thr, dtype=np.float32)
    top_k_arr = np.array(top_k, dtype=np.int32)
    
    imgf, scale = net_res.run(None, {'image': img, 'dial': dial_arr})
    y = net_det.run(None, {'input.1': imgf})
    s8, s16, s32, b8, b16, b32, k8, k16, k32 = y
    
    fh = np.array(imgf.shape[2], dtype=np.int64)
    fw = np.array(imgf.shape[3], dtype=np.int64)
    merged = net_cat.run(None, {
        's8': s8, 's16': s16, 's32': s32, 'b8': b8, 'b16': b16, 'b32': b32, 
        'k8': k8, 'k16': k16, 'k32': k32, 'fh': fh, 'fw': fw
    })[0]
    
    boxes, scores, kps, batchs = net_nms.run(None, {
        'merged_out': merged, 'scale': scale, 
        'conf_thr': conf_arr, 'iou_thr': iou_arr, 'top_k': top_k_arr
    })
    return boxes.astype(np.float32), scores, kps.astype(np.float32), batchs

def align(img, kps):
    if len(kps) == 0: return np.array([])
    return net_aln.run(None, {'img': img, 'kps': kps})[0]

def keypoint(img, boxes):
    if len(boxes) == 0: return np.array([])
    norm_faces = net_box_aln.run(None, {'img': img, 'boxes': boxes})[0]
    keypoints_raw = net_key.run(None, {'data': norm_faces})[0]
    pts_norm = keypoints_raw.reshape(-1, 106, 2).astype(np.float32)
    return net_key_inv.run(None, {'pts_norm': pts_norm, 'boxes': boxes})[0]

def embedding(img, kps):
    if len(kps) == 0: return np.array([]), np.array([])
    norm_faces = align_face(img, kps) # 调用独立的对齐函数
    face_vect = embed_net.run(None, {'input.1': norm_faces})[0]
    return face_vect, norm_faces

def test():
    from imageio.v2 import imread
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec

    # 1. 模板提取
    img_target = imread(root + 'yaoming.jpg')
    boxes_t, _, kps_t, _ = detect(img_target, dial=1024, conf_thr=0.6)
    if len(boxes_t) == 0: return
    
    embs_t, norm_faces_t = embedding(img_target, kps_t)
    target_vis_face = norm_faces_t[0].transpose(1, 2, 0)

    # 2. 提取多人图数据 (Players)
    img_players = imread(root + 'players.jpg')
    boxes, _, kps, _ = detect(img_players, dial=1024, conf_thr=0.7)
    if len(boxes) == 0: return

    pts106_p = keypoint(img_players, boxes)
    embs_p, norm_faces_p = embedding(img_players, kps)
    
    similarities_matrix = net_dist.run(None, {
        'x1': embs_p.astype(np.float32), 
        'x2': embs_t[0:1].astype(np.float32)
    })[0]
    similarities = similarities_matrix[:, 0]

    faces_vis = norm_faces_p.transpose(0, 2, 3, 1)
    combined_faces = np.concatenate(list(np.clip(faces_vis, 0, 1)), axis=1)

    # 3. 绘图布局
    fig = plt.figure(figsize=(16, 10))
    gs = gridspec.GridSpec(2, 2, width_ratios=[4, 1], height_ratios=[3, 1])

    ax_main = fig.add_subplot(gs[0, 0])
    ax_main.imshow(img_players)
    for i in range(len(boxes)):
        box, pts, sim = boxes[i], pts106_p[i], similarities[i]
        color, lw = ('white', 1)
        if sim > 0.5:
            color, lw = ('white', 3)
            ax_main.text(box[0], box[1]-10, f"{sim:.2f}", color='white', fontweight='bold')
        ax_main.add_patch(plt.Rectangle((box[0], box[1]), box[2]-box[0], box[3]-box[1], fill=False, color=color, lw=lw))
        ax_main.scatter(pts[:, 0], pts[:, 1], c='lime', s=1, alpha=0.5)
    ax_main.axis('off')
    ax_main.set_title("Detection & Match Result")

    ax_tpl = fig.add_subplot(gs[0, 1])
    ax_tpl.imshow(np.clip(target_vis_face, 0, 1))
    ax_tpl.set_title("Target Template")
    ax_tpl.axis('off')

    ax_seq = fig.add_subplot(gs[1, :])
    ax_seq.imshow(combined_faces)
    ax_seq.set_title("Aligned Face Sequence")
    ax_seq.axis('off')

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    test()
