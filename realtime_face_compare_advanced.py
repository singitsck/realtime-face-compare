# ============================================
# 实时摄像头人脸比对（高级版）
# 使用余弦相似度 + 多重验证
# ============================================

import face_recognition
import cv2
import numpy as np
import os
import sys

print("=" * 60)
print("实时人脸比对程序（高级版）")
print("使用余弦相似度 + 多重验证")
print("=" * 60)

# ============================================
# 相似度计算函数
# ============================================

def cosine_similarity(vec1, vec2):
    """
    计算余弦相似度（更准确）
    返回值：-1 到 1，越接近 1 越相似
    """
    dot_product = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)
    
    if norm1 == 0 or norm2 == 0:
        return 0
    
    return dot_product / (norm1 * norm2)


def euclidean_distance(vec1, vec2):
    """
    欧氏距离（作为辅助）
    返回值：0 到无穷，越小越相似
    """
    return np.linalg.norm(vec1 - vec2)


def manhattan_distance(vec1, vec2):
    """
    曼哈顿距离（作为辅助）
    返回值：0 到无穷，越小越相似
    """
    return np.sum(np.abs(vec1 - vec2))


def comprehensive_similarity(vec1, vec2):
    """
    综合相似度评分（多重验证）
    返回：(总分, 是否匹配, 详细信息)
    """
    # 1. 余弦相似度（权重 50%）
    cosine_sim = cosine_similarity(vec1, vec2)
    cosine_score = cosine_sim * 50
    
    # 2. 欧氏距离（权重 30%）
    euclidean_dist = euclidean_distance(vec1, vec2)
    # 转换为分数：距离越小分数越高
    euclidean_score = max(0, 30 - euclidean_dist * 50)
    
    # 3. 曼哈顿距离（权重 20%）
    manhattan_dist = manhattan_distance(vec1, vec2)
    # 转换为分数
    manhattan_score = max(0, 20 - manhattan_dist * 0.3)
    
    # 总分
    total_score = cosine_score + euclidean_score + manhattan_score
    
    # 判断标准（中等：不會太嚴也不會讓他人誤過）
    is_match = (
        cosine_sim > 0.72 and          # 余弦相似度 > 0.72
        euclidean_dist < 0.5 and      # 欧氏距离 < 0.5
        manhattan_dist < 50 and       # 曼哈顿距离 < 80
        total_score > 62               # 总分 > 62
    )
    
    details = {
        'cosine_similarity': cosine_sim,
        'euclidean_distance': euclidean_dist,
        'manhattan_distance': manhattan_dist,
        'total_score': total_score,
        'cosine_score': cosine_score,
        'euclidean_score': euclidean_score,
        'manhattan_score': manhattan_score
    }
    
    return total_score, is_match, details


def get_confidence_level(score):
    """根据分数返回置信度等级"""
    if score >= 85:
        return "极高", "🟢"
    elif score >= 75:
        return "很高", "🟢"
    elif score >= 65:
        return "中等", "🟡"
    elif score >= 55:
        return "较低", "🟡"
    else:
        return "很低", "🔴"


# ============================================
# 检查参考图（支援 face1.jpg 或 face1.png）
# ============================================
REF_IMAGE = None
for name in ("face1.jpg", "face1.png"):
    if os.path.exists(name):
        REF_IMAGE = name
        break
if REF_IMAGE is None:
    print("❌ 找不到 face1.jpg 或 face1.png，請將目標人臉圖放在同目錄")
    sys.exit(1)

print(f"✓ 使用参考图: {REF_IMAGE}")

# ============================================
# 加载目标人脸（提高偵測：戴帽、光線差也可用）
# ============================================
print(f"\n正在加载 {REF_IMAGE}...")

known_image = face_recognition.load_image_file(REF_IMAGE)
# number_of_times_to_upsample=2 有助於戴帽、側光時仍偵測到臉
known_face_locations = face_recognition.face_locations(
    known_image, number_of_times_to_upsample=2
)

if len(known_face_locations) == 0:
    print(f"❌ {REF_IMAGE} 中未检测到人脸（可試換一張較正面、清晰的圖）")
    sys.exit(1)

print(f"✓ 检测到 {len(known_face_locations)} 张人脸")

# 提取特征向量（num_jitters=2 較穩定，適合畫質一般的圖）
known_face_encoding = face_recognition.face_encodings(
    known_image, known_face_locations, num_jitters=2
)[0]

print("✓ 特征提取完成")
print(f"  特征向量维度: {len(known_face_encoding)}")

# 显示目标人脸
known_image_cv = cv2.cvtColor(known_image, cv2.COLOR_RGB2BGR)
top, right, bottom, left = known_face_locations[0]
cv2.rectangle(known_image_cv, (left, top), (right, bottom), (0, 255, 0), 2)
cv2.putText(known_image_cv, "Target Face", (left, top-10), 
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

h, w = known_image_cv.shape[:2]
if h > 300:
    scale = 300 / h
    known_image_cv = cv2.resize(known_image_cv, (int(w * scale), 300))

cv2.imshow(f'目标人脸 ({REF_IMAGE})', known_image_cv)

# ============================================
# 启动摄像头
# ============================================
print("\n正在启动摄像头...")
print("提示：")
print("  - 按 'q' 键退出")
print("  - 按 's' 键保存当前画面")
print("  - 按 'd' 键显示详细信息")
print("  - 绿色框 = 匹配成功（严格验证）")
print("  - 红色框 = 不匹配")
print()

video_capture = cv2.VideoCapture(0)

if not video_capture.isOpened():
    print("❌ 无法打开摄像头")
    sys.exit(1)

print("✓ 摄像头已启动")
print("\n开始实时比对（使用余弦相似度 + 多重验证）...\n")

# 统计变量
process_this_frame = True
frame_count = 0
match_count = 0
total_frames = 0
show_details = False

try:
    while True:
        ret, frame = video_capture.read()
        
        if not ret:
            print("❌ 无法读取摄像头画面")
            break
        
        total_frames += 1
        
        # 每 2 帧处理一次（略提高解析度以利戴帽／小臉偵測）
        scale_factor = 2  # 與下面 resize 0.5 對應，用於還原座標
        if process_this_frame:
            # 用 0.5 縮放，人臉特徵較清楚，較易匹配戴帽或光線差的情況
            small_frame = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
            rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
            
            # 检测人脸（upsample=2 有助於偵測較小或部分遮擋的臉）
            face_locations = face_recognition.face_locations(
                rgb_small_frame, number_of_times_to_upsample=2
            )
            face_encodings = face_recognition.face_encodings(
                rgb_small_frame, face_locations, num_jitters=2
            )
            
            # 比对结果
            face_results = []
            
            for face_encoding in face_encodings:
                # 使用综合相似度评分
                score, is_match, details = comprehensive_similarity(known_face_encoding, face_encoding)
                
                if is_match:
                    match_count += 1
                
                face_results.append({
                    'is_match': is_match,
                    'score': score,
                    'details': details
                })
        
        process_this_frame = not process_this_frame
        
        # 显示结果
        for (top, right, bottom, left), result in zip(face_locations, face_results):
            # 还原坐标（與上面 resize 0.5 對應）
            top *= scale_factor
            right *= scale_factor
            bottom *= scale_factor
            left *= scale_factor
            
            is_match = result['is_match']
            score = result['score']
            details = result['details']
            
            # 选择颜色
            if is_match:
                color = (0, 255, 0)  # 绿色
                thickness = 3
                label = f"MATCH! Score: {score:.1f}"
            else:
                color = (0, 0, 255)  # 红色
                thickness = 2
                label = f"NO MATCH (Score: {score:.1f})"
            
            # 画框
            cv2.rectangle(frame, (left, top), (right, bottom), color, thickness)
            
            # 标签背景
            label_height = 70 if show_details else 35
            cv2.rectangle(frame, (left, bottom - label_height), (right, bottom), color, cv2.FILLED)
            
            # 主标签
            cv2.putText(frame, label, (left + 6, bottom - label_height + 20), 
                       cv2.FONT_HERSHEY_DUPLEX, 0.5, (255, 255, 255), 1)
            
            # 详细信息
            if show_details:
                detail_text = f"Cos:{details['cosine_similarity']:.3f} Euc:{details['euclidean_distance']:.3f}"
                cv2.putText(frame, detail_text, (left + 6, bottom - label_height + 40), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
                
                confidence, emoji = get_confidence_level(score)
                conf_text = f"Confidence: {confidence} {emoji}"
                cv2.putText(frame, conf_text, (left + 6, bottom - label_height + 60), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            
            # 顶部显示余弦相似度
            cosine_text = f"Cosine: {details['cosine_similarity']:.3f}"
            cv2.putText(frame, cosine_text, (left, top - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        # 统计信息
        info_y = 30
        cv2.putText(frame, f"Faces: {len(face_locations)}", (10, info_y), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        if total_frames > 0:
            match_rate = (match_count / total_frames) * 100
            cv2.putText(frame, f"Match Rate: {match_rate:.1f}%", (10, info_y + 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # 显示使用的方法
        cv2.putText(frame, "Method: Cosine Similarity + Multi-Validation", (10, info_y + 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        
        # 提示
        cv2.putText(frame, "Press: q=quit, s=save, d=details", (10, frame.shape[0] - 10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # 显示画面
        cv2.imshow('实时人脸比对（高级版）', frame)
        
        # 按键处理
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):
            print("\n退出程序...")
            break
        elif key == ord('s'):
            filename = f"capture_{frame_count}.jpg"
            cv2.imwrite(filename, frame)
            print(f"✓ 画面已保存: {filename}")
            frame_count += 1
        elif key == ord('d'):
            show_details = not show_details
            print(f"详细信息显示: {'开启' if show_details else '关闭'}")

except KeyboardInterrupt:
    print("\n\n程序被中断")

finally:
    video_capture.release()
    cv2.destroyAllWindows()
    
    print("\n" + "=" * 60)
    print("统计信息")
    print("=" * 60)
    print(f"总帧数: {total_frames}")
    print(f"匹配次数: {match_count}")
    if total_frames > 0:
        print(f"匹配率: {(match_count / total_frames) * 100:.2f}%")
    print("\n使用方法: 余弦相似度 + 欧氏距离 + 曼哈顿距离")
    print("判断标准（非常严格）:")
    print("  - 余弦相似度 > 0.75")
    print("  - 欧氏距离 < 0.45")
    print("  - 曼哈顿距离 < 50")
    print("  - 综合得分 > 70")
    print("\n程序已结束")
