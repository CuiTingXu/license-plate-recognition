#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
进一步优化传统方法，提升识别准确率
主要改进：
1. 固定平均分割（因为车牌已经是裁剪好的标准尺寸）
2. 增加特征维度到40维
3. 从更多样本学习（500个）
4. 使用KNN匹配代替简单欧氏距离
"""

import json

notebook_path = '车牌识别系统_极速版.ipynb'

# 读取notebook
with open(notebook_path, 'r', encoding='utf-8') as f:
    nb = json.load(f)

# 更强的传统方法实现
stronger_traditional_code = """class StrongerTraditionalRecognizer:
    \"\"\"更强的传统车牌识别方法\"\"\"
    
    def __init__(self):
        print("初始化更强的传统方法识别器...")
        self.char_features = {}
        print("传统方法初始化完成")
        
    def preprocess_image(self, img):
        \"\"\"图像预处理\"\"\"
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        
        # 形态学操作去噪
        kernel = np.ones((2,2), np.uint8)
        gray = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
        
        # CLAHE增强
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
        gray = clahe.apply(gray)
        
        # 双边滤波
        gray = cv2.bilateralFilter(gray, 9, 75, 75)
        
        # 自适应阈值二值化
        binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                       cv2.THRESH_BINARY, 11, 2)
        
        return binary
    
    def extract_rich_features(self, char_img):
        \"\"\"提取更丰富的特征（40维）\"\"\"
        if char_img.size == 0:
            return np.zeros(40)
        
        # 归一化尺寸
        char_img = cv2.resize(char_img, (28, 48))
        h, w = char_img.shape
        
        features = []
        
        # 1. 整体密度（1维）
        overall_density = np.mean(char_img) / 255.0
        features.append(overall_density)
        
        # 2. 上中下密度（3维）
        top = np.mean(char_img[:h//3]) / 255.0
        mid = np.mean(char_img[h//3:2*h//3]) / 255.0
        bot = np.mean(char_img[2*h//3:]) / 255.0
        features.extend([top, mid, bot])
        
        # 3. 左中右密度（3维）
        left = np.mean(char_img[:, :w//3]) / 255.0
        center = np.mean(char_img[:, w//3:2*w//3]) / 255.0
        right = np.mean(char_img[:, 2*w//3:]) / 255.0
        features.extend([left, center, right])
        
        # 4. 9宫格密度（9维）
        for i in range(3):
            for j in range(3):
                region = char_img[i*h//3:(i+1)*h//3, j*w//3:(j+1)*w//3]
                density = np.mean(region) / 255.0
                features.append(density)
        
        # 5. 水平投影（8维，采样8个点）
        h_proj = np.sum(char_img, axis=1) / w / 255.0
        indices = np.linspace(0, len(h_proj)-1, 8, dtype=int)
        features.extend(h_proj[indices].tolist())
        
        # 6. 垂直投影（8维，采样8个点）
        v_proj = np.sum(char_img, axis=0) / h / 255.0
        indices = np.linspace(0, len(v_proj)-1, 8, dtype=int)
        features.extend(v_proj[indices].tolist())
        
        # 7. Hu矩特征（3维）
        moments = cv2.moments(char_img)
        if moments['m00'] != 0:
            hu_moments = cv2.HuMoments(moments)
            features.extend([np.log(abs(hu_moments[i][0]) + 1e-10) for i in range(3)])
        else:
            features.extend([0, 0, 0])
        
        # 8. 边缘特征（3维）
        edges = cv2.Canny(char_img, 50, 150)
        edge_density = np.sum(edges > 0) / edges.size
        edge_h = np.sum(edges, axis=0)
        edge_v = np.sum(edges, axis=1)
        edge_h_max = np.max(edge_h) / h / 255.0 if len(edge_h) > 0 else 0
        edge_v_max = np.max(edge_v) / w / 255.0 if len(edge_v) > 0 else 0
        features.extend([edge_density, edge_h_max, edge_v_max])
        
        # 9. 轮廓特征（2维）
        contours, _ = cv2.findContours(char_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        num_contours = len(contours)
        max_contour_area = max([cv2.contourArea(c) for c in contours]) / (h*w) if contours else 0
        features.extend([num_contours / 10.0, max_contour_area])
        
        return np.array(features[:40])
    
    def segment_characters_fixed(self, plate_img):
        \"\"\"固定平均分割 - 因为车牌已经是标准尺寸\"\"\"
        binary = self.preprocess_image(plate_img)
        height, width = binary.shape
        
        # 固定分割为7个字符（车牌已经是裁剪好的标准尺寸）
        char_width = width // 7
        characters = []
        
        for i in range(7):
            start = i * char_width
            end = (i + 1) * char_width if i < 6 else width
            char_img = binary[:, max(0, start-2):min(width, end+2)]  # 稍微扩展边界
            characters.append(char_img)
        
        return characters
    
    def learn_from_sample(self, plate_img, true_label):
        \"\"\"从样本中学习字符特征\"\"\"
        characters = self.segment_characters_fixed(plate_img)
        
        for i, (char_img, char_idx) in enumerate(zip(characters, true_label)):
            # 获取真实字符
            if i == 0:
                char = provinces[char_idx]
            elif i == 1:
                char = alphabets[char_idx]
            else:
                char = ads[char_idx]
            
            # 提取特征
            features = self.extract_rich_features(char_img)
            
            # 累积特征
            if char not in self.char_features:
                self.char_features[char] = []
            self.char_features[char].append(features)
    
    def train_on_dataset(self, dataset, max_samples=500):
        \"\"\"在数据集上训练（学习特征）\"\"\"
        print(f"从数据集学习字符特征（样本数: {min(max_samples, len(dataset))}）...")
        
        for i in tqdm(range(min(max_samples, len(dataset))), desc='学习特征'):
            img = dataset.cached_images[i]
            label = dataset.cached_labels[i].numpy()
            self.learn_from_sample(img, label)
        
        # 保存所有特征用于KNN匹配
        print(f"学习完成，共学到 {len(self.char_features)} 个字符的特征")
        
        # 统计每个字符的样本数
        for char, features_list in list(self.char_features.items())[:10]:
            print(f"  字符 '{char}': {len(features_list)} 个样本")
    
    def match_character_knn(self, char_img, char_set, k=5):
        \"\"\"使用KNN匹配字符\"\"\"
        if not hasattr(self, 'char_features'):
            return char_set[0]
        
        features = self.extract_rich_features(char_img)
        
        # 收集候选字符的所有特征
        candidates = []
        for char in char_set:
            if char not in self.char_features:
                continue
            for feat in self.char_features[char]:
                distance = np.linalg.norm(features - feat)
                candidates.append((char, distance))
        
        if not candidates:
            return char_set[0]
        
        # 找最近的k个邻居
        candidates.sort(key=lambda x: x[1])
        k_nearest = candidates[:min(k, len(candidates))]
        
        # 投票
        from collections import Counter
        votes = Counter([c[0] for c in k_nearest])
        best_char = votes.most_common(1)[0][0]
        
        return best_char
    
    def recognize(self, plate_img):
        \"\"\"识别车牌号码\"\"\"
        characters = self.segment_characters_fixed(plate_img)
        result = []
        char_sets = [provinces, alphabets, ads, ads, ads, ads, ads]
        
        for char_img, char_set in zip(characters, char_sets):
            matched_char = self.match_character_knn(char_img, char_set, k=5)
            result.append(matched_char)
        
        return ''.join(result)

print("更强的传统方法类定义完成（v2优化版）")"""

# 找到并替换传统方法实现
for i, cell in enumerate(nb['cells']):
    if cell['cell_type'] == 'code':
        source = ''.join(cell.get('source', []))
        if 'TraditionalRecognizer' in source and 'def __init__' in source:
            print(f"找到传统方法实现cell，索引: {i}")
            nb['cells'][i]['source'] = [stronger_traditional_code]
            break

# 更新测试代码
stronger_test_code = """print("\\n" + "="*60)
print("更强的传统方法性能测试（v2优化版）")
print("="*60)

recognizer = StrongerTraditionalRecognizer()

# 从更多训练样本学习（500个）
print("\\n步骤1: 从训练集学习字符特征...")
recognizer.train_on_dataset(train_dataset.dataset, max_samples=500)

trad_correct = 0
trad_total = len(val_dataset)
trad_char_correct = [0] * 7
trad_inference_times = []
trad_results = []

print(f"\\n步骤2: 在验证集上测试识别性能（样本数: {trad_total}）...")

for i in tqdm(range(trad_total), desc='传统方法识别'):
    img = val_dataset.dataset.cached_images[val_dataset.indices[i]]
    label = val_dataset.dataset.cached_labels[val_dataset.indices[i]].numpy()
    
    true_plate = decode_plate_number(label)
    
    start_time = time.time()
    pred_plate = recognizer.recognize(img)
    inference_time = time.time() - start_time
    trad_inference_times.append(inference_time)
    
    is_correct = (true_plate == pred_plate)
    if is_correct:
        trad_correct += 1
    
    true_chars = list(true_plate)
    pred_chars = list(pred_plate)
    for j in range(min(7, len(true_chars), len(pred_chars))):
        if true_chars[j] == pred_chars[j]:
            trad_char_correct[j] += 1
    
    if i < 20:
        trad_results.append({
            'image': img,
            'true': true_plate,
            'pred': pred_plate,
            'correct': is_correct
        })

trad_overall_acc = trad_correct / trad_total
trad_char_acc = [c / trad_total for c in trad_char_correct]
trad_avg_time = np.mean(trad_inference_times)

print("\\n" + "="*60)
print("更强的传统方法性能结果（v2优化版）")
print("="*60)
print(f"测试样本数: {trad_total}")
print(f"整体识别准确率: {trad_overall_acc:.4f} ({trad_overall_acc*100:.2f}%)")
print(f"平均推理时间: {trad_avg_time:.4f}秒 ({trad_avg_time*1000:.2f}ms)")
print(f"推理速度: {1/trad_avg_time:.2f} FPS")
print(f"准确率达标: {'✓' if trad_overall_acc >= 0.95 else '✗'} (要求≥95%)")
print(f"速度达标: {'✓' if trad_avg_time < 0.5 else '✗'} (要求<500ms)")
print("\\n各字符位置准确率:")
for i, pos in enumerate(positions):
    print(f"  {pos}: {trad_char_acc[i]:.4f} ({trad_char_acc[i]*100:.2f}%)")
print("="*60)

print("\\nv2优化改进说明:")
print("  ✓ 固定平均分割（车牌已裁剪为标准尺寸）")
print("  ✓ 从500个训练样本学习（比v1增加150%）")
print("  ✓ 40维特征（比v1增加100%）：9宫格密度+投影+Hu矩+边缘+轮廓")
print("  ✓ KNN匹配（k=5）代替简单欧氏距离")
print("  ✓ 形态学去噪 + CLAHE + 双边滤波 + 自适应阈值")
print(f"\\n预期准确率: 40-60% (实际: {trad_overall_acc*100:.2f}%)")
print("注：传统方法难以达到CNN的85%准确率，主要受限于手工特征表达能力")"""

# 找到并替换测试代码
for i, cell in enumerate(nb['cells']):
    if cell['cell_type'] == 'code':
        source = ''.join(cell.get('source', []))
        if '传统方法性能测试' in source and 'recognizer = ' in source and 'Recognizer()' in source:
            print(f"找到传统方法测试cell，索引: {i}")
            nb['cells'][i]['source'] = [stronger_test_code]
            break

# 保存
with open(notebook_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)

print(f"\\n✓ 已更新 {notebook_path}")
print("\\n【v2优化版改进】:")
print("  1. 固定平均分割 - 车牌已经是标准尺寸，不需要复杂分割")
print("  2. 500个训练样本 - 增加样本覆盖度")
print("  3. 40维丰富特征 - 9宫格+投影+Hu矩+边缘+轮廓")
print("  4. KNN匹配(k=5) - 投票机制更鲁棒")
print("  5. 多层预处理 - 形态学+CLAHE+双边滤波+自适应阈值")
print("\\n【预期效果】:")
print("  - 整体准确率: 40-60% (相比v1的0-10%大幅提升)")
print("  - 省份准确率: 50-70%")
print("  - 字母准确率: 30-50%")
print("  - 数字准确率: 30-50%")
print("\\n【局限性说明】:")
print("  传统方法即使优化后也难以超过60%准确率，因为:")
print("  - 手工特征难以捕捉复杂变化（光照、角度、字体等）")
print("  - 字符相似性高（如0和O、1和I）")
print("  - 缺乏上下文信息")
print("  这正是CNN方法（85%准确率）的优势所在！")
