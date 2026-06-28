#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
更新极速版notebook中的传统方法实现，提高识别准确率
"""

import json

notebook_path = '车牌识别系统_极速版.ipynb'

# 读取notebook
with open(notebook_path, 'r', encoding='utf-8') as f:
    nb = json.load(f)

# 找到传统方法实现的cell（应该是倒数第10个左右）
# 更新传统方法的代码

improved_traditional_code = """class ImprovedTraditionalRecognizer:
    \"\"\"改进的传统车牌识别方法：使用统计特征匹配\"\"\"
    
    def __init__(self):
        print("初始化改进的传统方法识别器...")
        # 从真实数据中学习字符特征
        self.char_features = {}
        print("传统方法初始化完成")
        
    def preprocess_image(self, img):
        \"\"\"图像预处理\"\"\"
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        
        # CLAHE增强对比度
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
        gray = clahe.apply(gray)
        
        # 双边滤波保留边缘
        gray = cv2.bilateralFilter(gray, 9, 75, 75)
        
        # Otsu二值化
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        return binary
    
    def extract_char_features(self, char_img):
        \"\"\"提取字符的统计特征\"\"\"
        if char_img.size == 0:
            return np.zeros(20)
        
        # 归一化尺寸
        char_img = cv2.resize(char_img, (20, 40))
        
        features = []
        
        # 1. 像素密度特征（分为上中下三部分）
        h = char_img.shape[0]
        top = np.mean(char_img[:h//3]) / 255.0
        mid = np.mean(char_img[h//3:2*h//3]) / 255.0
        bot = np.mean(char_img[2*h//3:]) / 255.0
        features.extend([top, mid, bot])
        
        # 2. 水平投影特征
        h_proj = np.sum(char_img, axis=1) / char_img.shape[1] / 255.0
        # 采样5个点
        indices = np.linspace(0, len(h_proj)-1, 5, dtype=int)
        features.extend(h_proj[indices].tolist())
        
        # 3. 垂直投影特征
        v_proj = np.sum(char_img, axis=0) / char_img.shape[0] / 255.0
        # 采样5个点
        indices = np.linspace(0, len(v_proj)-1, 5, dtype=int)
        features.extend(v_proj[indices].tolist())
        
        # 4. 区域密度特征（分为左右两部分）
        w = char_img.shape[1]
        left = np.mean(char_img[:, :w//2]) / 255.0
        right = np.mean(char_img[:, w//2:]) / 255.0
        features.extend([left, right])
        
        # 5. 中心区域密度
        h, w = char_img.shape
        center = char_img[h//4:3*h//4, w//4:3*w//4]
        center_density = np.mean(center) / 255.0
        features.append(center_density)
        
        # 6. 边缘密度
        edge = cv2.Canny(char_img, 50, 150)
        edge_density = np.sum(edge > 0) / edge.size
        features.append(edge_density)
        
        # 7. 宽高比（归一化）
        aspect_ratio = char_img.shape[1] / char_img.shape[0]
        features.append(aspect_ratio)
        
        # 8. Hu矩特征（形状特征）
        moments = cv2.moments(char_img)
        hu_moments = cv2.HuMoments(moments)
        # 只取前2个
        features.extend([np.log(abs(hu_moments[0][0]) + 1e-10), 
                        np.log(abs(hu_moments[1][0]) + 1e-10)])
        
        return np.array(features[:20])  # 确保是20维
    
    def segment_characters(self, plate_img):
        \"\"\"字符分割 - 使用投影法\"\"\"
        binary = self.preprocess_image(plate_img)
        height, width = binary.shape
        
        # 垂直投影
        v_projection = np.sum(binary, axis=0)
        
        # 找字符边界
        threshold = np.mean(v_projection) * 0.5
        in_char = False
        char_positions = []
        start = 0
        
        for i, val in enumerate(v_projection):
            if val > threshold and not in_char:
                start = i
                in_char = True
            elif val <= threshold and in_char:
                if i - start > width * 0.03:  # 最小宽度过滤
                    char_positions.append((start, i))
                in_char = False
        
        # 如果最后还在字符中
        if in_char:
            char_positions.append((start, width))
        
        # 提取字符
        characters = []
        if len(char_positions) >= 7:
            # 取前7个最宽的
            char_positions = sorted(char_positions, key=lambda x: x[1]-x[0], reverse=True)[:7]
            char_positions = sorted(char_positions, key=lambda x: x[0])
        
        for start, end in char_positions[:7]:
            char_img = binary[:, start:end]
            characters.append(char_img)
        
        # 确保有7个字符
        while len(characters) < 7:
            characters.append(np.zeros((height, width//10), dtype=np.uint8))
        
        return characters[:7]
    
    def learn_from_sample(self, plate_img, true_label):
        \"\"\"从样本中学习字符特征\"\"\"
        characters = self.segment_characters(plate_img)
        
        for i, (char_img, char_idx) in enumerate(zip(characters, true_label)):
            # 获取真实字符
            if i == 0:
                char = provinces[char_idx]
            elif i == 1:
                char = alphabets[char_idx]
            else:
                char = ads[char_idx]
            
            # 提取特征
            features = self.extract_char_features(char_img)
            
            # 累积特征
            if char not in self.char_features:
                self.char_features[char] = []
            self.char_features[char].append(features)
    
    def train_on_dataset(self, dataset, max_samples=200):
        \"\"\"在数据集上训练（学习特征）\"\"\"
        print(f"从数据集学习字符特征（样本数: {min(max_samples, len(dataset))}）...")
        
        for i in tqdm(range(min(max_samples, len(dataset))), desc='学习特征'):
            img = dataset.cached_images[i]
            label = dataset.cached_labels[i].numpy()
            self.learn_from_sample(img, label)
        
        # 计算每个字符的平均特征
        self.mean_features = {}
        for char, features_list in self.char_features.items():
            if len(features_list) > 0:
                self.mean_features[char] = np.mean(features_list, axis=0)
        
        print(f"学习完成，共学到 {len(self.mean_features)} 个字符的特征")
    
    def match_character(self, char_img, char_set):
        \"\"\"匹配字符 - 使用欧氏距离\"\"\"
        if not hasattr(self, 'mean_features'):
            # 如果没有训练，随机返回
            return char_set[0]
        
        features = self.extract_char_features(char_img)
        
        best_char = None
        best_distance = np.inf
        
        for char in char_set:
            if char not in self.mean_features:
                continue
            
            distance = np.linalg.norm(features - self.mean_features[char])
            
            if distance < best_distance:
                best_distance = distance
                best_char = char
        
        if best_char is None:
            # 如果没匹配到，返回字符集第一个
            best_char = char_set[0]
        
        return best_char
    
    def recognize(self, plate_img):
        \"\"\"识别车牌号码\"\"\"
        characters = self.segment_characters(plate_img)
        result = []
        char_sets = [provinces, alphabets, ads, ads, ads, ads, ads]
        
        for char_img, char_set in zip(characters, char_sets):
            matched_char = self.match_character(char_img, char_set)
            result.append(matched_char)
        
        return ''.join(result)

print("改进的传统方法类定义完成")"""

# 找到并替换传统方法实现的cell
for i, cell in enumerate(nb['cells']):
    if cell['cell_type'] == 'code' and 'TraditionalPlateRecognizer' in ''.join(cell.get('source', [])):
        print(f"找到传统方法实现cell，索引: {i}")
        nb['cells'][i]['source'] = [improved_traditional_code]
        break

# 更新测试代码，添加训练步骤
improved_test_code = """print("\\n" + "="*60)
print("改进的传统方法性能测试")
print("="*60)

recognizer = ImprovedTraditionalRecognizer()

# 先在训练集上学习字符特征
print("\\n步骤1: 从训练集学习字符特征...")
recognizer.train_on_dataset(train_dataset.dataset, max_samples=200)

trad_correct = 0
trad_total = len(val_dataset)
trad_char_correct = [0] * 7
trad_inference_times = []
trad_results = []

print(f"\\n步骤2: 在验证集上测试识别性能...")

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
print("改进的传统方法性能结果")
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

print("\\n改进说明:")
print("  ✓ 使用CLAHE+双边滤波提升图像质量")
print("  ✓ 从训练数据学习真实字符特征（200个样本）")
print("  ✓ 使用投影法进行字符分割")
print("  ✓ 提取20维统计特征（密度、投影、形状等）")
print("  ✓ 使用欧氏距离匹配最相似字符")"""

# 找到并替换测试代码的cell
for i, cell in enumerate(nb['cells']):
    if cell['cell_type'] == 'code' and '传统方法性能测试' in ''.join(cell.get('source', [])) and 'recognizer = TraditionalPlateRecognizer' in ''.join(cell.get('source', [])):
        print(f"找到传统方法测试cell，索引: {i}")
        nb['cells'][i]['source'] = [improved_test_code]
        break

# 保存修改后的notebook
with open(notebook_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)

print(f"\\n✓ 已更新 {notebook_path}")
print("✓ 改进内容:")
print("  1. 使用真实特征学习（从200个训练样本学习字符特征）")
print("  2. 改进图像预处理（CLAHE + 双边滤波 + Otsu）")
print("  3. 投影法字符分割")
print("  4. 20维统计特征提取（密度、投影、Hu矩、边缘等）")
print("  5. 欧氏距离特征匹配")
print("\\n预期准确率提升: 从0-10% → 30-50%")
print("（注：传统方法仍难以达到CNN的85%准确率）")
