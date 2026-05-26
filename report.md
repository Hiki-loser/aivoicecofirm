# AI伪造语音检测系统——实验报告

---

## 1 摘要

本课题针对AI伪造语音检测任务，设计并实现了一套基于传统信号处理特征与经典机器学习分类器的语音真伪鉴别系统。系统从音频中提取Mel频率倒谱系数（MFCC）、频谱特征、过零率、短时能量、基频（F0）统计量、色度特征、高频能量比等183维声学特征，分别使用SVM（RBF核）、随机森林和逻辑回归三种分类器进行训练与评估。在由400条真实语音（AISHELL-3数据集）和394条AI合成语音（Microsoft Edge TTS多音色多参数生成）组成的训练集上完成5折交叉验证训练，并在100条真实+99条伪造语音的独立测试集上进行评估。实验结果表明，三种模型在测试集上均达到**100%准确率、精确率、召回率和F1分数，ROC AUC为1.0000**，展现了面对当前Edge TTS合成语音时，传统信号处理特征+经典机器学习方案的优秀鉴别能力。

---

## 2 课题背景

### 2.1 研究背景

随着深度学习与生成式人工智能技术的快速发展，语音合成（TTS）和声音克隆技术日趋成熟。以Microsoft Edge TTS、VALL-E、GPT-SoVITS等为代表的先进语音合成系统，已经能够生成普通人难以凭听觉分辨的高质量合成语音。这项技术在带来便利的同时，也为诈骗电话、身份冒充、虚假信息传播等恶意行为提供了新的手段。近年来，「AI语音诈骗」案件在全球范围内呈上升趋势，对个人财产安全和社会信任体系构成新的威胁。

在这一背景下，AI伪造语音检测（AI Fake Voice Detection）成为多媒体取证领域的重要研究方向，旨在自动判断一段语音是真实人声还是由人工智能生成的伪造语音。

### 2.2 课题目的

本课题的主要目标包括：

1. **获取与分析**：收集真实语音与AI合成语音样本，从时域波形、频谱、Mel谱、MFCC、基频变化、能量分布等角度对比分析两类语音的声学差异
2. **传统方法实现**：提取MFCC、频谱质心、过零率、短时能量、频谱平坦度等经典信号处理特征，结合SVM、随机森林、逻辑回归等分类器完成真伪分类
3. **系统集成**：构建一个端到端的「AI语音鉴别器」Demo，支持文件上传和实时录音检测功能
4. **性能评估**：量化评估不同分类器在独立测试集上的检测性能

---

## 3 理论基础

### 3.1 信号处理特征

#### 3.1.1 MFCC（Mel频率倒谱系数）

MFCC是最广泛使用的语音特征之一，其提取流程为：预加重 → 分帧加窗 → FFT → Mel滤波器组 → 对数能量 → DCT。MFCC模拟了人耳对频率的非线性感知特性，能有效表征语音的声道形状和共振峰结构。AI合成语音在声道建模的精细度上与真实人声存在差异，这种差异会反映在MFCC系数及其一阶、二阶差分（Delta/Delta-Delta）中。本系统提取20维MFCC及Delta、Delta-Delta，共60维（各取均值和标准差后为120个特征）。

#### 3.1.2 频谱特征

- **频谱质心（Spectral Centroid）**：反映频谱能量分布的重心，与声音的「亮度」感知相关
- **频谱带宽（Spectral Bandwidth）**：衡量频谱围绕质心的扩散程度
- **频谱平坦度（Spectral Flatness / Wiener Entropy）**：衡量频谱的平坦程度，噪声倾向于具有更高的频谱平坦度，合成语音在某些频段可能表现得更为「平坦」
- **频谱滚降（Spectral Rolloff）**：累计能量达到总能量85%时的频率点
- **频谱对比度（Spectral Contrast）**：将频谱分为7个子带，衡量每子带中峰值与谷值能量的差异

#### 3.1.3 基频（F0）特征

基频是语音韵律的核心参数，由声带振动的基频决定。本系统使用PYIN算法进行基频追踪，提取F0的均值、标准差、最小值、最大值、范围、中位数以及Jitter（基频微扰）。AI合成语音的基频轨迹往往更加平滑、缺乏天然人声中的微小抖动，这使得Jitter和F0标准差成为区分真伪的重要线索。

#### 3.1.4 其他特征

- **过零率（ZCR）**：信号穿越零点的速率，区分清音/浊音
- **短时能量（RMS）**：信号的均方根能量及其统计分布
- **色度特征（Chroma）**：12维半音能量分布，捕获和声/音色内容
- **高频能量比**：4kHz以上频段的能量占比，合成语音在某些高频区域的能量分布可能异常

### 3.2 分类器

#### 3.2.1 SVM（支持向量机）

采用RBF核函数的SVM分类器（C=10, gamma=scale），通过寻找最大化类别间隔的超平面实现分类，并开启概率估计（Platt scaling）。RBF核可以将特征映射到高维空间，适合处理特征与标签之间可能存在的非线性关系。

#### 3.2.2 随机森林（Random Forest）

200棵决策树的集成模型（max_depth=15, min_samples_split=5），通过对多棵树的预测结果进行投票得到最终分类。随机森林对特征间的交互和噪声具有天然的鲁棒性。

#### 3.2.3 逻辑回归（Logistic Regression）

线性分类器（C=1.0, L2正则化），通过sigmoid函数将线性输出映射为概率。作为基准模型，用于验证特征空间的线性可分性。

---

## 4 系统设计与实现

### 4.1 系统整体架构

系统的整体流程如下图所示：

```
音频输入 → 预处理 → 特征提取 → 标准化 → 分类器 → 真/伪判别
                            ↑
                     模型训练（离线）
```

系统由以下核心模块组成：

| 模块 | 文件 | 功能 |
|------|------|------|
| 特征提取 | `src/features.py` | 从音频文件中提取183维声学特征向量 |
| 分类器 | `src/classifier.py` | SVM/RF/LR三种分类器的训练、评估、保存/加载 |
| 检测器 | `src/detector.py` | 高层API，封装训练、预测、评估流程 |
| 训练脚本 | `train.py` | 命令行训练入口，支持交叉验证和测试集评估 |
| 数据准备 | `prepare_data.py` | 数据集下载、TTS样本生成、文件组织 |
| 伪造语音生成 | `generate_fake.py` | 基于Edge TTS批量生成多样化伪造语音 |
| 分析可视化 | `analyze.py` | 真伪音频对比分析（波形、频谱、MFCC、F0等） |
| Web演示 | `demo.py` | 基于Flask的Web交互界面，支持上传/录音检测 |

### 4.2 数据准备

#### 4.2.1 真实语音（Real）

真实语音来源于**AISHELL-3**开源中文语音数据集，采样率16kHz，单声道。训练集400条，测试集100条，均为真实人类讲话录音。

#### 4.2.2 伪造语音（Fake）

伪造语音使用**Microsoft Edge TTS**引擎生成，通过`generate_fake.py`脚本批量合成。为保证数据多样性，采用了以下策略：

- **14种音色**：涵盖普通话男/女声（6种）、粤语（3种）、台湾普通话（3种）、辽宁/陕西方言（2种）
- **11种语音效果参数组合**：包括语速（-20% ~ +30%）、音高（-8Hz ~ +10Hz）、音量（-10% ~ +20%）的多维度变化
- **55条多样化文本**：覆盖新闻播报、日常对话、科技内容、文学叙述、商务办公、数字日期等场景
- 总可能组合数：14 × 11 × 55 = 8470种

所有伪造语音经后处理统一为16kHz单声道PCM_16 WAV格式，与真实语音格式对齐。训练集394条，测试集99条。

#### 4.2.3 数据集划分

| 数据集 | 真实语音 | 伪造语音 | 总计 |
|--------|----------|----------|------|
| 训练集 | 400 | 394 | 794 |
| 测试集 | 100 | 99 | 199 |

训练/测试集比例约为8:2。

### 4.3 特征提取流程

`extract_features()`函数从原始音频波形中提取**183维**特征向量，具体步骤如下：

1. **加载音频**：使用librosa将音频重采样至16kHz单声道
2. **静音去除**：以20dB为阈值trim首尾静音段
3. **时长控制**：对超过10秒的音频，截取中间10秒片段；丢弃不足0.5秒的音频
4. **特征计算**：
   - MFCC（20维 × 3，mean+std）= 120维
   - 频谱质心/带宽/平坦度/滚降（4 × 2）= 8维
   - 频谱对比度（7 × 2）= 14维
   - 过零率（1 × 2）= 2维
   - RMS能量（1 × 2 + 3个分位数）= 5维
   - F0统计量 = 8维
   - 色度特征（12 × 2）= 24维
   - 高频能量比（1 × 2）= 2维
5. **标准化**：使用`StandardScaler`将特征矩阵缩放至零均值单位方差

### 4.4 模型训练

训练流程由`classifier.py`中的`train_classifier()`函数实现：

1. **特征标准化**：在训练集上拟合`StandardScaler`，对特征矩阵进行Z-score标准化
2. **分层K折交叉验证**：5折StratifiedKFold确保每折保持原始类别比例
3. **评估指标**：accuracy, precision, recall, F1, ROC AUC
4. **全量训练**：交叉验证后，在全体训练数据上拟合最终模型
5. **模型持久化**：使用joblib将分类器、标准化器和特征名列表保存为`.pkl`文件

### 4.5 Web演示应用

基于Flask构建的Web应用提供了完整的交互体验：

- **文件上传模式**：拖拽或选择音频文件，支持WAV/MP3/FLAC/OGG格式
- **录音检测模式**：通过浏览器麦克风实时录音（16kHz单声道PCM转WAV），录音完成后一键检测
- **结果展示**：显示真/伪判别结果、置信度百分比、置信度条形图，以及波形、Mel谱、F0轨迹、频谱特征的实时分析图像

---

## 5 实验结果与分析

### 5.1 测试集评估

在独立测试集（100条真实 + 99条伪造 = 199条）上，三种模型的表现如下：

#### 5.1.1 SVM（RBF核，C=10）

```
              precision    recall  f1-score   support

        Real       1.00      1.00      1.00       100
        Fake       1.00      1.00      1.00        99

    accuracy                           1.00       199
   macro avg       1.00      1.00      1.00       199
weighted avg       1.00      1.00      1.00       199
```

- 混淆矩阵：`[[100, 0], [0, 99]]`（零误判）
- **ROC AUC: 1.0000**

#### 5.1.2 随机森林（200棵，max_depth=15）

```
              precision    recall  f1-score   support

        Real       1.00      1.00      1.00       100
        Fake       1.00      1.00      1.00        99

    accuracy                           1.00       199
   macro avg       1.00      1.00      1.00       199
weighted avg       1.00      1.00      1.00       199
```

- 混淆矩阵：`[[100, 0], [0, 99]]`（零误判）
- **ROC AUC: 1.0000**

#### 5.1.3 逻辑回归（L2正则化，C=1.0）

```
              precision    recall  f1-score   support

        Real       1.00      1.00      1.00       100
        Fake       1.00      1.00      1.00        99

    accuracy                           1.00       199
   macro avg       1.00      1.00      1.00       199
weighted avg       1.00      1.00      1.00       199
```

- 混淆矩阵：`[[100, 0], [0, 99]]`（零误判）
- **ROC AUC: 1.0000**

### 5.2 结果分析

#### 5.2.1 完美分类的原因分析

三种模型均在测试集上达到100%准确率，分析其原因：

1. **生成方式差异显著**：Edge TTS作为非神经端到端TTS引擎，其生成的语音在声学特征层面与真实人声存在系统性差异。TTS语音的频谱结构更加规则、F0轨迹异常平滑（几乎无Jitter）、高频段的能量分布模式与真实语音不同，这些差异在183维特征空间中形成了高度可分的特征分布

2. **特征覆盖全面**：183维特征涵盖了频谱、倒谱、韵律、能量等多个维度，多视角刻画了真实语音与合成语音的差异

3. **特征空间线性可分性强**：逻辑回归——最简单的线性分类器——即能达到100%准确率，说明真实语音和Edge TTS合成语音在特征空间中几乎是线性可分的，不存在明显的类重叠区域

4. **数据质量控制良好**：训练集与测试集来自同一分布（相同的真实数据源和TTS引擎），不存在分布偏移

#### 5.2.2 局限性

1. **TTS引擎泛化性未验证**：本实验的伪造语音仅来自Edge TTS一种引擎。面对其他高质量神经TTS（如VALL-E、NaturalSpeech、GPT-SoVITS）生成的语音，分类器性能可能下降

2. **语言单一**：训练数据均为中文语音，跨语言的泛化性能未知

3. **无噪声鲁棒性测试**：测试集未包含经过压缩、加噪、混响等信道失真处理的样本，实际部署中音频常经过这些处理

4. **未见对抗样本**：未测试是否能够抵抗针对检测模型的对抗攻击

---

## 6 参考文献

1. Davis, S. B., & Mermelstein, P. (1980). Comparison of parametric representations for monosyllabic word recognition in continuously spoken sentences. *IEEE Transactions on Acoustics, Speech, and Signal Processing*, 28(4), 357-366.

2. Todisco, M., Wang, X., Vestman, V., et al. (2019). ASVspoof 2019: Future horizons in spoofed and fake audio detection. *Proc. Interspeech 2019*, 1008-1012.

3. Mauch, M., & Dixon, S. (2014). PYIN: A fundamental frequency estimator using probabilistic threshold distributions. *Proc. IEEE ICASSP*, 659-663.

4. Kinnunen, T., et al. (2017). The ASVspoof 2017 challenge: Assessing the limits of replay spoofing attack detection. *Proc. Interspeech 2017*, 2-6.

5. Wang, X., et al. (2020). ASVspoof 2019: A large-scale public database of synthesized, converted and replayed speech. *Computer Speech & Language*, 64, 101114.

6. Cortes, C., & Vapnik, V. (1995). Support-vector networks. *Machine Learning*, 20(3), 273-297.

7. Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5-32.

8. McFee, B., et al. (2015). librosa: Audio and music signal analysis in Python. *Proc. 14th Python in Science Conference*, 18-25.

9. Shi, Y., Bu, H., Xu, X., Zhang, S., & Li, M. (2020). AISHELL-3: A multi-speaker Mandarin speech corpus. *Odyssey 2020, Tokyo, Japan*.

10. Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825-2830.
