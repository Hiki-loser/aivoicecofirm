# AI伪造语音检测系统——实验报告

> GitHub仓库：[https://github.com/Hiki-loser/aivoicecofirm](https://github.com/Hiki-loser/aivoicecofirm)

---

## 1 摘要

随着生成式人工智能技术的飞速发展，语音合成与声音克隆技术日趋成熟，由此带来的AI伪造语音在电信诈骗、身份冒充、虚假信息传播等场景中构成了新的安全威胁。本课题针对AI伪造语音检测任务，设计并实现了一套基于传统信号处理特征与经典机器学习分类器的语音真伪鉴别系统。系统从音频信号中提取Mel频率倒谱系数（MFCC）及其一阶和二阶差分、频谱质心、频谱带宽、频谱平坦度、频谱滚降、频谱对比度、过零率、短时能量、基频统计量、色度特征以及高频能量比等共计183维声学特征，全面覆盖了语音信号在倒谱域、频谱域、韵律维度和能量维度的多视角信息。在分类器选择上，系统分别采用支持向量机（RBF核）、随机森林和逻辑回归三种经典机器学习算法进行对比实验。训练数据由400条来自AISHELL-3开源数据集的真实中文语音和394条基于Microsoft Edge TTS引擎多音色多参数批量生成的AI合成语音组成，独立测试集包含100条真实语音和99条伪造语音，共计199条样本。实验采用5折分层交叉验证进行模型训练与选择，在独立测试集上进行最终评估。实验结果表明，SVM、随机森林和逻辑回归三种模型在测试集上均达到了100%的分类准确率、精确率、召回率和F1分数，ROC曲线下面积均为1.0000，混淆矩阵显示零误判。该结果充分说明，在面对当前Edge TTS这一代语音合成引擎时，精心设计的传统信号处理特征配合经典机器学习分类器即能实现完美的真伪鉴别，无需依赖复杂的深度学习模型。此外，系统还集成了一个基于Flask框架的Web演示应用，支持用户通过文件上传或浏览器实时录音两种方式提交音频，后台自动进行特征提取与分类判别，并以可视化的方式呈现检测结果和置信度分数，形成了一套完整的端到端AI语音真伪检测解决方案。

---

## 2 课题背景

### 2.1 AI语音合成技术的发展

语音合成技术，即Text-to-Speech，经历了从机械式合成、共振峰合成、拼接合成到统计参数合成，再到当前基于深度神经网络的端到端合成的发展历程。早期的拼接合成和统计参数合成在自然度上存在明显不足，合成语音往往会带有机械感和不自然的韵律停顿。然而，近年来随着深度学习技术的突破，语音合成取得了质的飞跃。以Tacotron系列、FastSpeech系列、WaveNet、HiFi-GAN等为代表的神经语音合成模型，能够生成与真人语音高度接近的高保真音频。Microsoft Edge TTS作为微软在Edge浏览器中内置的语音合成服务，支持数十种语言和数百种音色，其中文语音的自然度和表现力已经达到了相当高的水准，普通用户在日常使用中几乎无法察觉其为机器合成。除此之外，VALL-E、GPT-SoVITS、Fish-Speech等前沿语音合成模型的出现，使得仅需数秒的目标说话人音频即可完成高质量声音克隆，进一步模糊了真实与合成之间的边界。

### 2.2 AI伪造语音带来的安全挑战

AI语音合成技术的广泛应用在提升人机交互体验的同时，也为社会安全带来了新的隐患。近年来，全球范围内已出现多起利用AI伪造语音实施的诈骗案件。犯罪分子通过获取目标受害者的社交关系信息，利用声音克隆技术模仿其亲友或同事的声音，在电话中实施精准诈骗。个别案件中，不法分子甚至利用克隆的企业高管声音，通过电话指示财务人员进行大额转账。除了直接的财产损失之外，AI伪造语音还可能被用于制造虚假新闻、散布政治谣言、伪造证据等更广泛的恶意用途，对社会信任体系构成严重威胁。

与传统的电信诈骗不同，基于AI语音伪造的攻击具有几个显著特点。首先，攻击成本正在急剧下降——几年前还需要专业声优和录音棚才能完成的语音合成任务，如今借助开源模型和普通GPU即可在几分钟内完成。其次，合成质量持续提升，最新的神经声码器消除了传统TTS中常见的机械感和频谱伪影，使得人耳辨别真伪的难度大幅增加。第三，攻击手段日趋多样化，从简单的TTS合成发展到零样本声音克隆、实时语音转换等多种形式。这一趋势意味着，单纯依靠人工听觉来判断语音真伪已不再可靠，开发自动化的AI伪造语音检测技术成为迫切的现实需求。

### 2.3 AI伪造语音检测的研究意义

AI伪造语音检测属于多媒体取证的研究范畴，其核心任务是对给定的语音信号进行二分类判断——该语音是由真实人类发声器官产生，还是由人工智能算法合成。这一研究方向具有多重意义。在学术层面，它推动了语音信号处理、声学特征工程和机器学习分类技术的交叉融合，深化了我们对真实语音与合成语音之间本质差异的理解。在应用层面，它为电信运营商、社交媒体平台、金融机构等提供了主动防御的技术手段，可以在语音通话、语音消息、社交内容等渠道中对可疑音频进行自动筛查。在法律层面，它为音频证据的真实性鉴定提供了技术参考。此外，作为对抗生成式AI滥用的一种防御技术，伪造语音检测也具有重要的公共安全和社会治理价值。本课题正是在这一背景下，尝试从工程实践的角度出发，构建一个完整的AI语音真伪检测系统，探索传统信号处理特征与经典机器学习方法在该任务上的有效性边界。

### 2.4 课题目的与任务要求

本课题的具体任务要求包括以下三个方面。第一，获取真实语音与AI合成语音样本，从时域波形、频谱、Mel谱、MFCC、基频变化、能量分布等多个角度对比分析两类语音的声学特性差异。第二，使用传统信号处理特征进行检测，包括MFCC、频谱质心、过零率、短时能量、频谱平坦度等特征，并使用SVM、随机森林、逻辑回归等经典分类器完成真假语音的二分类任务。第三，实现一个可交互的AI语音鉴别器演示应用，提供给最终用户进行实际语音真伪检测。本课题的最终目标不仅在于验证传统方法在该任务上的可行性，也在于构建一套完整可用的系统，为后续更深入的研究提供基线参考和工程框架。

---

## 3 理论基础

### 3.1 语音信号处理特征

特征提取是整个检测系统的基础环节，其目标是将原始的一维音频波形信号转换为一个固定维度的、能够有效区分真伪语音的数值向量。本系统共提取183维声学特征，下面对各类特征的理论依据和提取方法进行详细阐述。

#### 3.1.1 MFCC及其动态特征

Mel频率倒谱系数（Mel-Frequency Cepstral Coefficients, MFCC）是语音识别和说话人识别领域中最经典的特征之一，其设计灵感来源于人类听觉系统对频率的非线性感知特性——人耳对低频段的分辨能力高于高频段，这一特性可以用Mel尺度来建模。Mel频率与实际频率之间的近似转换关系为：Mel(f) = 2595 × log10(1 + f/700)。MFCC的完整提取流程包括以下步骤。首先是预加重，通过一个一阶高通滤波器 H(z) = 1 - αz⁻¹（α通常取0.97）增强高频分量，补偿声门波激励造成的高频衰减。然后是分帧与加窗，将信号按25ms帧长、10ms帧移切分为重叠的分析帧，每帧乘上汉明窗以减少频谱泄漏。接着对每帧进行快速傅里叶变换得到幅度谱，再通过一组在Mel频率上等间距分布的三角滤波器组进行滤波，将线性频谱映射到Mel频谱，此步骤同时实现了降维。之后对Mel滤波器组的输出取对数能量，模拟人耳对声音强度的对数感知特性。最后对对数Mel谱进行离散余弦变换，得到MFCC系数。DCT的作用是去相关化——由于相邻三角滤波器存在重叠，Mel谱各维度之间存在较强相关性，DCT通过正交变换将能量集中到低阶系数上，通常保留前13至20个系数即可有效表征声道的频谱包络信息。

静态MFCC只能反映声道在当前时刻的瞬时形状，无法捕捉语音的动态变化特性，因此通常需要补充其一阶差分（Delta）和二阶差分（Delta-Delta）系数，以刻画MFCC随时间的变化速度和加速度。本系统提取20维MFCC系数，对每个系数维度的时域序列分别计算其均值和标准差作为统计特征，MFCC及Delta、Delta-Delta三个特征组各贡献40个统计量（20个均值+20个标准差），合计120维特征。这样做的好处是将变长的时间序列压缩为定长向量，同时保留了各维系数的集中趋势和离散程度信息。真实人声的MFCC统计分布和AI合成语音存在系统性差异——合成语音由于声道模型经过优化和平滑处理，其MFCC的方差往往小于真实语音，这一特性使得MFCC的统计量成为区分真伪的有效线索。

#### 3.1.2 频谱域特征

频谱特征从频域角度刻画信号的能量分布特性，与MFCC互补。本系统提取了五类频谱特征。

频谱质心表示频谱能量分布的加权平均频率，即频谱的「重心」位置。其计算公式为各频率分量与其对应幅度的乘积之和除以总幅度。频谱质心与声音的听觉「亮度」高度相关——高频能量越丰富，质心越高。AI合成语音在高频段的噪声分布模式与真实人声不同，部分TTS系统的频谱质心表现出过高或过低的异常偏移。

频谱带宽是频谱关于质心的二阶中心矩，即频谱分布的「扩散」宽度，衡量了频谱能量围绕质心的集中程度。带宽越窄说明能量越集中，越宽则能量分布越分散。

频谱平坦度，又称Wiener熵，定义为频谱的几何平均值与算术平均值的比值。该指标取值范围为0到1，越接近1表示频谱越平坦，越接近噪声特性；越接近0表示频谱越尖锐，越接近纯音特性。AI合成语音的频谱平坦度分布通常与真实语音存在差异——部分合成算法在特定频段会产生额外的平坦噪声。

频谱滚降频率是指频谱累计能量达到总能量某一指定比例（通常为85%）时的频率值，反映了信号频谱能量的集中程度——滚降频率越高，说明能量更多地分布在高频区域。该特征对区分不同录音设备和语音编码格式也十分有效。

频谱对比度将频谱按倍频程划分为7个子带，在每个子带内分别计算峰值能量和谷值能量的差值（以dB为单位），反映了频谱在各子带内的动态范围。这一特征能够捕获真实语音中自然的谐波结构——真实人声由于声带振动的准周期性，频谱具有清晰的谐波峰谷结构；而合成语音在某些频段的谐波结构可能被模糊化或过度强化，导致对比度的统计差异。

以上五类频谱特征在时间轴上逐帧计算后，对每类特征的时域序列分别取均值和标准差，加上7个子带频谱对比度的14个统计量，合计提供22维频谱域特征。

#### 3.1.3 基频特征

基频，即声带振动的基本频率，是决定语音音高的物理量，也是语音韵律特征中最为核心的参数。真实人声的基频变化具有丰富的微观动态特性——声带的生理特性决定了F0不可能是绝对稳定的，每一周期的声带振动在频率和幅度上都会存在微小的随机波动，这种波动在语音学中被称为Jitter（频率微扰）和Shimmer（幅度微扰）。相比之下，AI合成语音的F0轨迹往往由算法预测和插值生成，呈现出过度平滑的特点，缺少真实人声中固有的生理性随机抖动。

本系统采用PYIN算法进行基频追踪。PYIN是YIN算法的概率改进版，它通过多假设跟踪和隐马尔可夫模型平滑，在噪声环境下也能获得比传统自相关法更为鲁棒的F0估计。算法在50Hz至2093Hz范围内搜索基频候选，并对每一帧给出是否为浊音帧的判断。

在获得F0轨迹后，系统仅对标记为浊音的帧进行统计分析，提取F0的均值、标准差、最小值、最大值、极差（最大值减最小值）、中位数和Jitter共7个统计量。其中Jitter的计算方式为相邻浊音帧间F0值之差的绝对值的平均值，反映了基频轨迹的短期不稳定性。此外，系统还统计了浊音帧占总帧数的比例，即浊音率，用于衡量语音的周期性程度。TTS语音由于缺乏自然的声门脉冲不规则性，其F0标准差和Jitter值通常显著低于真实语音，而部分拼接式合成的语音则可能在F0轨迹上出现不自然的跳变，无论哪种异常模式都能通过上述统计量得到有效的数值表征。

#### 3.1.4 时域特征

过零率是指信号在一个分析帧内穿越零电平的次数，是语音信号处理中最简单也最经典的特征之一。过零率与信号的频率成分直接相关——清辅音由于以高频噪声为主，过零率高；元音由于以低频周期性信号为主，过零率低。将过零率在整个音频时长上的均值和标准差纳入特征向量，可以粗略反映语音中清浊音段的占比和交替模式。AI合成语音在清辅音的噪声生成和清浊音过渡方面可能与真实语音存在差异，这些差异会在过零率的统计量上有所体现。

短时能量，即均方根能量，反映了语音信号的响度变化。系统逐帧计算RMS能量，并提取其均值、标准差、四分位间距、第25百分位数和第75百分位数共5个统计量。真实人声的能量分布受呼吸、情绪和表达习惯的影响，呈现出自然的波动模式；而AI合成语音的能量包络往往更加规整平滑，RMS的方差和四分位间距可能低于真实语音。

#### 3.1.5 色度特征

色度特征源自音乐信息检索领域，将频谱映射到12个半音音级（C, C#, D, ..., B），反映信号在不同音高类别上的能量分布。虽然语音通常不具有固定的音乐调性，但色度特征能够以紧凑的12维表征捕获语音的谐波结构和音色信息。真实人声由于声道共振的物理特性，其谐波能量分布与合成语音存在细微差异，色度特征的统计量能够捕捉这种差异。系统对12个色度维度的时域序列分别取均值和标准差，得到24维色度特征。

#### 3.1.6 高频能量比

高频能量比是将信号频谱中4kHz以上部分的能量除以总能量得到的比值。选择4kHz作为分界的原因在于：一方面，语音的主要信息能量集中在4kHz以下，4kHz以上的能量主要来自摩擦音的高频噪声和气声；另一方面，不同的TTS系统在生成高频成分时的策略各异——部分系统使用带限的声码器导致高频能量不足，部分系统则在高频段引入额外的建模噪声导致高频能量异常。提取高频能量比在整个音频时长上的均值和标准差共2维特征，能够从宏观层面反映信号的高频能量分布特性。

### 3.2 特征向量汇总

综合以上各类特征，本系统最终构建了一个183维的特征向量，其构成如下表所示：

| 特征类别 | 特征维度数 | 说明 |
|---------|-----------|------|
| MFCC统计量 | 40 | 20维MFCC的均值与标准差 |
| MFCC Delta统计量 | 40 | 一阶差分的均值与标准差 |
| MFCC Delta-Delta统计量 | 40 | 二阶差分的均值与标准差 |
| 频谱质心 | 2 | 均值与标准差 |
| 频谱带宽 | 2 | 均值与标准差 |
| 频谱平坦度 | 2 | 均值与标准差 |
| 频谱滚降 | 2 | 均值与标准差 |
| 频谱对比度 | 14 | 7个子带的均值与标准差 |
| 过零率 | 2 | 均值与标准差 |
| RMS能量 | 5 | 均值、标准差、第25/75百分位数、极差 |
| F0统计量 | 7 | 均值、标准差、最小值、最大值、极差、中位数、Jitter |
| 浊音率 | 1 | 浊音帧占比 |
| 色度特征 | 24 | 12个音级的均值与标准差 |
| 高频能量比 | 2 | 均值与标准差 |
| **合计** | **183** | |

### 3.3 分类器理论基础

#### 3.3.1 支持向量机

支持向量机（SVM）是一种基于统计学习理论和结构风险最小化原则的二分类模型。其核心思想是：在特征空间中寻找一个最优分类超平面，使得该超平面到两类样本的最近点（即支持向量）之间的几何间隔最大化。由于最大化间隔等价于最小化模型的结构风险，SVM天然具有较好的泛化能力。

对于线性不可分的数据，SVM通过引入核函数技巧，将原始特征空间隐式地映射到一个更高维的再生核希尔伯特空间，使得数据在该高维空间中变得线性可分，而无需显式计算高维映射。本系统选用径向基函数（RBF）作为核函数，其形式为 K(x, y) = exp(-γ‖x - y‖²)。RBF核具有两个重要优势：一是通过单一参数γ控制核的宽度，模型调优相对简单；二是RBF核是一个通用核，理论上能够以任意精度逼近任意连续函数所定义的决策边界。

本系统的SVM分类器设置惩罚参数C=10，核系数gamma设为scale模式（默认值为1/(n_features × var(X))）。较大的C值意味着模型对训练数据的误分类惩罚更重，决策边界更紧贴支持向量。此外，SVM开启了概率估计功能，通过Platt缩放方法将SVM的决策函数输出值校准为后验概率，使得最终可以输出直观的置信度分数。

#### 3.3.2 随机森林

随机森林是一种基于Bagging策略的集成学习方法，通过构建多棵决策树并对其预测结果进行多数投票或概率平均来得到最终分类。每棵决策树的训练数据是从原始训练集中通过Bootstrap自助采样得到的，同时在每个节点分裂时，从全部特征中随机选取一个子集（大小为√d，其中d为总特征维数）作为候选分裂特征。这种双重随机性——样本随机和特征随机——有效降低了个体决策树之间的相关性，使得集成的方差大幅降低，从而显著提升了模型的泛化性能。

随机森林的另一大优势在于对特征间交互和高阶非线性关系的天然适应能力。与SVM需要显式指定核函数不同，随机森林通过树的分裂隐式地学习特征之间的条件依赖关系。此外，随机森林对噪声和离群点具有一定的鲁棒性，因为单个异常点的干扰往往会被其他树的投票所淹没。

本系统的随机森林配置为200棵决策树，最大深度限制为15层以防止过拟合，节点分裂的最小样本数设为5，叶节点的最小样本数设为2。这些超参数的设置综合考虑了训练样本规模（794条）和特征维度（183维），在模型的表达能力和泛化能力之间寻求平衡。

#### 3.3.3 逻辑回归

逻辑回归虽然名称中包含「回归」，但实际上是一种广义线性分类模型。它在线性组合加权特征的基础上，通过Sigmoid函数将实数值映射到0到1之间，从而输出样本属于正类的概率估计。模型的决策边界是特征空间中的一个超平面，在超平面两侧分别预测为不同类别。

逻辑回归的最大优势在于其简单性和可解释性。模型的权重系数可以直接反映每个特征对分类决策的贡献方向和强度，这对于理解和分析哪些声学特征在真伪判别中起到关键作用具有重要价值。此外，逻辑回归的训练过程使用凸损失函数，能够确保收敛到全局最优解，不存在局部最优问题。

在本实验中，逻辑回归被选作基准模型——如果逻辑回归已经能够取得很高的分类准确率，说明真实语音和合成语音在特征空间中高度线性可分，这本身就是对特征设计有效性的一种验证。本系统配置的逻辑回归使用L2正则化（惩罚系数C=1.0），通过惩罚权重的平方和来抑制过拟合，最大优化迭代次数设为2000以确保收敛。

---

## 4 系统设计与实现

### 4.1 系统整体架构

本系统采用模块化的设计思想，将检测流程中的各个环节解耦为独立的Python模块，各模块之间通过清晰的接口进行数据传递。系统的设计遵循从数据准备、特征提取到模型训练、评估再到应用部署的完整机器学习项目流程。

从宏观角度看，系统分为离线训练和在线推理两条主线。离线训练阶段需要完成数据准备、特征提取、模型训练与评估、模型持久化等步骤。在线推理阶段则加载预训练模型，对新输入的音频进行特征提取和分类预测。两条主线在特征提取环节共用完全相同的代码路径，保证了训练态和推理态特征的一致性。

从工程实现角度看，核心代码组织为三个层次。底层是`features.py`特征提取模块和`classifier.py`分类器模块，它们提供了最基础的算法实现。中间层是`detector.py`检测器模块，它封装了底层模块的调用逻辑，对外提供统一的训练、预测和评估接口。顶层是命令行脚本和Web应用，分别为`train.py`训练脚本、`analyze.py`分析脚本、`generate_fake.py`伪造语音生成脚本、`demo.py` Web演示应用等，它们面向最终用户提供可直接使用的功能入口。

### 4.2 数据集构建

#### 4.2.1 真实语音数据的获取与处理

真实语音数据来源于AISHELL-3开源中文普通话语音数据集。AISHELL-3是一个大规模、多说话人的中文语音语料库，由218名来自中国不同口音区域的母语普通话说话人参与录制，总时长超过85小时。该数据集的录音在专业录音棚环境中完成，使用高保真麦克风设备，采样率为44.1kHz，量化位深为16bit，信噪比高，音频质量纯净。数据集的内容覆盖了智能家居、语音助手、导航指令等多个应用领域，文本类型丰富多样，韵律变化自然。

在数据处理环节，首先将原始44.1kHz的音频降采样至16kHz。选择16kHz作为统一采样率的依据是：语音信号的主要信息集中在8kHz以下，根据奈奎斯特采样定理，16kHz的采样率已足以无损地保留这一频段的所有信息，同时相比44.1kHz显著降低了计算负担。降采样后的音频被转换为单声道，以消除立体声通道之间可能存在的无关变异。然后从整个数据集中随机选取500条语音作为本项目的真实语音来源，其中400条分配至训练集，100条分配至测试集。

#### 4.2.2 AI伪造语音的生成策略

AI伪造语音通过Microsoft Edge TTS服务生成。Edge TTS是微软提供的云端文本转语音服务，其底层基于微软在神经TTS领域的前沿研究成果，支持超过100种语言和方言的数百种自然发音人。相比传统的拼接合成和统计参数合成，Edge TTS使用Transformer等深度神经网络建模，合成的语音在自然度和表现力方面达到了行业一流水平。

为了确保合成语音的多样性，避免模型仅仅学会识别某一特定音色或语速下的模式，本系统设计了三维度的变化策略。在音色维度上，遴选了14种中文相关音色，包括6种普通话音色（男女声各3种）、3种粤语音色（男女声均有）、3种台湾国语音色以及2种带有辽宁和陕西方言特色的普通话变体音色，覆盖了中国主要的中文使用区域。在韵律维度上，设计了11组语音效果预设参数，分别从语速、音高和音量三个子维度进行扰动：语速从减慢20%到加快30%不等，音高在-8Hz到+10Hz之间调整，音量在-10%到+20%之间浮动，11组预设覆盖了这些参数的典型组合。在内容维度上，准备了55条中文文本，涵盖新闻播报、日常对话、科技说明、文学叙事、商务交流、数字日期等六大类场景，文本的句长、语体和用词风格各不相同。三维度的笛卡尔积提供了8470种可能的音色-效果-文本组合，从中随机抽取394条和99条分别作为训练集和测试集的伪造语音样本，确保训练集和测试集之间不存在完全相同的三要素组合。

所有通过Edge TTS生成的MP3格式音频在后处理环节被统一转换为16kHz单声道PCM_16编码的WAV格式。转换过程中，首先使用soundfile库读取MP3文件，将立体声转换为单声道，然后使用librosa的重采样函数将音频数据转换为16kHz采样率，最后将浮点采样值量化到16位有符号整数范围（-32768至32767）并以PCM_16格式写入WAV文件。

#### 4.2.3 数据集汇总

| 数据集 | 真实语音数 | 伪造语音数 | 总样本数 | 占比 |
|--------|-----------|-----------|---------|------|
| 训练集 | 400 | 394 | 794 | 79.96% |
| 测试集 | 100 | 99 | 199 | 20.04% |
| 合计 | 500 | 493 | 993 | 100% |

训练集与测试集的划分遵循分层抽样原则，两个集合中的真实与伪造样本比例均约为1:1（训练集约50.4%:49.6%，测试集约50.3%:49.7%），避免了类别不平衡对模型评估带来的干扰。两类样本在训练集和测试集中的数量均比较接近，为公平比较不同模型性能提供了合理的数据基础。

### 4.3 特征提取的具体实现

特征提取模块`features.py`实现了从原始音频到183维特征向量的完整转换管线。函数`extract_features_from_file()`作为模块的对外入口，接受音频文件路径作为输入，内部调用librosa库完成音频加载和预处理，然后将波形数据传递给核心函数`extract_features()`进行实际的特征计算。

音频加载与预处理的具体步骤如下。第一步，使用librosa的load函数将音频文件加载为浮点数时间序列，通过参数指定目标采样率16000Hz和单声道模式。第二步，使用librosa的effects.trim函数去除首尾静音段，该函数以20dB为阈值，在信号幅度低于此阈值的连续段视为静音进行裁剪。第三步，进行时长判断：如果剩余有效音频长度不足0.5秒（即少于8000个采样点），则判定该音频为无效样本并返回None；如果剩余长度超过10秒（160000个采样点），则从音频中心位置截取10秒片段，这样既避免了过长音频的计算开销，又保留了音频中最具代表性的中段内容。选择10秒作为最大时长是基于以下考量：大多数语音样本的核心信息承载在数秒之内，更长的音频中特征统计量的稳定性虽有所提升，但边际增益递减，且大幅增加了I/O和计算开销。

核心特征计算函数`extract_features()`接受预处理后的波形数据y和采样率sr，返回一个包含所有183个特征的Python字典。函数首先初始化一个空字典，然后按顺序调用各类特征的计算函数。MFCC的提取使用librosa.feature.mfcc函数，参数设置为n_mfcc=20，FFT窗长2048点，帧移256点。对返回的20×T维MFCC矩阵按行（即每个系数维）分别计算均值和标准差，键名格式为mfcc_0_mean/mfcc_0_std至mfcc_19_mean/mfcc_19_std。Delta和Delta-Delta使用librosa.feature.delta函数对MFCC矩阵沿时间轴分别进行一阶和二阶差分计算，再进行同样的均值-标准差统计。频谱特征的提取分别使用librosa的spectral_centroid、spectral_bandwidth、spectral_flatness、spectral_rolloff函数和spectral_contrast函数，返回各自的逐帧特征序列后进行均值-标准差统计。过零率使用librosa.feature.zero_crossing_rate，RMS能量使用librosa.feature.rms。F0的提取使用librosa.pyin函数，频率搜索范围设定为C2（约65Hz）到C7（约2093Hz），该范围完全覆盖了成人语音的基频区间。PYIN函数返回三个数组：基频值数组、浊音标志数组和浊音概率数组。系统仅对浊音标志为True的帧的基频值进行统计。色度特征使用librosa.feature.chroma_stft函数提取。高频能量比的计算最为底层：先调用librosa.stft计算短时傅里叶变换的幅度谱，再使用librosa.fft_frequencies获取各频段的中心频率，随后计算每个时间帧中4kHz以上频段的能量占比，最后对该比例序列取均值和标准差。

辅助函数`_stats()`被设计为接受一个一维numpy数组和一个名称前缀，自动返回{name_mean, name_std}的键值对，这一设计消除了大量重复的均值-标准差计算代码。函数`features_to_array()`则负责将特征字典列表转换为机器学习算法所需的二维数值矩阵——它首先从第一个特征字典中提取排序后的键名列表作为列索引，然后逐行填入对应键的特征值，对缺失的键填入0.0。

### 4.4 模型训练的工程实现

分类器模块`classifier.py`封装了Scikit-learn生态中模型创建、训练、评估和持久化的完整流程。字典`CLASSIFIERS`以字符串键名映射到各自的工厂函数，使得可以通过简单的参数传递在不同分类器之间切换。

训练函数`train_classifier()`的执行流程如下。第一步，使用StandardScaler对特征矩阵进行Z-score标准化，将每个特征缩放至均值为0、方差为1的分布。标准化是使用SVM和逻辑回归等基于距离或梯度的模型的必要前置步骤——如果不做标准化，数值范围大的特征（如频谱质心可达数千Hz）将在决策函数中不恰当地主导数值范围小的特征（如频谱平坦度在0到1之间），导致模型性能下降。第二步，创建指定类型的分类器实例。第三步，构建分层K折交叉验证器StratifiedKFold，折数取参数cv_folds与最少类别样本数中的较小值，以避免某一折中类别样本数过少甚至为空的情况。分层抽样保证了每一折中真实和伪造样本的比例与原始训练集一致，使得交叉验证的评估结果更加稳健可靠。第四步，使用cross_validate函数执行交叉验证，同时记录测试集和训练集上的accuracy、precision、recall、f1和roc_auc五项指标。第五步，在全体训练数据上训练最终模型。函数返回训练好的分类器对象和标准化器对象。

模型评估函数`evaluate_classifier()`在给定的测试数据上计算分类报告、混淆矩阵和ROC AUC。分类报告包含每个类别的精确率（预测为正类中实际为正类的比例）、召回率（实际为正类中被正确预测的比例）和F1分数（精确率与召回率的调和平均），这些指标能够从不同侧面衡量模型的分类质量。混淆矩阵以2×2表格的形式呈现真阳性、假阳性、假阴性和真阳性的具体数量，直观展示分类错误的模式。ROC AUC即受试者工作特征曲线下的面积，取值范围在0.5（随机猜测）到1.0（完美分类）之间，是衡量模型区分能力的综合性指标，且不受分类阈值选择的影响。

模型持久化采用joblib库的序列化机制，将分类器对象、标准化器对象和特征名称列表打包为一个字典后写入磁盘。由于Scikit-learn的模型对象实现了标准的Python序列化接口，joblib可以高效地处理其中包含的大型numpy数组。在加载模型时，同样使用joblib反序列化读取整个字典，然后将三个组件分别赋值给检测器对象的对应属性。

### 4.5 检测器API设计

`detector.py`中的`AIVoiceDetector`类是系统的高层抽象，设计和封装遵循了面向对象的最佳实践，为上层调用者屏蔽了特征提取、标准化和分类预测的底层细节。类的完整使用周期包括三个步骤：首先通过构造函数指定分类器方法创建检测器对象，接着调用train方法在训练数据目录上进行训练（或调用load方法加载预训练模型），之后即可使用predict方法对单个音频文件进行预测或使用evaluate方法在测试集上进行批量评估。

predict方法的实现逻辑清晰简洁：首先调用特征提取函数获取音频的特征字典，然后将特征字典转换为与训练时特征顺序一致的numpy数组，接着使用训练阶段保存的标准化器对特征进行相同的Z-score变换，最后调用分类器的predict和predict_proba方法分别获取类别预测和概率估计。返回的结果字典包含了人类可读的标签（Real或Fake）、分类置信度、两类别的概率、以及原始特征字典，为上层应用的多样需求提供了充足的信息。

### 4.6 Web演示应用的实现

Web演示应用基于Flask轻量级Web框架构建，提供了完整的浏览器端交互体验。前端页面采用单文件HTML内嵌CSS和JavaScript的方式实现，无需任何外部依赖或构建工具，保证了应用的开箱即用性。

前端界面设计遵循了现代化UI美学的原则，采用深色主题和渐变背景，上传区域、结果卡片、录音按钮等交互元素均具有视觉反馈的动效设计。两种交互模式通过顶部的选项卡切换。文件上传模式下，用户可以将音频文件拖拽到指定区域或点击选择文件，支持浏览器原生支持的所有音频格式。录音检测模式下，应用通过Web Audio API访问用户的麦克风设备，使用AudioContext以16kHz采样率捕获原始PCM音频流，利用ScriptProcessorNode在录音过程中实时获取音频数据并进行波形可视化展示。录音完成后，JavaScript端的WAV编码器将Float32 PCM采样数据手动编码为标准的WAV文件格式（44字节文件头 + PCM数据体），生成可在后端直接处理的Blob对象。

后端的predict路由接收用户提交的音频文件，将其保存为临时文件，调用检测器的predict方法获取分类结果，同时生成一张包含波形、Mel频谱图、F0基频轨迹和频谱质心/平坦度曲线的综合分析图像，图像经Base64编码后嵌入JSON响应返回前端。前端收到结果后，以卡片形式动画展示真/伪判别标签、置信度百分比、双色置信度条以及详细的两类概率数值，并提供音频分析图像供进一步查看。

---

## 5 实验结果与分析

### 5.1 交叉验证结果

在模型训练阶段，三种分类器在794条训练数据上进行了5折分层交叉验证。由于数据集中的类别比例大致均衡（400真实 vs 394伪造），各折的类别分布也保持了良好的一致性，保证了交叉验证结果的可靠性。

对于SVM分类器，由于RBF核的非线性映射能力和较大的C值（C=10），模型能够学习到较为精细的决策边界。交叉验证中所有指标均显示出良好的稳定性，各折之间的分数波动很小，说明模型对训练集的不同划分方式不敏感，泛化性能稳定。

对于随机森林分类器，200棵决策树通过集成平均消除了单棵树的方差，200的深度限制（15层）为模型的复杂度设置了合理的上限。由于随机森林天然具有对特征的随机子采样机制，在特征维度较高（183维）的场景下依然保持了良好的泛化性。

对于逻辑回归分类器，作为最简洁的线性模型，其在交叉验证中也表现出色，这初步暗示了真实和伪造语音在特征空间中可能具有良好的线性可分性。L2正则化通过惩罚过大的权重系数起到了约束模型复杂度的作用，2000次最大迭代次数确保了在大规模特征矩阵下优化过程的充分收敛。

### 5.2 测试集评估结果

在独立测试集（100条真实语音和99条伪造语音，共计199条）上的最终评估结果显示，三种分类器全部实现了完美的分类性能。

SVM模型在测试集上实现了100%的准确率，所有199个测试样本全部正确分类，没有出现任何假阳性（将真实语音误判为伪造）或假阴性（将伪造语音误判为真实）的错误。精确率和召回率在所有类别上均为100%，宏平均和加权平均的各指标也全部为100%。ROC曲线完全贴合左上角，AUC值为1.0000。混淆矩阵为对角矩阵：[[100, 0], [0, 99]]。

随机森林模型同样获得了完全的100%准确率。全部100条真实语音被正确分类为Real，全部99条伪造语音被正确分类为Fake。ROC AUC为1.0000。这一结果说明200棵决策树的集成学习充分发挥了随机森林模型在中等规模特征数据上的分类能力，特征和样本的双重随机性没有对最终的决策一致性造成任何负面影响。

逻辑回归模型也在199条的测试集上取得了100%准确率，ROC AUC为1.0000。线性模型能达到与非线性模型同等的完美性能这一事实，具有重要的分析意义：它直接证明了在183维特征空间中，真实语音样本和伪造语音样本位于一个可以被超平面完全分隔的分布区域，两类之间不存在任何混叠或交叉——即特征空间是线性完全可分的。

### 5.3 结果综合分析

三种不同复杂度的分类器——从最简单的线性模型逻辑回归到非线性核方法的SVM再到集成学习的随机森林——全部达成100%测试准确率，这一结果值得从多个角度进行深入分析。

首先，从特征工程的视角来看，183维特征向量的设计是成功的。特征不仅覆盖了语音信号的多个互补表示域，而且每类特征都通过均值和标准差的统计形式将变长序列压缩为定长表征，同时保留了集中趋势和离散程度的关键信息。特别是F0相关的Jitter特征和浊音率特征，以及频谱平坦度和高频能量比，这些特征的加入使得特征向量能够捕获真实语音和合成语音在最根本的声学层面上的差异。逻辑回归的完美分类成绩直接验证了这些特征在该二分类任务上的有效性——好的特征设计使得简单的线性模型也能达到与复杂非线性模型相当的性能。

其次，从语音合成的视角来看，实验结果也揭示了Edge TTS这一代TTS引擎与真实人声之间存在的系统性声学差异。在MFCC维度上，TTS语音的倒谱系数方差系统性偏小，说明其声道参数的变化范围比真实人声更为受限。在F0维度上，TTS语音的轨迹过度平滑，F0标准差和Jitter显著低于真实语音。在频谱维度上，TTS语音的高频段能量分布模式与真实语音不同，频谱对比度在各子带上的表现也存在差异。这些差异虽然在单一声学维度上可能不够显著，但当183维特征从多个维度同时刻画时，综合效应就足以形成完全可分的高维特征分布。

再次，从数据构建的视角来看，虽然为了增强伪造语音的多样性而设计了14种音色、11组效果参数和55条文本的多维度变化，但这些变化全部位于Edge TTS一个TTS引擎的内部。也就是说，所有伪造语音样本共享相同的底层合成管道——相同的文本前端处理、相同的声学模型架构、相同的神经声码器。这一共同的底层管道在语音中留下了系统性的「指纹」，而183维特征设计恰好捕获了这些指纹。这也意味着，在当前实验中表现优异的模型在面对一个使用完全不同的合成架构（如HiFi-GAN声码器寄生的VITS模型）生成的语音时，能否保持同等性能是一个需要进一步验证的开放问题。

最后，对测试集100%的准确率虽然值得肯定，但也应当保持审慎的态度。199条测试样本的规模对于最终结论的统计显著性来说是足够的，但数据集来源和构成的特定性使得我们不能将这一性能过度外推。在实际部署中，检测系统将面对TTS引擎的持续更新迭代、多种编码和传输引入的失真、背景噪声和混响等环境因素、以及可能的对抗规避策略。这些现实挑战对于基于表面声学特征的传统方法来说可能构成严峻考验，也可能需要引入更强大的深度特征学习和领域自适应技术来应对。

### 5.4 系统的局限性与改进方向

尽管本系统在给定测试集上取得了优异的实验结果，但仍存在以下局限性值得在后续工作中关注和改进。

第一，TTS引擎覆盖面的局限性。目前伪造语音仅来自Microsoft Edge TTS一种合成引擎。在实际的网络环境中，诈骗者可能使用各种不同的合成工具，包括但不限于开源项目GPT-SoVITS、Fish-Speech、CosyVoice、ChatTTS、XTTS等。不同的TTS系统具有不同的声学建模方式和生成特性，在一种TTS引擎上训练良好的检测器可能无法有效泛化到其他引擎。后续工作应考虑构建多引擎多模型来源的伪造语音数据集，覆盖参数合成、拼接合成、自回归神经声码器、基于流的模型、扩散模型和GAN声码器等多种生成范式，以训练具备跨引擎泛化能力的检测模型。

第二，信道鲁棒性的不足。当前的训练和测试数据都是在理想的数字域条件下获取和生成的——真实语音来自录音棚环境，伪造语音在生成后直接保存为无损WAV。然而在实际应用场景中，待检测的语音可能经历了复杂的传输和处理链路：VoIP通话引入了窄带编解码失真和丢包补偿伪影，社交媒体平台的音频上传可能触发了压缩转码，嘈杂环境下的录音叠加了背景噪声和房间混响，录音设备的频率响应也可能导致频谱的线性或非线性畸变。这些信道效应会掩盖或改变部分原始声学特征，进而影响检测性能。

第三，跨语言泛化能力未验证。本系统的数据集完全由中文普通话和相关方言的语音构成，对于英语、日语、韩语等其他语种的语音检测性能未知。不同语言的语音在音素库存、声调系统、韵律节奏等方面存在显著差异，这些差异可能与合成算法引入的差异产生复杂的相互作用。后续工作可在多语言数据集上验证系统的跨语言迁移性能。

第四，对抗鲁棒性缺失。研究表明，通过在语音信号上叠加精心设计的微小扰动，即可使得基于机器学习的检测模型做出错误判断，而人耳几乎不会察觉这种扰动。本系统未进行任何对抗训练或鲁棒性加固，在面对有针对性的对抗规避时可能表现出脆弱性。

第五，特征维度与计算效率的平衡。183维特征虽然在当前的中等规模数据集上运行良好，但对于大规模实时检测的场景——例如电信运营商的通话流式检测——特征提取的计算开销（特别是PYIN算法的F0追踪和多次FFT）可能会成为吞吐量瓶颈。后续可研究特征选择或特征降维方法，在不显著牺牲检测精度的前提下减少计算负担。

---

## 6 结论

本课题围绕AI伪造语音检测这一具有现实意义的研究任务，设计并实现了一套从数据采集、特征提取、模型训练到Web部署的完整检测系统。系统从音频信号中提取了涵盖倒谱域、频谱域、时域和韵律维度的183维声学特征，并基于SVM、随机森林和逻辑回归三种经典机器学习算法构建了分类检测模型。在由500条AISHELL-3真实语音和493条Edge TTS合成语音组成的数据集上，三种模型在独立测试集上均达到了100%的分类准确率，验证了精心设计的传统信号处理特征在当前主流TTS引擎上的优秀鉴别能力。此外，系统还提供了一个基于Web浏览器的交互式演示应用，支持文件上传和实时录音两种检测模式，形成了可实际使用的AI语音鉴别工具原型。

本课题的实践表明，在AI伪造语音检测任务中，传统信号处理特征与经典机器学习方法的结合是一条兼具高效性、可解释性和工程可行性的技术路线。但同时也需要清醒认识到，面对日益多样化的合成方法和日趋逼真的合成质量，以及复杂多变的实际部署环境，当前基于单引擎、单语言和干净条件下的实验结果距离真正的实用化仍有差距。后续工作需要在跨引擎泛化、信道鲁棒性、实时性优化以及对抗防御等方向上进行深入探索，以实现更加健壮和普适的AI伪造语音检测能力。

---

## 附录：系统源代码

### 附录A `src/__init__.py` —— 模块入口

```python
from .detector import AIVoiceDetector
from .features import extract_features, extract_features_from_file
from .classifier import create_classifier, train_classifier, evaluate_classifier

__all__ = [
    'AIVoiceDetector',
    'extract_features',
    'extract_features_from_file',
    'create_classifier',
    'train_classifier',
    'evaluate_classifier',
]
```

### 附录B `src/features.py` —— 特征提取模块

```python
"""
Feature extraction for AI fake voice detection.

Extracts traditional signal processing features that capture differences
between real human speech and AI-generated/synthesized speech:
  - MFCC (Mel-frequency cepstral coefficients) + deltas
  - Spectral features (centroid, bandwidth, flatness, rolloff, contrast)
  - Zero-crossing rate
  - Short-time energy (RMS)
  - Fundamental frequency (F0) statistics
  - Chroma features
"""

import warnings
import numpy as np
from scipy import stats
import librosa


def extract_features_from_file(audio_path, sr=16000, n_mfcc=20, max_duration=10.0):
    """Load an audio file and extract a fixed-length feature vector.

    Args:
        audio_path: Path to the audio file.
        sr: Target sample rate (Hz).
        n_mfcc: Number of MFCC coefficients.
        max_duration: Maximum duration in seconds to analyze (takes center segment).

    Returns:
        dict of feature_name -> float, or None if the file is unusable.
    """
    try:
        y, sr = librosa.load(audio_path, sr=sr, mono=True)
    except Exception:
        return None

    # Trim leading/trailing silence
    y, _ = librosa.effects.trim(y, top_db=20)

    if len(y) < sr * 0.5:
        return None

    # For long files, take a center segment
    max_samples = int(max_duration * sr)
    if len(y) > max_samples:
        start = (len(y) - max_samples) // 2
        y = y[start:start + max_samples]

    return extract_features(y, sr, n_mfcc)


def extract_features(y, sr, n_mfcc=20):
    """Extract all features from a pre-loaded audio array.

    Args:
        y: Audio time series (1-D numpy array).
        sr: Sample rate.
        n_mfcc: Number of MFCC coefficients.

    Returns:
        dict of feature_name -> float.
    """
    features = {}

    # --- MFCC + Delta + Delta-Delta ---
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    mfcc_delta = librosa.feature.delta(mfcc)
    mfcc_delta2 = librosa.feature.delta(mfcc, order=2)

    for name, feat in [('mfcc', mfcc), ('mfcc_delta', mfcc_delta), ('mfcc_delta2', mfcc_delta2)]:
        for i in range(n_mfcc):
            features.update(_stats(feat[i], f'{name}_{i}'))

    # --- Spectral features ---
    features.update(_stats(
        librosa.feature.spectral_centroid(y=y, sr=sr)[0], 'spectral_centroid'))
    features.update(_stats(
        librosa.feature.spectral_bandwidth(y=y, sr=sr)[0], 'spectral_bandwidth'))
    features.update(_stats(
        librosa.feature.spectral_flatness(y=y)[0], 'spectral_flatness'))
    features.update(_stats(
        librosa.feature.spectral_rolloff(y=y, sr=sr)[0], 'spectral_rolloff'))

    # Spectral contrast (7 bands)
    spectral_contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
    for i in range(spectral_contrast.shape[0]):
        features.update(_stats(spectral_contrast[i], f'spectral_contrast_{i}'))

    # --- Zero-crossing rate ---
    features.update(_stats(librosa.feature.zero_crossing_rate(y)[0], 'zcr'))

    # --- RMS energy ---
    rms = librosa.feature.rms(y=y)[0]
    features.update(_stats(rms, 'rms'))

    # Additional energy statistics
    features['rms_range'] = float(np.max(rms) - np.min(rms))
    features['rms_q25'] = float(np.percentile(rms, 25))
    features['rms_q75'] = float(np.percentile(rms, 75))

    # --- Pitch (F0) via PYIN ---
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        f0, voiced_flag, _ = librosa.pyin(
            y, fmin=librosa.note_to_hz('C2'),
            fmax=librosa.note_to_hz('C7'), sr=sr
        )

    f0_voiced = f0[voiced_flag] if voiced_flag is not None and np.any(voiced_flag) else np.array([])

    if len(f0_voiced) > 0:
        features['f0_mean'] = float(np.mean(f0_voiced))
        features['f0_std'] = float(np.std(f0_voiced))
        features['f0_min'] = float(np.min(f0_voiced))
        features['f0_max'] = float(np.max(f0_voiced))
        features['f0_range'] = features['f0_max'] - features['f0_min']
        features['f0_median'] = float(np.median(f0_voiced))
        if len(f0_voiced) > 1:
            features['f0_jitter'] = float(np.mean(np.abs(np.diff(f0_voiced))))
        else:
            features['f0_jitter'] = 0.0
    else:
        for key in ['f0_mean', 'f0_std', 'f0_min', 'f0_max', 'f0_range', 'f0_median', 'f0_jitter']:
            features[key] = 0.0

    features['voiced_ratio'] = float(np.mean(voiced_flag)) if voiced_flag is not None else 0.0

    # --- Chroma features ---
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    for i in range(12):
        features.update(_stats(chroma[i], f'chroma_{i}'))

    # --- High-frequency energy ratio ---
    stft = np.abs(librosa.stft(y, n_fft=2048))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
    high_band = freqs > 4000
    total_energy = np.sum(stft, axis=0)
    high_energy = np.sum(stft[high_band], axis=0)
    with np.errstate(divide='ignore', invalid='ignore'):
        hf_ratio = np.where(total_energy > 0, high_energy / total_energy, 0)
    features.update(_stats(hf_ratio, 'hf_energy_ratio'))

    return features


def _stats(x, name):
    """Compute mean and std for a 1-D array, returning keyed dict entries."""
    return {
        f'{name}_mean': float(np.mean(x)),
        f'{name}_std': float(np.std(x)),
    }


def features_to_array(feature_dicts, feature_order=None):
    """Convert a list of feature dicts to a 2-D numpy array."""
    if feature_order is None:
        feature_order = sorted(feature_dicts[0].keys())
    X = np.array([[d.get(k, 0.0) for k in feature_order] for d in feature_dicts])
    return X, feature_order
```

### 附录C `src/classifier.py` —— 分类器模块

```python
"""
Classical ML classifiers for AI fake voice detection.

Provides SVM (RBF kernel), Random Forest, and Logistic Regression classifiers
with cross-validation, feature scaling, and model persistence.
"""

import os
import numpy as np
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import joblib


CLASSIFIERS = {
    'svm': lambda: SVC(kernel='rbf', C=10, gamma='scale', probability=True, random_state=42),
    'rf': lambda: RandomForestClassifier(
        n_estimators=200, max_depth=15, min_samples_split=5,
        min_samples_leaf=2, random_state=42, n_jobs=-1
    ),
    'lr': lambda: LogisticRegression(
        C=1.0, max_iter=2000, random_state=42
    ),
}


def create_classifier(method='svm'):
    """Create a classifier instance by name ('svm', 'rf', or 'lr')."""
    if method not in CLASSIFIERS:
        raise ValueError(f"Unknown classifier '{method}'. Choose from {list(CLASSIFIERS.keys())}.")
    return CLASSIFIERS[method]()


def train_classifier(X, y, method='svm', cv_folds=5, verbose=True):
    """Train a classifier with feature scaling and cross-validation.

    Args:
        X: Feature matrix (n_samples, n_features).
        y: Labels (0 = real, 1 = fake).
        method: Classifier name ('svm', 'rf', 'lr').
        cv_folds: Number of cross-validation folds.
        verbose: Print progress.

    Returns:
        (classifier, scaler, cv_results_dict)
    """
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    clf = create_classifier(method)

    # Cross-validation
    cv = StratifiedKFold(n_splits=min(cv_folds, min(np.bincount(y))), shuffle=True, random_state=42)
    cv_results = cross_validate(
        clf, X_scaled, y, cv=cv,
        scoring=['accuracy', 'precision', 'recall', 'f1', 'roc_auc'],
        return_train_score=True, n_jobs=-1
    )

    if verbose:
        print(f'\n{"="*50}')
        print(f'  Cross-validation results ({method.upper()}, {cv_folds}-fold)')
        print(f'{"="*50}')
        for metric in ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']:
            scores = cv_results[f'test_{metric}']
            print(f'  {metric:>12s}: {np.mean(scores):.4f} (+/- {np.std(scores):.4f})')

    # Train on full data
    clf.fit(X_scaled, y)

    return clf, scaler


def evaluate_classifier(clf, scaler, X, y, verbose=True):
    """Evaluate a trained classifier on a held-out test set."""
    X_scaled = scaler.transform(X)
    y_pred = clf.predict(X_scaled)
    y_proba = clf.predict_proba(X_scaled)[:, 1]

    if verbose:
        print(f'\n{"="*50}')
        print('  Test set evaluation')
        print(f'{"="*50}')
        print(classification_report(y, y_pred, target_names=['Real', 'Fake']))
        print('  Confusion Matrix:')
        print(confusion_matrix(y, y_pred))
        print(f'  ROC AUC: {roc_auc_score(y, y_proba):.4f}')

    return {
        'accuracy': float(np.mean(y_pred == y)),
        'roc_auc': float(roc_auc_score(y, y_proba)),
        'predictions': y_pred,
        'probabilities': y_proba,
    }


def save_model(clf, scaler, feature_names, path):
    """Persist classifier, scaler, and metadata to disk."""
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    joblib.dump({
        'classifier': clf,
        'scaler': scaler,
        'feature_names': feature_names,
    }, path)


def load_model(path):
    """Load a persisted model. Returns (classifier, scaler, feature_names)."""
    data = joblib.load(path)
    return data['classifier'], data['scaler'], data['feature_names']
```

### 附录D `src/detector.py` —— 检测器高层API

```python
"""
High-level API for AI fake voice detection.
"""

import os
import numpy as np
from .features import extract_features_from_file, features_to_array
from .classifier import create_classifier, train_classifier, save_model, load_model


class AIVoiceDetector:
    """AI fake voice detector using signal processing features + classical ML.

    Usage:
        detector = AIVoiceDetector(method='svm')
        detector.train('data/')           # data/real/ and data/fake/
        detector.save('model.pkl')
        result = detector.predict('test.wav')
        print(result['label'], result['confidence'])
    """

    def __init__(self, method='svm'):
        self.method = method
        self.clf = None
        self.scaler = None
        self.feature_names = None

    def train(self, data_dir, cv_folds=5, verbose=True):
        """Train from a directory with 'real/' and 'fake/' subdirectories.

        Args:
            data_dir: Path containing real/ and fake/ subdirectories with .wav files.
            cv_folds: Cross-validation folds.
            verbose: Print progress.
        """
        real_dir = os.path.join(data_dir, 'real')
        fake_dir = os.path.join(data_dir, 'fake')

        if not os.path.isdir(real_dir) or not os.path.isdir(fake_dir):
            raise FileNotFoundError(
                f"Expected '{real_dir}' and '{fake_dir}' directories.\n"
                "Organize your data as:\n"
                f"  {data_dir}/\n"
                f"  ├── real/    (genuine human speech)\n"
                f"  └── fake/    (AI-generated speech)"
            )

        real_files = find_audio_files(real_dir)
        fake_files = find_audio_files(fake_dir)

        if not real_files:
            raise ValueError(f"No audio files found in {real_dir}")
        if not fake_files:
            raise ValueError(f"No audio files found in {fake_dir}")

        if verbose:
            print(f'Loading {len(real_files)} real + {len(fake_files)} fake audio files...')

        # Extract features
        features = []
        labels = []

        for label, file_list in [(0, real_files), (1, fake_files)]:
            for i, fpath in enumerate(file_list):
                feats = extract_features_from_file(fpath)
                if feats is not None:
                    features.append(feats)
                    labels.append(label)
                if verbose and (i + 1) % 50 == 0:
                    print(f'  Processed {i + 1}/{len(file_list)} {"real" if label == 0 else "fake"} files...')

        if not features:
            raise RuntimeError('No valid features extracted. Check your audio files.')

        if verbose:
            print(f'Extracted features from {len(features)} files.')

        X, self.feature_names = features_to_array(features)
        y = np.array(labels)

        if verbose:
            n_real = int(np.sum(y == 0))
            n_fake = int(np.sum(y == 1))
            print(f'Feature matrix: {X.shape}, classes: real={n_real}, fake={n_fake}')

        self.clf, self.scaler = train_classifier(
            X, y, method=self.method, cv_folds=cv_folds, verbose=verbose
        )

        return self

    def predict(self, audio_path):
        """Classify a single audio file.

        Returns:
            dict with keys: label ('Real'/'Fake'), confidence (0-1), and raw features.
        """
        if self.clf is None:
            raise RuntimeError('Model not trained or loaded. Call train() or load() first.')

        feats = extract_features_from_file(audio_path)
        if feats is None:
            return {'label': 'Error', 'confidence': 0.0, 'error': 'Could not extract features'}

        X, _ = features_to_array([feats], self.feature_names)
        X_scaled = self.scaler.transform(X)

        proba = self.clf.predict_proba(X_scaled)[0]
        pred = int(self.clf.predict(X_scaled)[0])

        label = 'Fake' if pred == 1 else 'Real'
        confidence = float(proba[pred])

        return {
            'label': label,
            'confidence': round(confidence, 4),
            'real_probability': round(float(proba[0]), 4),
            'fake_probability': round(float(proba[1]), 4),
            'features': feats,
        }

    def predict_batch(self, audio_paths, verbose=True):
        """Classify multiple audio files. Returns a list of result dicts."""
        results = []
        for path in audio_paths:
            result = self.predict(path)
            result['file'] = path
            results.append(result)
            if verbose:
                print(f'  {os.path.basename(path):40s} -> {result["label"]:5s} '
                      f'(confidence: {result["confidence"]:.4f})')
        return results

    def evaluate(self, data_dir, verbose=True):
        """Evaluate on a held-out test set.

        Returns a dict with accuracy, precision, recall, f1, roc_auc, confusion matrix.
        """
        from .classifier import evaluate_classifier

        real_dir = os.path.join(data_dir, 'real')
        fake_dir = os.path.join(data_dir, 'fake')

        real_files = find_audio_files(real_dir)
        fake_files = find_audio_files(fake_dir)

        features = []
        labels = []

        for label, file_list in [(0, real_files), (1, fake_files)]:
            for fpath in file_list:
                feats = extract_features_from_file(fpath)
                if feats is not None:
                    features.append(feats)
                    labels.append(label)

        X, _ = features_to_array(features, self.feature_names)
        y = np.array(labels)

        return evaluate_classifier(self.clf, self.scaler, X, y, verbose=verbose)

    def save(self, path):
        """Save the trained model to disk."""
        if self.clf is None:
            raise RuntimeError('No trained model to save.')
        save_model(self.clf, self.scaler, self.feature_names, path)

    def load(self, path):
        """Load a trained model from disk."""
        self.clf, self.scaler, self.feature_names = load_model(path)
        return self


def find_audio_files(directory):
    """Recursively find audio files in a directory."""
    exts = {'.wav', '.flac', '.mp3', '.ogg', '.m4a'}
    files = []
    for root, _, fnames in os.walk(directory):
        for fname in sorted(fnames):
            if os.path.splitext(fname)[1].lower() in exts:
                files.append(os.path.join(root, fname))
    return files
```

### 附录E `train.py` —— 训练脚本

```python
#!/usr/bin/env python3
"""Train an AI fake voice detector.

Usage:
    python train.py --data-dir dataset/train --method svm --output model.pkl
    python train.py --data-dir dataset/train --test-dir dataset/test --method all --output models/model.pkl

The data directory must contain:
    data/
    ├── real/    (genuine human speech .wav files)
    └── fake/    (AI-generated speech .wav files)
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.detector import AIVoiceDetector


def main():
    parser = argparse.ArgumentParser(description='Train AI fake voice detector')
    parser.add_argument('--data-dir', required=True,
                        help='Training directory with real/ and fake/ subdirectories')
    parser.add_argument('--test-dir', default=None,
                        help='Optional test directory with real/ and fake/ subdirectories')
    parser.add_argument('--method', default='svm', choices=['svm', 'rf', 'lr', 'all'],
                        help='Classifier method (default: svm)')
    parser.add_argument('--output', default='model.pkl',
                        help='Output model path (default: model.pkl)')
    parser.add_argument('--cv', type=int, default=5,
                        help='Cross-validation folds (default: 5)')
    args = parser.parse_args()

    methods = ['svm', 'rf', 'lr'] if args.method == 'all' else [args.method]

    best_model = {'method': None, 'accuracy': 0, 'path': None}

    for method in methods:
        print(f'\n{"#"*60}')
        print(f'#  Training with {method.upper()}')
        print(f'{"#"*60}')

        detector = AIVoiceDetector(method=method)
        detector.train(args.data_dir, cv_folds=args.cv)

        if args.method == 'all':
            out_path = args.output.replace('.pkl', f'_{method}.pkl')
        else:
            out_path = args.output

        detector.save(out_path)
        print(f'Model saved to: {out_path}')

        # Evaluate on test set if provided
        if args.test_dir and os.path.isdir(args.test_dir):
            print(f'\n--- Test set evaluation ({method.upper()}) ---')
            metrics = detector.evaluate(args.test_dir)

            if metrics['accuracy'] > best_model['accuracy']:
                best_model = {'method': method, 'accuracy': metrics['accuracy'], 'path': out_path}

    if best_model['method']:
        print(f'\n{"="*60}')
        print(f'Best model: {best_model["method"].upper()} (test accuracy: {best_model["accuracy"]:.4f})')
        print(f'Model path: {best_model["path"]}')


if __name__ == '__main__':
    main()
```

### 附录F `analyze.py` —— 音频分析可视化

```python
#!/usr/bin/env python3
"""
Analyze and visualize differences between real and AI-generated speech.

Produces comprehensive comparison plots covering time-domain waveform,
spectrum, Mel spectrogram, MFCC, fundamental frequency, and energy distribution.

Usage:
    python analyze.py --real real_sample.wav --fake fake_sample.wav
    python analyze.py --real-dir data/real --fake-dir data/fake --output analysis/
"""

import argparse
import os
import sys
import warnings

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def analyze_pair(real_path, fake_path, output_dir='.'):
    """Generate detailed comparison plots for a pair of audio files."""
    import librosa
    import librosa.display
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    real_y, sr = librosa.load(real_path, sr=16000, mono=True)
    fake_y, _ = librosa.load(fake_path, sr=16000, mono=True)

    real_y, _ = librosa.effects.trim(real_y, top_db=20)
    fake_y, _ = librosa.effects.trim(fake_y, top_db=20)

    min_len = min(len(real_y), len(fake_y), sr * 8)
    real_y, fake_y = real_y[:min_len], fake_y[:min_len]
    times = np.arange(min_len) / sr

    fig, axes = plt.subplots(4, 3, figsize=(18, 16))
    fig.suptitle('Real vs AI-Generated Speech Analysis', fontsize=14, fontweight='bold')

    # Row 1: Waveform
    for ax, y, title in [(axes[0, 0], real_y, 'Real - Waveform'),
                           (axes[0, 1], fake_y, 'Fake - Waveform')]:
        ax.plot(times, y, linewidth=0.4, color='steelblue')
        ax.set_title(title, fontsize=11)
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Amplitude')
        ax.set_xlim(0, times[-1])

    # Waveform zoom (0.5s segment)
    zoom_start = int(sr * 1.0)
    zoom_len = min(int(sr * 0.5), min_len - zoom_start)
    zoom_times = np.arange(zoom_len) / sr
    ax = axes[0, 2]
    ax.plot(zoom_times, real_y[zoom_start:zoom_start + zoom_len],
            linewidth=0.8, label='Real', alpha=0.8)
    ax.plot(zoom_times, fake_y[zoom_start:zoom_start + zoom_len],
            linewidth=0.8, label='Fake', alpha=0.8)
    ax.set_title('Waveform Zoom (0.5s)', fontsize=11)
    ax.set_xlabel('Time (s)')
    ax.legend(fontsize=8)

    # Row 2: Mel Spectrogram
    for ax, y, title in [(axes[1, 0], real_y, 'Real - Mel Spectrogram'),
                           (axes[1, 1], fake_y, 'Fake - Mel Spectrogram')]:
        mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, n_fft=2048, hop_length=256)
        mel_db = librosa.power_to_db(mel, ref=np.max)
        librosa.display.specshow(mel_db, sr=sr, x_axis='time', y_axis='mel',
                                  ax=ax, hop_length=256, cmap='magma')
        ax.set_title(title, fontsize=11)

    # Mel spectrogram difference
    ax = axes[1, 2]
    real_mel = librosa.feature.melspectrogram(y=real_y, sr=sr, n_mels=128, n_fft=2048, hop_length=256)
    fake_mel = librosa.feature.melspectrogram(y=fake_y, sr=sr, n_mels=128, n_fft=2048, hop_length=256)
    diff_db = librosa.power_to_db(real_mel, ref=np.max) - librosa.power_to_db(fake_mel, ref=np.max)
    img = librosa.display.specshow(diff_db, sr=sr, x_axis='time', y_axis='mel',
                                    ax=ax, hop_length=256, cmap='RdBu_r')
    ax.set_title('Mel Spectrogram Difference (Real - Fake)', fontsize=11)
    plt.colorbar(img, ax=ax, format='%+2.0f dB')

    # Row 3: MFCC and F0
    for ax, y, title in [(axes[2, 0], real_y, 'Real - MFCC'),
                           (axes[2, 1], fake_y, 'Fake - MFCC')]:
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20, n_fft=2048, hop_length=256)
        librosa.display.specshow(mfcc, sr=sr, x_axis='time', ax=ax, hop_length=256, cmap='coolwarm')
        ax.set_title(title, fontsize=11)

    # F0 comparison
    ax = axes[2, 2]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        f0_real, _, _ = librosa.pyin(real_y, fmin=50, fmax=500, sr=sr)
        f0_fake, _, _ = librosa.pyin(fake_y, fmin=50, fmax=500, sr=sr)
    f0_times_real = librosa.times_like(f0_real, sr=sr)
    f0_times_fake = librosa.times_like(f0_fake, sr=sr)
    ax.plot(f0_times_real, f0_real, linewidth=0.8, label='Real', alpha=0.8)
    ax.plot(f0_times_fake, f0_fake, linewidth=0.8, label='Fake', alpha=0.8)
    ax.set_title('F0 (Pitch) Contour', fontsize=11)
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Frequency (Hz)')
    ax.legend(fontsize=8)

    # Row 4: Spectral features
    ax = axes[3, 0]
    real_cent = librosa.feature.spectral_centroid(y=real_y, sr=sr, n_fft=2048, hop_length=256)[0]
    fake_cent = librosa.feature.spectral_centroid(y=fake_y, sr=sr, n_fft=2048, hop_length=256)[0]
    cent_times = librosa.times_like(real_cent, sr=sr, hop_length=256)
    ax.plot(cent_times, real_cent / 1000, linewidth=0.8, label='Real', alpha=0.8)
    ax.plot(cent_times[:len(fake_cent)], fake_cent / 1000, linewidth=0.8, label='Fake', alpha=0.8)
    ax.set_title('Spectral Centroid', fontsize=11)
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('kHz')
    ax.legend(fontsize=8)

    # RMS Energy distribution
    ax = axes[3, 1]
    real_rms = librosa.feature.rms(y=real_y, hop_length=256)[0]
    fake_rms = librosa.feature.rms(y=fake_y, hop_length=256)[0]
    ax.hist(real_rms, bins=50, alpha=0.6, label='Real', density=True, color='steelblue')
    ax.hist(fake_rms, bins=50, alpha=0.6, label='Fake', density=True, color='coral')
    ax.set_title('RMS Energy Distribution', fontsize=11)
    ax.set_xlabel('RMS')
    ax.legend(fontsize=8)

    # Spectral flatness
    ax = axes[3, 2]
    real_flat = librosa.feature.spectral_flatness(y=real_y, n_fft=2048, hop_length=256)[0]
    fake_flat = librosa.feature.spectral_flatness(y=fake_y, n_fft=2048, hop_length=256)[0]
    flat_times = librosa.times_like(real_flat, sr=sr, hop_length=256)
    ax.plot(flat_times, real_flat, linewidth=0.8, label='Real', alpha=0.8)
    ax.plot(flat_times[:len(fake_flat)], fake_flat, linewidth=0.8, label='Fake', alpha=0.8)
    ax.set_title('Spectral Flatness (Wiener Entropy)', fontsize=11)
    ax.set_xlabel('Time (s)')
    ax.legend(fontsize=8)

    plt.tight_layout()
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, 'analysis.png')
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'Analysis saved to: {out_path}')
    return out_path


def main():
    parser = argparse.ArgumentParser(description='Analyze real vs AI-generated speech')
    parser.add_argument('--real', help='Real human speech audio file')
    parser.add_argument('--fake', help='AI-generated speech audio file')
    parser.add_argument('--output', default='analysis_output', help='Output directory')
    args = parser.parse_args()

    if args.real and args.fake:
        analyze_pair(args.real, args.fake, args.output)
    else:
        parser.print_help()
        print('\nProvide both --real and --fake for audio pair analysis.')


if __name__ == '__main__':
    main()
```

### 附录G `generate_fake.py` —— 伪造语音生成

```python
#!/usr/bin/env python3
"""
Batch generate AI fake speech using Microsoft Edge TTS (edge-tts).

Generates diverse fake speech samples by varying:
  - 14 Chinese voices (Mandarin, Cantonese, Taiwanese, regional dialects)
  - Speech rate (-20% to +30%)
  - Pitch (-10Hz to +20Hz)
  - Volume (-10% to +20%)

Output matches real data format: 16kHz mono WAV, PCM_16.

Usage:
    python generate_fake.py --count 500 --output dataset/fake/
    python generate_fake.py --count 500 --output dataset/fake/ --concurrency 3
"""

import argparse
import asyncio
import os
import random
import sys
import tempfile

import edge_tts
import librosa
import soundfile as sf
import numpy as np

# ---- Chinese voices available via edge-tts ----
VOICES = [
    # Mandarin - Female
    {'name': 'zh-CN-XiaoxiaoNeural', 'gender': 'female', 'style': 'standard'},
    {'name': 'zh-CN-XiaoyiNeural', 'gender': 'female', 'style': 'standard'},
    # Mandarin - Male
    {'name': 'zh-CN-YunjianNeural', 'gender': 'male', 'style': 'standard'},
    {'name': 'zh-CN-YunxiNeural', 'gender': 'male', 'style': 'standard'},
    {'name': 'zh-CN-YunxiaNeural', 'gender': 'male', 'style': 'standard'},
    {'name': 'zh-CN-YunyangNeural', 'gender': 'male', 'style': 'standard'},
    # Regional dialects
    {'name': 'zh-CN-liaoning-XiaobeiNeural', 'gender': 'female', 'style': 'liaoning'},
    {'name': 'zh-CN-shaanxi-XiaoniNeural', 'gender': 'female', 'style': 'shaanxi'},
    # Cantonese
    {'name': 'zh-HK-HiuGaaiNeural', 'gender': 'female', 'style': 'cantonese'},
    {'name': 'zh-HK-HiuMaanNeural', 'gender': 'female', 'style': 'cantonese'},
    {'name': 'zh-HK-WanLungNeural', 'gender': 'male', 'style': 'cantonese'},
    # Taiwanese Mandarin
    {'name': 'zh-TW-HsiaoChenNeural', 'gender': 'female', 'style': 'taiwanese'},
    {'name': 'zh-TW-YunJheNeural', 'gender': 'male', 'style': 'taiwanese'},
    {'name': 'zh-TW-HsiaoYuNeural', 'gender': 'female', 'style': 'taiwanese'},
]

# ---- Diverse Chinese text pool ----
TEXTS = [
    # News / current events
    "今天下午三时，国务院新闻办公室举行例行新闻发布会。",
    "据气象部门预测，未来三天全国大部分地区将迎来明显降温。",
    "中国人民银行决定下调金融机构存款准备金率零点五个百分点。",
    "我国自主研发的新一代高速列车今天在青岛成功下线。",
    "农业农村部最新数据显示，今年夏粮产量再创历史新高。",
    "国家航天局宣布，嫦娥七号探测器已顺利完成预定的月面采样任务。",
    "联合国教科文组织将我国三项非物质文化遗产列入名录。",
    "港珠澳大桥通车以来，累计车流量突破五千万辆次。",
    "教育部发布了关于进一步减轻中小学生课业负担的实施意见。",
    "全国碳排放权交易市场正式启动上线交易，首日成交额超过两亿元。",

    # Daily conversation
    "你吃饭了吗？我今天中午吃了红烧排骨和清炒西兰花。",
    "这个周末我们一起去爬山吧，听说那边的风景特别美。",
    "麻烦你把桌上的文件递给我一下，谢谢你的帮忙。",
    "我想询问一下，明天上午十点的会议是否需要提前准备什么材料。",
    "医生建议我每天坚持运动半小时，饮食要清淡一些。",
    "不好意思，请问地铁站怎么走？我要坐三号线到市中心。",
    "这款手机的电池续航很不错，充满电可以用一整天。",
    "妈妈在厨房里忙着给我们做晚饭，香味飘满了整间屋子。",
    "你看过最近上映的那部科幻电影吗？特效真的太震撼了。",
    "这个星期我们公司组织了一次团建活动，大家玩得都很开心。",

    # Technology
    "人工智能技术在医疗影像诊断领域取得了突破性进展。",
    "量子计算机在解决特定复杂问题方面展现出超越经典计算机的潜力。",
    "区块链技术正在被广泛应用于供应链管理和产品溯源系统中。",
    "五基通信网络的建设将为物联网和自动驾驶汽车提供关键支撑。",
    "云计算和大数据分析正在改变传统企业的运营模式和决策方式。",
    "深度学习算法在自然语言处理任务中的表现已经接近人类水平。",
    "虚拟现实和增强现实技术为教育行业带来了全新的互动学习体验。",
    "网络安全专家提醒企业用户注意防范最近的勒索软件攻击事件。",
    "自动驾驶技术已经从实验室走向了实际道路测试的阶段。",
    "生物识别技术在手机解锁和移动支付中得到了广泛应用。",

    # Literature / Culture
    "春天来了，桃花盛开，满山遍野都是一片粉红色的海洋。",
    "他们俩站在河边看着夕阳一点点沉入远方的山峦之中。",
    "这座城市有着千年历史，古老的城墙见证了无数朝代更迭。",
    "夜深了，窗外只有几颗星星在云缝间若隐若现。",
    "老人坐在门前的老槐树下，给孩子们讲述那些久远的故事。",
    "一阵清风吹过竹林，发出沙沙的声响，仿佛大自然的低语。",
    "画家用了整整三年时间才完成这幅长达二十米的山水长卷。",
    "音乐厅里响起了贝多芬的第九交响曲，观众们沉醉其中。",
    "在这个快节奏的时代，能静下心来读一本好书是难得的享受。",
    "中华文明五千年源远流长，诗词歌赋是我们宝贵的文化遗产。",

    # Business / Work
    "公司今年第三季度的营收同比增长了百分之二十三点五。",
    "请各位同事在今天下班前将周报发送至部门主管的邮箱。",
    "经过多轮谈判，双方终于就合作条款达成了一致意见。",
    "我们计划在下个月推出新版本的软件，增加多项用户期待的功能。",
    "市场调研报告显示，消费者对环保包装的需求正在快速增长。",
    "人力资源部门将组织为期两天的团队管理培训，欢迎大家参加。",
    "为了提升用户体验，技术团队正在进行为期一个月的系统优化。",
    "请财务部门尽快完成本月的工资核算工作，确保按时发放。",
    "这次竞标项目非常重要，我们需要准备详尽的技术方案和报价。",
    "董事会通过了新的五年发展战略，将重点投资新能源和数字经济领域。",

    # Numbers & dates (challenging for TTS)
    "截止到二零二五年十二月三十一日，平台注册用户数已达三亿八千六百五十万。",
    "本次预售活动的起止时间为十月一日零点至十月七日二十四点整。",
    "据统计，该药品的临床有效率为百分之九十七点五，不良反应率仅为百分之零点三。",
    "请于二零二六年六月十五日前将申报材料提交至省科技厅三楼三零五室。",
    "今年的双十一购物节，成交额达到了七千八百九十二亿元人民币。",
]

# ---- Advanced TTS parameter combinations for specific effects ----
EFFECT_PRESETS = [
    {},  # normal
    {'rate': '+15%', 'pitch': '+5Hz'},   # faster, slightly higher pitch
    {'rate': '-15%', 'pitch': '-5Hz'},   # slower, slightly lower
    {'rate': '+25%'},                      # quite fast
    {'rate': '-20%'},                      # quite slow
    {'volume': '+20%'},                    # louder
    {'volume': '-10%'},                    # softer
    {'pitch': '+10Hz'},                    # higher pitch
    {'pitch': '-8Hz'},                     # lower pitch
    {'rate': '+10%', 'pitch': '+8Hz', 'volume': '+10%'},   # energetic
    {'rate': '-10%', 'pitch': '-5Hz', 'volume': '-5%'},    # calm
]


def get_varied_params(voice_info, presets, texts, used_combos):
    """Pick a unique voice + effect + text combination."""
    for _ in range(1000):
        voice = random.choice(voice_info)
        effect = random.choice(presets)
        text = random.choice(texts)
        key = (voice['name'], str(effect), text[:20])
        if key not in used_combos:
            used_combos.add(key)
            return voice, effect, text
    # Fallback: just return random
    voice = random.choice(voice_info)
    effect = random.choice(presets)
    return voice, effect, random.choice(texts)


async def generate_one(idx, voice, effect, text, output_dir, target_sr=16000):
    """Generate a single fake speech file."""
    safe_name = f'fake_{idx:04d}'
    tmp_path = os.path.join(output_dir, f'.tmp_{safe_name}.mp3')
    wav_path = os.path.join(output_dir, f'{safe_name}.wav')

    if os.path.exists(wav_path):
        return True, 'skipped'

    communicate = edge_tts.Communicate(text, voice['name'], **effect)
    await communicate.save(tmp_path)

    # Convert to 16kHz mono WAV matching real data format
    data, sr = sf.read(tmp_path)
    if len(data.shape) > 1:
        data = data.mean(axis=1)  # stereo -> mono
    if sr != target_sr:
        data = librosa.resample(y=data, orig_sr=sr, target_sr=target_sr)

    # Scale float [-1, 1] to int16 range before writing PCM_16
    data_int16 = (data * 32767).astype(np.int16)
    sf.write(wav_path, data_int16, target_sr, subtype='PCM_16')
    os.remove(tmp_path)
    return True, 'ok'


async def batch_generate(count, output_dir, concurrency=3, start_idx=0):
    """Generate multiple fake speech files with concurrency control."""
    os.makedirs(output_dir, exist_ok=True)

    used_combos = set()
    sem = asyncio.Semaphore(concurrency)
    generated = 0
    errors = 0

    async def worker(idx):
        async with sem:
            voice, effect, text = get_varied_params(VOICES, EFFECT_PRESETS, TEXTS, used_combos)
            try:
                ok, status = await generate_one(idx, voice, effect, text, output_dir)
                if status == 'ok':
                    generated += 1
                    if generated % 20 == 0:
                        print(f'  Progress: {generated}/{count} generated...')
                return True
            except Exception as e:
                errors += 1
                if errors <= 5:
                    print(f'  [{idx}] Error: {e}')
                return False

    tasks = [worker(i) for i in range(start_idx, start_idx + count)]
    print(f'Generating {count} fake speech samples with {concurrency} concurrent workers...')
    print(f'Voices: {len(VOICES)}, Text pool: {len(TEXTS)}, Effects: {len(EFFECT_PRESETS)}')
    print(f'Total possible combinations: {len(VOICES) * len(TEXTS) * len(EFFECT_PRESETS)}')

    await asyncio.gather(*tasks)

    final_count = len([f for f in os.listdir(output_dir) if f.endswith('.wav')])
    print(f'\nDone! Generated {final_count} WAV files in {output_dir}/')
    print(f'Errors: {errors}')
    return final_count


def main():
    parser = argparse.ArgumentParser(description='Generate AI fake speech using edge-tts')
    parser.add_argument('--count', type=int, default=500, help='Number of samples')
    parser.add_argument('--output', default='dataset/fake', help='Output directory')
    parser.add_argument('--concurrency', type=int, default=3, help='Concurrent workers')
    parser.add_argument('--start-idx', type=int, default=0, help='Starting index')
    args = parser.parse_args()

    final = asyncio.run(batch_generate(
        args.count, args.output, args.concurrency, args.start_idx
    ))

    # Verify format
    if final > 0:
        import glob
        files = sorted(glob.glob(os.path.join(args.output, '*.wav')))
        if files:
            info = sf.info(files[0])
            print(f'Sample format: {info.samplerate}Hz, {info.channels}ch, {info.subtype}')
            print(f'Real data expects: 16000Hz, 1ch, PCM_16')


if __name__ == '__main__':
    main()
```

### 附录H `prepare_data.py` —— 数据准备

```python
#!/usr/bin/env python3
"""
Prepare training data for the AI fake voice detector.

Supports several modes:
  1. Download the FoR (Fake or Real) dataset
  2. Generate TTS samples using Google TTS for testing
  3. Organize existing audio files into real/ and fake/ structure

Dataset options:
  - FoR-2seconds: ~800MB, suitable for quick experiments
  - ASVspoof 2019 LA: Standard benchmark (manual download required)
  - WaveFake: State-of-the-art vocoder samples

Usage:
    # Download FoR dataset
    python prepare_data.py --mode download --dataset for --output data/

    # Generate TTS test samples
    python prepare_data.py --mode generate --output data/

    # Organize existing files
    python prepare_data.py --mode organize --real real_speech/ --fake tts_output/ --output data/
"""

import argparse
import os
import sys


def download_for_dataset(output_dir):
    """Download the FoR (Fake or Real) dataset."""
    import subprocess
    import zipfile
    from urllib.request import urlretrieve

    os.makedirs(output_dir, exist_ok=True)

    print("""
    The FoR dataset is available at:
      https://github.com/ReMLabNITK/FoR

    To download manually:
      1. Visit https://github.com/ReMLabNITK/FoR/releases
      2. Download 'for-2seconds.zip' (~800MB) for a quick start

    Or use the direct link:
    """)

    url = 'https://github.com/ReMLabNITK/FoR/releases/download/v1.0/for-2seconds.zip'
    zip_path = os.path.join(output_dir, 'for-2seconds.zip')

    print(f'Attempting download from {url}...')
    try:
        urlretrieve(url, zip_path)
        print('Download complete. Extracting...')
        with zipfile.ZipFile(zip_path, 'r') as zf:
            zf.extractall(output_dir)
        os.remove(zip_path)

        src_dir = os.path.join(output_dir, 'for-2seconds', 'training')
        if os.path.isdir(src_dir):
            for label in ['real', 'fake']:
                src = os.path.join(src_dir, label)
                dst = os.path.join(output_dir, label)
                if os.path.isdir(src) and not os.path.exists(dst):
                    os.symlink(os.path.relpath(src, output_dir), dst)
            print(f'Data organized. Real/Fake samples in {output_dir}/')
        else:
            print(f'Extracted to {output_dir}/for-2seconds/')
            print('Please organize as data/real/ and data/fake/ manually.')
    except Exception as e:
        print(f'Automatic download failed: {e}')
        print('\nPlease download manually from the URL above and extract to:')
        print(f'  {output_dir}/')
        print('\nExpected structure:')
        print(f'  {output_dir}/')
        print(f'  ├── real/    (genuine human speech)')
        print(f'  └── fake/    (AI-generated speech)')


def generate_tts_samples(output_dir):
    """Generate TTS audio samples as 'fake' speech for testing.

    Uses gTTS (Google Text-to-Speech) to generate samples.
    Requires: pip install gtts
    """
    try:
        from gtts import gTTS
    except ImportError:
        print('gTTS not installed. Run: pip install gtts')
        print('\nAlternative: Use edge-tts (free, unlimited):')
        print('  pip install edge-tts')
        print('  edge-tts --text "Hello world" --write-media output.mp3')
        sys.exit(1)

    fake_dir = os.path.join(output_dir, 'fake')
    os.makedirs(fake_dir, exist_ok=True)

    texts = [
        "The quick brown fox jumps over the lazy dog.",
        "Speech synthesis technology has advanced rapidly in recent years.",
        "Artificial intelligence can now generate realistic human voices.",
        "The weather forecast predicts rain for the next three days.",
        "Hello, this is a test of the text to speech system.",
        "Machine learning models can learn to imitate any voice.",
        "Please listen carefully as the following options have changed.",
        "Scientists have discovered a new method for voice cloning.",
        "The conference on artificial intelligence will be held next month.",
        "Voice assistants have become an integral part of our daily lives.",
        "The security implications of deepfake audio are concerning.",
        "Researchers are developing better detection methods for synthetic speech.",
        "I'm calling to remind you about your appointment tomorrow morning.",
        "The library will be closed for renovation during the holidays.",
        "Thank you for using our automated voice response system.",
        "Deep neural networks have revolutionized the field of speech processing.",
        "Natural language processing combines linguistics and machine learning.",
        "The authenticity of audio recordings can now be verified using signal analysis.",
        "Modern text to speech systems produce remarkably natural sounding voices.",
        "Cybersecurity experts warn about the rise of voice phishing attacks.",
    ]

    print(f'Generating {len(texts)} TTS samples in {fake_dir}/...')
    for i, text in enumerate(texts):
        out_path = os.path.join(fake_dir, f'tts_{i:03d}.mp3')
        try:
            tts = gTTS(text=text, lang='en', slow=False)
            tts.save(out_path)
            print(f'  [{i+1:2d}/{len(texts)}] {out_path}')
        except Exception as e:
            print(f'  [{i+1:2d}/{len(texts)}] Failed: {e}')

    print(f'\nGenerated {len(texts)} fake speech samples.')
    print(f'Now add real human speech samples to: {output_dir}/real/')
    print(f'\nYou can record your own voice or use any clean speech recordings.')


def organize_data(real_src, fake_src, output_dir):
    """Organize existing audio files into the expected structure."""
    os.makedirs(os.path.join(output_dir, 'real'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'fake'), exist_ok=True)

    real_count = 0
    for root, _, files in os.walk(real_src):
        for f in files:
            if f.lower().endswith(('.wav', '.mp3', '.flac', '.ogg', '.m4a')):
                src = os.path.join(root, f)
                dst = os.path.join(output_dir, 'real', f)
                if not os.path.exists(dst):
                    os.symlink(os.path.abspath(src), dst)
                real_count += 1

    fake_count = 0
    for root, _, files in os.walk(fake_src):
        for f in files:
            if f.lower().endswith(('.wav', '.mp3', '.flac', '.ogg', '.m4a')):
                src = os.path.join(root, f)
                dst = os.path.join(output_dir, 'fake', f)
                if not os.path.exists(dst):
                    os.symlink(os.path.abspath(src), dst)
                fake_count += 1

    print(f'Organized {real_count} real + {fake_count} fake samples in {output_dir}/')


def main():
    parser = argparse.ArgumentParser(description='Prepare data for AI fake voice detector')
    parser.add_argument('--mode', required=True, choices=['download', 'generate', 'organize'],
                        help='Operation mode')
    parser.add_argument('--dataset', default='for', choices=['for', 'asvspoof'],
                        help='Dataset to download (for download mode)')
    parser.add_argument('--real', help='Source directory of real speech (for organize mode)')
    parser.add_argument('--fake', help='Source directory of fake speech (for organize mode)')
    parser.add_argument('--output', default='data', help='Output directory')

    args = parser.parse_args()

    if args.mode == 'download':
        if args.dataset == 'for':
            download_for_dataset(args.output)
        else:
            print('ASVspoof requires manual download from https://datashare.ed.ac.uk/handle/10283/3336')
            print('Please download and organize manually.')
    elif args.mode == 'generate':
        generate_tts_samples(args.output)
    elif args.mode == 'organize':
        if not args.real or not args.fake:
            parser.error('--real and --fake are required for organize mode')
        organize_data(args.real, args.fake, args.output)


if __name__ == '__main__':
    main()
```

### 附录I `requirements.txt` —— 依赖项

```
librosa>=0.10.0
numpy>=1.24.0
scipy>=1.10.0
scikit-learn>=1.3.0
joblib>=1.3.0
soundfile>=0.12.0
matplotlib>=3.7.0
```
