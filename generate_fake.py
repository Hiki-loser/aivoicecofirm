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
        nonlocal generated, errors
        async with sem:
            voice, effect, text = get_varied_params(VOICES, EFFECT_PRESETS, TEXTS, used_combos)
            try:
                ok, status = await generate_one(idx, voice, effect, text, output_dir)
                if status == 'ok':
                    nonlocal generated
                    generated += 1
                    if generated % 20 == 0:
                        print(f'  Progress: {generated}/{count} generated...')
                return True
            except Exception as e:
                nonlocal errors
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
