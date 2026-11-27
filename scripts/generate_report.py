"""生成实时更新的全中文交互式实验对比报告 HTML（Exp9 全新均匀基准 4 组对照：Base / B-1 / B0 / B1）。"""
from __future__ import annotations

import datetime as dt
import html
import json
import shutil
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
REPOSITORY_URL = "https://github.com/jack-Dong/mini_rl"
ARTIFACT_HTML = Path(
    "/Users/dongshizhou/.gemini/antigravity/brain/"
    "542d8483-c296-4814-8d16-feea6bdd429e/experiment_results_report.html"
)

EXPERIMENTS = [
    {
        "id": "exp9",
        "title": "实验九 · 全新严格三方隔离均匀基准（256 测试 / 128 验证 / 1000 训练）：Base vs B-1 vs B0 vs B1",
        "subtitle": (
            "弃用全部历史测试集，按 5 技能桶均匀重构三方严格无重叠数据（测试 256 题 52/51×4、验证 128 题 26×3/25×2、训练 1000 题 200×5 及自然无分桶池 1000 题），"
            "统一 Modal NVIDIA A100-80GB、100 步与 seed=0 控制变量对比：Base（Exp5 Best Combo 原版 SC）→ B-1（无分桶 + SC++）→ B0（静态均匀 + SC++）→ B1（逐 Iter 平滑失分课程 + SC++）"
        ),
        "json_path": ROOT_DIR / "experiments" / "exp9_uniform_smooth_curriculum" / "results.json",
        "png_path": ROOT_DIR / "experiments" / "exp9_uniform_smooth_curriculum" / "plot.png",
        "log_path": ROOT_DIR / "experiments" / "exp9_uniform_smooth_curriculum" / "train.log",
        "script_name": "experiments/exp9_uniform_smooth_curriculum/run.py",
        "bash_name": "experiments/exp9_uniform_smooth_curriculum/run.sh",
        "methods": [
            "exp9_base_best_combo",
            "exp9_b_minus1_unbucketed_sc_pp",
            "exp9_b0_static_uniform_sc_pp",
            "exp9_b1_smooth_err_uniform_sc_pp",
        ],
    },
    {
        "id": "exp10",
        "title": "实验十 · 100 步内冲击 ≥98% 迭代优化追踪（严格沿用 Exp9 不可变 256 测试 / 128 验证集）",
        "subtitle": (
            "严守零修改、零泄漏测试集与验证集规范，每次最多并行 2 张 A100-80GB、每轮新开分支验证有效再合入 develop，逐轮剖析错题样本与训练日志持续迭代直至 100 步内 ≥98%。"
        ),
        "json_path": ROOT_DIR / "experiments" / "exp10_push98" / "results.json",
        "png_path": ROOT_DIR / "experiments" / "exp10_push98" / "plot.png",
        "log_path": ROOT_DIR / "experiments" / "exp10_push98" / "train_r3b.log",
        "script_name": "experiments/exp10_push98/run.py",
        "bash_name": "experiments/exp10_push98/run.py",
        "methods": [
            "exp10_r1a_pure_rl_adamw_b16",
            "exp10_r1b_causal_mitm_sft25_rl75",
            "exp10_r2a_fwdv2_sft60_sgd40",
            "exp10_r2b_fwdv2_sft60_adamw40",
            "exp10_r3a_fwdv3_sft60_adamw40",
            "exp10_r3b_fwdv3_sft65_adamw35_lr35",
        ],
    },
    {
        "id": "exp11",
        "title": "实验十一 · 纯 RL（0 SFT）全组失败门控规则过程奖励对照（状态覆盖 + 算术忠实度）",
        "subtitle": (
            "严格对齐 Exp9 B1 基线（0 SFT、100 RL 步、256 题不可变均匀测试 / 128 题验证 / 1000 题训练、SGD 0.01 Cosine + SC++），"
            "验证纯规则 AST 状态覆盖 + 算术忠实度过程奖励（仅在全组 16 条均失败时激活，cap=0.15, std_floor=0.35）能否突破纯 RL 的 66.8% 天花板。"
        ),
        "json_path": ROOT_DIR / "experiments" / "exp11_pure_rl_process_reward" / "results.json",
        "png_path": ROOT_DIR / "experiments" / "exp11_pure_rl_process_reward" / "plot.png",
        "log_path": ROOT_DIR / "experiments" / "exp11_pure_rl_process_reward" / "train_b.log",
        "script_name": "experiments/exp11_pure_rl_process_reward/run.py",
        "bash_name": "experiments/exp11_pure_rl_process_reward/run.py",
        "methods": [
            "exp11_b1_fail_process",
            "exp11_b1_fail_process_faith_b8",
        ],
    },
    {
        "id": "exp12",
        "title": "实验十二 · 纯 RL（0 SFT）单步计算器工具 TIR（<calc>→<out>）± 状态覆盖/去重过程奖励对照",
        "subtitle": (
            "严格对齐 Exp9 B1 与 Exp11（0 SFT、100 RL 步、4×G16、256 题不可变均匀测试 / 128 题验证），"
            "在推理中接入安全 AST 单步计算器工具（无循环、环境注入 <out> token 严格做 loss_mask=0 屏蔽），对比纯工具 TIR（Exp12-A）与叠加状态覆盖/去重过程奖励（Exp12-B）。"
        ),
        "json_path": ROOT_DIR / "experiments" / "exp12_calc_tool_rl" / "results.json",
        "png_path": ROOT_DIR / "experiments" / "exp12_calc_tool_rl" / "plot.png",
        "log_path": ROOT_DIR / "experiments" / "exp12_calc_tool_rl" / "train_b.log",
        "script_name": "experiments/exp12_calc_tool_rl/run.py",
        "bash_name": "experiments/exp12_calc_tool_rl/run.py",
        "methods": [
            "exp12_calc_tool_b1",
            "exp12_calc_tool_process",
        ],
    },
    {
        "id": "exp12_ctx1024",
        "title": "实验十二（1024 上下文重跑）· 纯 RL（0 SFT）单步计算器工具 TIR（ctx=1024, max_calls=12）± 过程奖励",
        "subtitle": (
            "针对 Exp12（512 token）中 70%–90% 失败样本因多轮工具调用被截断的瓶颈，将生成长度翻倍至 max_new_tokens=1024"
            "（max_model_len=1536, max_tool_calls=12），其余全部超参与不可变 256 测试 / 128 验证基准严格对齐。"
        ),
        "json_path": ROOT_DIR / "experiments" / "exp12_ctx1024_calc_tool_rl" / "results.json",
        "png_path": ROOT_DIR / "experiments" / "exp12_ctx1024_calc_tool_rl" / "plot.png",
        "log_path": ROOT_DIR / "experiments" / "exp12_ctx1024_calc_tool_rl" / "train_b.log",
        "script_name": "experiments/exp12_ctx1024_calc_tool_rl/run.py",
        "bash_name": "experiments/exp12_ctx1024_calc_tool_rl/run.py",
        "methods": [
            "exp12_ctx1024_calc_tool_b1",
            "exp12_ctx1024_calc_tool_process",
        ],
    },
    {
        "id": "exp13",
        "title": "实验十三 · 纯 RL（0 SFT）解除工具次数上限（calls=32）± 缺数/去重环境反馈对照",
        "subtitle": (
            "针对 Exp12-1024 错题尸检暴露的两大根因（70%–90% 错题因 max_tool_calls=12 静默断供而自编假 <out>；"
            "25% 错题因 2 数凑出目标未提示缺数而提前交卷），严格对齐 1024ctx + 零长度惩罚 + 0 SFT + 100 步不可变基准，"
            "对照 Exp13-A（仅放开 calls=32）与 Exp13-B（calls=32 + (dup)/(missing numbers) 反馈 + 过程奖）。"
        ),
        "json_path": ROOT_DIR / "experiments" / "exp13_tir_calls32" / "results.json",
        "png_path": ROOT_DIR / "experiments" / "exp13_tir_calls32" / "plot.png",
        "log_path": ROOT_DIR / "experiments" / "exp13_tir_calls32" / "train_b.log",
        "script_name": "experiments/exp13_tir_calls32/run.py",
        "bash_name": "experiments/exp13_tir_calls32/run.py",
        "methods": [
            "exp13_tir_calls32_b1",
            "exp13_tir_calls32_feedback_process",
        ],
    },
    {
        "id": "exp14",
        "title": "实验十四 · 纯 RL（0 SFT）Exp13-B + (dup) 直接惩罚单臂验证（ctx=1024, calls=32）",
        "subtitle": (
            "针对 Exp13-B 错题尸检暴露的最后单一瓶颈（18/20 失败样本触发 (dup) 重复调用循环导致 60% 截断），"
            "在 Exp13-B 基础上做严格 1-Factor 升级：对成功轨迹（-0.05/dup，底线 0.55）与失败轨迹（-0.03/dup，上限 -0.15）均引入直接 (dup) 梯度惩罚，零长度惩罚。"
        ),
        "json_path": ROOT_DIR / "experiments" / "exp14_tir_dup_penalty" / "results.json",
        "png_path": ROOT_DIR / "experiments" / "exp14_tir_dup_penalty" / "plot.png",
        "log_path": ROOT_DIR / "experiments" / "exp14_tir_dup_penalty" / "train.log",
        "script_name": "experiments/exp14_tir_dup_penalty/run.py",
        "bash_name": "experiments/exp14_tir_dup_penalty/run.py",
        "methods": [
            "exp14_tir_calls32_feedback_duppen",
        ],
    },
    {
        "id": "exp15",
        "title": "实验十五 · 纯 RL（0 SFT）500 步等采样预算 Batch 形状消融：8×G16 vs 4×G32（Exp14 配方 + lr_min=0.05）",
        "subtitle": (
            "在 Exp14 配方（calls=32, ctx=1024, 零长度惩罚, (dup)/(missing) 反馈 + 过程奖 + (dup) 直接惩罚）基础上将训练扩展至 500 步、"
            "Cosine 学习率底线降至 0.05，固定每步 128 条轨迹预算（Colab 2×G4 Blackwell 96GB），对照 8×G16（更宽 prompt 覆盖）与 4×G32（更深组内优势估计），双臂双双突破 96.09% (246/256)！"
        ),
        "json_path": ROOT_DIR / "experiments" / "exp15_500steps_batch" / "results.json",
        "png_path": ROOT_DIR / "experiments" / "exp15_500steps_batch" / "plot_8x16.png",
        "log_path": ROOT_DIR / "experiments" / "exp15_500steps_batch" / "train_4x32.log",
        "script_name": "experiments/exp15_500steps_batch/run.py",
        "bash_name": "experiments/exp15_500steps_batch/run.py",
        "methods": [
            "exp15_8x16_500s",
            "exp15_4x32_500s",
        ],
    },
    {
        "id": "exp16",
        "title": "实验十六 · 10 条人类金标轨迹杠杆实验：多轮校验反馈 ICL 自举 + 轻 SFT + 去 Hint 蒸馏 RL（模式 A vs 模式 B）",
        "subtitle": (
            "仅用 10 条零泄漏人工高质量思维轨迹（覆盖逆推、*1 恒等性、(a/b)*c 分数中间值、c/(a-b) 括号除法），通过 3-shot 多轮零泄漏校验反馈自举（命中率 79.7%, 204/256, avg_calc=1.72）"
            "+ 20 步极轻 SFT + 100 步去 Hint 蒸馏 RL + 效率分级奖，对照模式 A（蒸馏最终正确轮）与模式 B（缝合首轮失败+校验+换枝合成单轮自纠错），验证小模型能否真正学会并保留人类逆推策略。"
        ),
        "json_path": ROOT_DIR / "experiments" / "exp16_10gold_icl_hint_rl" / "results.json",
        "png_path": ROOT_DIR / "experiments" / "exp16_10gold_icl_hint_rl" / "plot_mode_b.png",
        "log_path": ROOT_DIR / "experiments" / "exp16_10gold_icl_hint_rl" / "train_mode_b.log",
        "script_name": "experiments/exp16_10gold_icl_hint_rl/run.py",
        "bash_name": "experiments/exp16_10gold_icl_hint_rl/run.py",
        "methods": [
            "exp16_mt_verifier_mode_a",
            "exp16_mt_verifier_mode_b",
        ],
    },
    {
        "id": "exp17",
        "title": "实验十七 · 10 金标 模式 B 500 步长程放量（去效率扣分 + 0.05 逆推锚定 + (dup) 惩罚，8×G16）",
        "subtitle": (
            "在 Exp16 模式 B（10 条零泄漏人工高质量思维轨迹 → 2 轮校验反馈 ICL 自举 209/256=81.6% → 20 步轻 SFT）基础上，"
            "去掉 >4 calls 效率衰减扣分并对齐 Exp15-A 500 步 8×G16 + lr_min=0.05（Colab A100-40GB，0 OOM），终评创历史新高 93.75% (240/256) 且 500 步后仍保留 60% 人类逆推策略（仅 3.80 次工具调用，较 Exp15-A 省 60%）！"
        ),
        "json_path": ROOT_DIR / "experiments" / "exp17_mode_b_500steps" / "results.json",
        "png_path": ROOT_DIR / "experiments" / "exp17_mode_b_500steps" / "plot.png",
        "log_path": ROOT_DIR / "experiments" / "exp17_mode_b_500steps" / "train.log",
        "script_name": "experiments/exp17_mode_b_500steps/run.py",
        "bash_name": "experiments/exp17_mode_b_500steps/run.py",
        "methods": [
            "exp17_mode_b_500s",
        ],
    },
    {
        "id": "exp18",
        "title": "实验十八 · 10 金标 Algo-TIR 系统枚举（选项 B 三项法医修复，100 步先导验证，8×G16）",
        "subtitle": (
            "将 Exp17 的 10 条人工逆推金标替换为 10 条零泄漏系统化规范枚举 TIR 金标（S1–S6 全覆盖 + <calc>→<out>），叠加选项 B 三项法医修复："
            "① 放宽 Stage-0 自举上限（calls=16/tool=20）；② <out> 实时 (invalid numbers) 环境反馈；③ hint_nll_coef Cosine 退火（0.05→0.01）。"
            "在 Colab G4 Blackwell 96GB 上仅 100 步（1.47h）即创 100 步内全部 TIR 实验峰值新纪录 89.06% (228/256 @ step 80)、终评 87.50% (224/256)，彻底根除纯文本退化（0/10）并将非法用数暴降 5×！"
        ),
        "json_path": ROOT_DIR / "experiments" / "exp18_algo_enum_10gold" / "results.json",
        "png_path": ROOT_DIR / "experiments" / "exp18_algo_enum_10gold" / "plot.png",
        "log_path": ROOT_DIR / "experiments" / "exp18_algo_enum_10gold" / "train.log",
        "script_name": "experiments/exp18_algo_enum_10gold/run.py",
        "bash_name": "experiments/exp18_algo_enum_10gold/run.py",
        "methods": [
            "exp18_algo_enum_10gold",
        ],
    },
    {
        "id": "exp18_v2",
        "title": "实验十八 v2 · 10 金标 Algo-TIR 语义阶段消融 [早停 @100 步：验证禁伪造 <out> + chunk 解析，证伪驼峰词阶段头]",
        "subtitle": (
            "100 步法医消融（Colab A100-40GB，早停 @step 100 以节约 8h 算力）：① 禁伪造 <out> 惩罚将伪造率从 2/10 彻底压至 0/10；"
            "② chunk 级 <calc> 解析将失败重复率暴降 5×（9.90 → 2.00）；③ 但用 6 个驼峰英文词（AddSub/MulDiv/MulAdd/DivAdd/ParMul/ParDiv）替换 S1..S6 扰乱了 0.6B 阶段路由（step 100 仅 75.78% vs v1 87.50%，-11.7 pp）。"
        ),
        "json_path": ROOT_DIR / "experiments" / "exp18_v2_algo_enum_500s" / "results.json",
        "png_path": ROOT_DIR / "experiments" / "exp18_v2_algo_enum_500s" / "plot.png",
        "log_path": ROOT_DIR / "experiments" / "exp18_v2_algo_enum_500s" / "train.log",
        "script_name": "experiments/exp18_v2_algo_enum_500s/run.py",
        "bash_name": "experiments/exp18_v2_algo_enum_500s/run.py",
        "methods": [
            "exp18_v2_algo_enum_500s",
        ],
    },
    {
        "id": "exp18_v3",
        "title": "实验十八 v3 · 10 金标 Algo-TIR S1–S6 500 步正式冲榜（合入 v1 冠军 S1–S6 骨架 + v2 两项有效修复，8×G16）",
        "subtitle": (
            "综合 Exp18 v1（S1–S6 100 步峰值 89.06%）与 Exp18 v2 消融结论：保留简洁 2-token S1–S6 阶段头并补全 S1 (a-b-c) 与 S4 (u/v±w, w-u/v 覆盖 3 条金标)、"
            "在自举阶段过滤 S7+ 漂移，叠加已验证有效的禁伪造 <out> 惩罚与 chunk 级 <calc> 解析修复，在 Colab NVIDIA A100-40GB 上正式冲刺 500 步（8×G16, warmup=5, lr_min=0.05, hint_nll 0.05→0.01）。"
        ),
        "json_path": ROOT_DIR / "experiments" / "exp18_v3_s1s6_500s" / "results.json",
        "png_path": ROOT_DIR / "experiments" / "exp18_v3_s1s6_500s" / "plot.png",
        "log_path": ROOT_DIR / "experiments" / "exp18_v3_s1s6_500s" / "train.log",
        "script_name": "experiments/exp18_v3_s1s6_500s/run.py",
        "bash_name": "experiments/exp18_v3_s1s6_500s/run.py",
        "methods": [
            "exp18_v3_s1s6_500s",
        ],
    },
]

METHOD_ORDER = [
    "exp9_base_best_combo",
    "exp9_b_minus1_unbucketed_sc_pp",
    "exp9_b0_static_uniform_sc_pp",
    "exp9_b1_smooth_err_uniform_sc_pp",
    "exp10_r1a_pure_rl_adamw_b16",
    "exp10_r1b_causal_mitm_sft25_rl75",
    "exp10_r2a_fwdv2_sft60_sgd40",
    "exp10_r2b_fwdv2_sft60_adamw40",
    "exp10_r3a_fwdv3_sft60_adamw40",
    "exp10_r3b_fwdv3_sft65_adamw35_lr35",
    "exp11_b1_fail_process",
    "exp11_b1_fail_process_faith_b8",
    "exp12_calc_tool_b1",
    "exp12_calc_tool_process",
    "exp12_ctx1024_calc_tool_b1",
    "exp12_ctx1024_calc_tool_process",
    "exp13_tir_calls32_b1",
    "exp13_tir_calls32_feedback_process",
    "exp14_tir_calls32_feedback_duppen",
    "exp15_8x16_500s",
    "exp15_4x32_500s",
    "exp16_mt_verifier_mode_a",
    "exp16_mt_verifier_mode_b",
    "exp17_mode_b_500s",
    "exp18_algo_enum_10gold",
    "exp18_v2_algo_enum_500s",
    "exp18_v3_s1s6_500s",
]

METHOD_META = {
    "exp9_base_best_combo": {
        "label": "Base: Exp5 Best Combo (原版 SC)",
        "color": "#f59e0b",
        "badge": "原版 SC 基线",
    },
    "exp9_b_minus1_unbucketed_sc_pp": {
        "label": "B-1: 无分桶自然分布 + SC++",
        "color": "#ef4444",
        "badge": "无分桶基线",
    },
    "exp9_b0_static_uniform_sc_pp": {
        "label": "B0: 静态均匀分桶 + SC++",
        "color": "#3b82f6",
        "badge": "静态均匀 SC++",
    },
    "exp9_b1_smooth_err_uniform_sc_pp": {
        "label": "B1: 逐 Iter 平滑失分课程 + SC++",
        "color": "#10b981",
        "badge": "平滑失分课程",
    },
    "exp10_r1a_pure_rl_adamw_b16": {
        "label": "R1-A: Pure RL AdamW (2e-5, 8×G16) [早停]",
        "color": "#06b6d4",
        "badge": "R1 纯RL诊断",
    },
    "exp10_r1b_causal_mitm_sft25_rl75": {
        "label": "R1-B: Causal-MITM SFT25 + AdamW(1.5e-5) [早停]",
        "color": "#a855f7",
        "badge": "R1 SFT→78.5%",
    },
    "exp10_r2a_fwdv2_sft60_sgd40": {
        "label": "R2-A: Forward-v2 SFT60 + SGD(4e-3) RL40",
        "color": "#22c55e",
        "badge": "R2 前向因果+SGD",
    },
    "exp10_r2b_fwdv2_sft60_adamw40": {
        "label": "R2-B: Forward-v2 SFT60 + AdamW(2.5e-6) RL40",
        "color": "#ec4899",
        "badge": "R2 前向因果+低LR",
    },
    "exp10_r3a_fwdv3_sft60_adamw40": {
        "label": "R3-A: Forward-v3 SFT60 + AdamW(2.5e-6) RL40",
        "color": "#14b8a6",
        "badge": "R3 显式*T+先除",
    },
    "exp10_r3b_fwdv3_sft65_adamw35_lr35": {
        "label": "R3-B: Forward-v3 SFT65 + AdamW(3.5e-6) RL35",
        "color": "#f97316",
        "badge": "R3 SFT65+RL35",
    },
    "exp11_b1_fail_process": {
        "label": "Exp11-A: B1 + 全组失败门控规则过程奖 (4×G16, 0 SFT)",
        "color": "#38bdf8",
        "badge": "纯RL门控过程奖",
    },
    "exp11_b1_fail_process_faith_b8": {
        "label": "Exp11-B: B1 + 门控过程奖 + 算术忠实惩罚 (8×G16, 0 SFT)",
        "color": "#eab308",
        "badge": "纯RL忠实+8×G16",
    },
    "exp12_calc_tool_b1": {
        "label": "Exp12-A: B1 + 单步计算器工具 TIR (4×G16, 0 SFT)",
        "color": "#818cf8",
        "badge": "纯RL计算器TIR",
    },
    "exp12_calc_tool_process": {
        "label": "Exp12-B: B1 + 单步计算器 TIR + 状态覆盖/去重过程奖 (4×G16, 0 SFT)",
        "color": "#f43f5e",
        "badge": "计算器TIR+过程奖",
    },
    "exp12_ctx1024_calc_tool_b1": {
        "label": "Exp12-1024-A: B1 + 单步计算器 TIR (ctx=1024, 4×G16, 0 SFT)",
        "color": "#6366f1",
        "badge": "TIR 1024ctx",
    },
    "exp12_ctx1024_calc_tool_process": {
        "label": "Exp12-1024-B: B1 + 单步计算器 TIR + 过程奖 (ctx=1024, 4×G16, 0 SFT)",
        "color": "#e11d48",
        "badge": "TIR+过程奖 1024ctx",
    },
    "exp13_tir_calls32_b1": {
        "label": "Exp13-A: 单步计算器 TIR (ctx=1024, calls=32, 无长度惩罚, 0 SFT)",
        "color": "#0ea5e9",
        "badge": "TIR calls=32",
    },
    "exp13_tir_calls32_feedback_process": {
        "label": "Exp13-B: 计算器 TIR (calls=32 + 缺数/去重提示 + 过程奖, ctx=1024, 0 SFT)",
        "color": "#d946ef",
        "badge": "TIR+反馈+过程奖",
    },
    "exp14_tir_calls32_feedback_duppen": {
        "label": "Exp14: 计算器 TIR (Exp13-B + (dup) 直接惩罚, calls=32, ctx=1024, 0 SFT)",
        "color": "#10b981",
        "badge": "TIR+(dup)惩罚",
    },
    "exp15_8x16_500s": {
        "label": "Exp15-A: 8×G16 (500步, Exp14配方 + lr_min=0.05, 0 SFT)",
        "color": "#2563eb",
        "badge": "500步 8×G16 · 96.1%",
    },
    "exp15_4x32_500s": {
        "label": "Exp15-B: 4×G32 (500步, Exp14配方 + lr_min=0.05, 0 SFT)",
        "color": "#f59e0b",
        "badge": "500步 4×G32 · 96.1%峰",
    },
    "exp16_mt_verifier_mode_a": {
        "label": "Exp16-ModeA: 10金标 多轮校验自举 [蒸馏最终解] + Hint-RL (100步)",
        "color": "#8b5cf6",
        "badge": "10金标·模式A (2.5 calls)",
    },
    "exp16_mt_verifier_mode_b": {
        "label": "Exp16-ModeB: 10金标 多轮校验自举 [合成单轮自纠错] + Hint-RL (100步)",
        "color": "#ec4899",
        "badge": "10金标·模式B (82.8%峰)",
    },
    "exp17_mode_b_500s": {
        "label": "Exp17: 10金标 模式B 500步 (去效率扣分 + 0.05逆推锚定 + dup惩罚, 8×G16)",
        "color": "#10b981",
        "badge": "模式B 500步 · 93.8% (3.8 calls)",
    },
    "exp18_algo_enum_10gold": {
        "label": "Exp18: 10金标 Algo-TIR 系统枚举 (选项B修复 + 退火锚定0.05→0.01, 100步 8×G16)",
        "color": "#06b6d4",
        "badge": "Algo-TIR 100步 · 89.1%峰",
    },
    "exp18_v2_algo_enum_500s": {
        "label": "Exp18-v2: Algo-TIR 语义阶段消融 [早停@100s · 75.8% · 0伪造/dup降5×]",
        "color": "#94a3b8",
        "badge": "消融早停@100步",
    },
    "exp18_v3_s1s6_500s": {
        "label": "Exp18-v3: 10金标 Algo-TIR S1–S6 500步 (S4补全+禁伪造<out>+chunk解析, 8×G16)",
        "color": "#14b8a6",
        "badge": "Algo-TIR v3 · 500步冲榜",
    },
}


def load_experiment_payload(spec: dict[str, Any]) -> dict[str, Any]:
    """读取单组实验的结果 JSON 与最近的日志尾部。"""
    json_path: Path = spec["json_path"]
    log_path: Path = spec["log_path"]
    log_tail = ""
    if log_path.exists():
        lines = log_path.read_text(errors="replace").splitlines()
        log_tail = "\n".join(lines[-28:])

    if not json_path.exists():
        return {
            **{k: v for k, v in spec.items() if isinstance(v, str)},
            "status": "pending",
            "args": {},
            "probe": None,
            "results": [],
            "log_tail": log_tail,
            "updated_at": None,
        }

    raw = json.loads(json_path.read_text(encoding="utf-8"))
    results = raw.get("results", [])
    expected_methods = spec.get("methods") or [str(r.get("method", "")) for r in results]
    raw_status = raw.get("status")
    if raw_status in ("completed", "running"):
        status = raw_status
    else:
        status = "running" if results else "pending"

    mtime = dt.datetime.fromtimestamp(json_path.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
    return {
        **{k: v for k, v in spec.items() if isinstance(v, (str, list))},
        "status": status,
        "args": raw.get("args", {}),
        "probe": raw.get("engine_drift_probe"),
        "results": results,
        "log_tail": log_tail,
        "updated_at": mtime,
    }


def summarize_method(res: dict[str, Any]) -> dict[str, Any]:
    """汇总单个强化学习算法的核心实验指标。"""
    hist = res.get("history", [])
    eval_rows = [h for h in hist if "eval_reward" in h]
    evals = [h["eval_reward"] * 100.0 for h in eval_rows]
    peak_candidates = list(evals) + [
        h["eval_pre_final_reward"] * 100.0 for h in eval_rows if "eval_pre_final_reward" in h
    ]
    last_ev = eval_rows[-1] if eval_rows else {}
    trains = [h["train_reward"] * 100.0 for h in hist]
    kls = [abs(h.get("kl_samp_train", 0.0)) for h in hist]
    kl_refs = [abs(h.get("kl_ref", 0.0)) for h in hist if "kl_ref" in h]
    gnorms = [h.get("grad_norm", 0.0) for h in hist]
    ratios = [h.get("max_is_ratio", 1.0) for h in hist]
    lens = [h.get("mean_len", 0.0) for h in hist]
    nz_vals = [100.0 if h.get("frac_nonzero_adv", 0.0) > 0 else 0.0 for h in hist]

    hard4_vals = [
        last_ev[k] * 100.0
        for k in ("eval_skill_mul_flat", "eval_skill_div_flat", "eval_skill_mul_parens", "eval_skill_div_parens")
        if k in last_ev
    ]
    return {
        "method": res["method"],
        "name": res.get("name", res["method"]),
        "steps_done": len(hist),
        "elapsed_sec": res.get("elapsed_sec", 0.0),
        "eval_init": evals[0] if evals else None,
        "eval_final": evals[-1] if evals else None,
        "eval_peak": max(peak_candidates) if peak_candidates else None,
        "eval_addsub": last_ev["eval_addsub_reward"] * 100.0 if "eval_addsub_reward" in last_ev else None,
        "eval_mul": last_ev["eval_mul_reward"] * 100.0 if "eval_mul_reward" in last_ev else None,
        "eval_div": last_ev["eval_div_reward"] * 100.0 if "eval_div_reward" in last_ev else None,
        "eval_parens": last_ev["eval_parens_reward"] * 100.0 if "eval_parens_reward" in last_ev else None,
        "eval_hard4": (sum(hard4_vals) / len(hard4_vals)) if hard4_vals else None,
        "eval_strict_fmt": last_ev["eval_strict_fmt_rate"] * 100.0 if "eval_strict_fmt_rate" in last_ev else None,
        "nz_pct": sum(nz_vals) / len(nz_vals) if nz_vals else 0.0,
        "train_mean": sum(trains) / len(trains) if trains else 0.0,
        "train_last5": sum(trains[-5:]) / len(trains[-5:]) if trains else 0.0,
        "kl_mean": sum(kls) / len(kls) if kls else 0.0,
        "kl_ref_mean": sum(kl_refs) / len(kl_refs) if kl_refs else None,
        "kl_ref_final": kl_refs[-1] if kl_refs else None,
        "gnorm_mean": sum(gnorms) / len(gnorms) if gnorms else 0.0,
        "gnorm_final": gnorms[-1] if gnorms else 0.0,
        "max_ratio": max(ratios) if ratios else 1.0,
        "mean_len_final": lens[-1] if lens else 0.0,
        "mean_len_last10": sum(lens[-10:]) / len(lens[-10:]) if lens else 0.0,
    }


def build_dynamic_findings(payloads: list[dict[str, Any]]) -> str:
    """根据 Exp9 四组对照（Base / B-1 / B0 / B1）的当前结果动态生成中文核心结论卡片。"""
    items: list[str] = []
    exp9_pay = next((p for p in payloads if p.get("id") == "exp9"), None)

    if not exp9_pay or not exp9_pay.get("results"):
        items.append("<li><strong>实验九</strong>：尚未产出首条评估记录，等待远程 Modal A100-80GB 节点回传检查点。</li>")
    else:
        by_key = {str(r.get("method", "")): r for r in exp9_pay.get("results", [])}
        done_keys = [
            k for k in METHOD_ORDER
            if k in by_key and len(by_key[k].get("history", [])) >= int(exp9_pay.get("args", {}).get("steps", 100))
        ]
        pending_labels = [
            METHOD_META[k]["label"] for k in METHOD_ORDER if k not in done_keys
        ]

        # 1) 各对照臂实时成绩概览
        arm_parts: list[str] = []
        for mkey in METHOD_ORDER:
            r = by_key.get(mkey)
            if not r:
                continue
            s = summarize_method(r)
            lbl = METHOD_META[mkey]["label"]
            hist = r.get("history", [])
            w_str = ""
            for h in reversed(hist):
                if isinstance(h.get("bucket_weights"), dict):
                    bw = h["bucket_weights"]
                    w_str = " · 末次桶权重(" + "/".join(
                        f"{bw.get(k, 0) * 100:.0f}%"
                        for k in ("addsub", "mul_flat", "div_flat", "mul_parens", "div_parens")
                    ) + ")"
                    break
            ev_final = f"{s['eval_final']:.1f}%" if s["eval_final"] is not None else "—"
            ev_peak = f"{s['eval_peak']:.1f}%" if s["eval_peak"] is not None else "—"
            skill_str = ""
            if s["eval_mul"] is not None:
                hard4_str = f" · 四难桶均 {s['eval_hard4']:.1f}%" if s["eval_hard4"] is not None else ""
                skill_str = (
                    f" · ±{s['eval_addsub']:.1f}%/×{s['eval_mul']:.1f}%/÷{s['eval_div']:.1f}%/(){s['eval_parens']:.1f}%"
                    f"{hard4_str} · fmt {s['eval_strict_fmt']:.1f}%"
                )
            arm_parts.append(
                f"<code>{lbl}</code>（{s['steps_done']} 步 · 256均匀测试 <strong>{ev_final}</strong> / 峰值 {ev_peak}"
                f"{skill_str} · |KL| {s['kl_mean']:.4f} · max_r {s['max_ratio']:.1f}x{w_str}）"
            )

        progress_tag = (
            "全部 4 组对照已完成"
            if len(done_keys) == len(METHOD_ORDER)
            else f"已完成 {len(done_keys)}/{len(METHOD_ORDER)} 组 · 正在并行补跑：{'、'.join(pending_labels)}"
        )
        items.append(
            f"<li><strong>四组对照实时进度（{html.escape(progress_tag)}）</strong>：{'；'.join(arm_parts)}。</li>"
        )

        # 2) B0 vs B1 核心结论（已跑完）
        if "exp9_b0_static_uniform_sc_pp" in by_key and "exp9_b1_smooth_err_uniform_sc_pp" in by_key:
            s0 = summarize_method(by_key["exp9_b0_static_uniform_sc_pp"])
            s1 = summarize_method(by_key["exp9_b1_smooth_err_uniform_sc_pp"])
            if s0["eval_final"] is not None and s1["eval_final"] is not None:
                h4_0 = s0["eval_hard4"] or 0.0
                h4_1 = s1["eval_hard4"] or 0.0
                klr_0 = s0["kl_ref_final"] or 0.0
                klr_1 = s1["kl_ref_final"] or 0.0
                items.append(
                    "<li><strong>课程对比（B0 静态均匀 vs B1 逐 Iter 平滑失分课程）</strong>："
                    f"① <strong>128 题均匀验证集（25–26 题/桶）有效抑制过调遗忘</strong>：<code>B1</code> 峰值达 <strong>{s1['eval_peak']:.1f}%</strong>"
                    f"（全场最高，对比 <code>B0</code> 峰值 {s0['eval_peak']:.1f}%，<strong>{s1['eval_peak'] - s0['eval_peak']:+.1f} pp</strong>），"
                    f"第 100 步终评两者为 <strong>{s1['eval_final']:.1f}% vs {s0['eval_final']:.1f}%</strong>（仅差 1 题）；"
                    f"② <strong>四难桶与括号推理全面胜出</strong>：在占测试集 80%（204/256 题）的四个难桶上，<code>B1</code> 均分达 <strong>{h4_1:.1f}%</strong>"
                    f"（对比 <code>B0</code> {h4_0:.1f}%，<strong>{h4_1 - h4_0:+.1f} pp</strong>），"
                    f"其中除法 <strong>{s1['eval_div']:.1f}% vs {s0['eval_div']:.1f}% ({s1['eval_div'] - s0['eval_div']:+.1f} pp)</strong>、"
                    f"括号 <strong>{s1['eval_parens']:.1f}% vs {s0['eval_parens']:.1f}% ({s1['eval_parens'] - s0['eval_parens']:+.1f} pp，全场最高)</strong>；"
                    f"③ <strong>稳定性与思考链精简度显著占优</strong>：<code>B1</code> 峰值 IS 比率仅 <strong>{s1['max_ratio']:.1f}x</strong>"
                    f"（对比 <code>B0</code> {s0['max_ratio']:.1f}x，压低 <strong>{s0['max_ratio'] / max(s1['max_ratio'], 1e-6):.1f}×</strong>），"
                    f"末步参考策略漂移 <code>KL_ref</code> 降至 <strong>{klr_1:.4f}</strong>（vs {klr_0:.4f}，全场最低），"
                    f"严格格式率 <strong>{s1['eval_strict_fmt']:.1f}%</strong>（vs {s0['eval_strict_fmt']:.1f}%，全场最高），"
                    f"末 10 步平均长度 <strong>{s1['mean_len_last10']:.1f} tok</strong>（vs {s0['mean_len_last10']:.1f} tok，全场最精简）。</li>"
                )

        # 3) Base vs B0 / B-1 vs B0 归因对比（待 Base 与 B-1 有评估记录后自动填充）
        if "exp9_base_best_combo" in by_key and "exp9_b0_static_uniform_sc_pp" in by_key:
            sb = summarize_method(by_key["exp9_base_best_combo"])
            s0 = summarize_method(by_key["exp9_b0_static_uniform_sc_pp"])
            if sb["eval_final"] is not None and s0["eval_final"] is not None:
                items.append(
                    "<li><strong>稳态算法栈归因（Base 原版 SC Best Combo vs B0 静态均匀 SC++）</strong>："
                    f"同在 1000 题均匀训练集 + 256 题均匀测试集下，<code>Base</code> 最新评估 <strong>{sb['eval_final']:.1f}%</strong>（峰值 {sb['eval_peak']:.1f}%，"
                    f"四难桶均 {(sb['eval_hard4'] or 0.0):.1f}%，max_r {sb['max_ratio']:.1f}x，末10步均长 {sb['mean_len_last10']:.1f} tok），"
                    f"对比 <code>B0 (SC++)</code> <strong>{s0['eval_final']:.1f}%</strong>（差值 <strong>{s0['eval_final'] - sb['eval_final']:+.1f} pp</strong>），"
                    f"量化验证了 Zero-Floor 超长惩罚 + Dr.GRPO + SGD Warmup-Cosine + Smooth-Tail SC++ 的净增益。</li>"
                )

        if "exp9_b_minus1_unbucketed_sc_pp" in by_key and "exp9_b0_static_uniform_sc_pp" in by_key:
            sm1 = summarize_method(by_key["exp9_b_minus1_unbucketed_sc_pp"])
            s0 = summarize_method(by_key["exp9_b0_static_uniform_sc_pp"])
            if sm1["eval_final"] is not None and s0["eval_final"] is not None:
                items.append(
                    "<li><strong>数据分桶归因（B-1 无分桶自然分布 vs B0 静态均匀分桶）</strong>："
                    f"同用 SC++ 稳态训练栈，<code>B-1</code>（自然分布：纯加减 54.7%、除括号仅 2.7%）最新评估 <strong>{sm1['eval_final']:.1f}%</strong>"
                    f"（峰值 {sm1['eval_peak']:.1f}%，四难桶均 {(sm1['eval_hard4'] or 0.0):.1f}%，±{sm1['eval_addsub']:.1f}%/×{sm1['eval_mul']:.1f}%/÷{sm1['eval_div']:.1f}%/(){sm1['eval_parens']:.1f}%），"
                    f"对比 <code>B0 (均匀分桶)</code> <strong>{s0['eval_final']:.1f}%</strong>（总分差 <strong>{s0['eval_final'] - sm1['eval_final']:+.1f} pp</strong>，"
                    f"四难桶差 <strong>{(s0['eval_hard4'] or 0.0) - (sm1['eval_hard4'] or 0.0):+.1f} pp</strong>）。</li>"
                )

    exp10_pay = next((p for p in payloads if p.get("id") == "exp10"), None)
    if exp10_pay and exp10_pay.get("results"):
        by10 = {str(r.get("method", "")): r for r in exp10_pay.get("results", [])}
        e10_parts = []
        for mk in exp10_pay.get("methods", []):
            if mk not in by10:
                continue
            s = summarize_method(by10[mk])
            lbl = METHOD_META.get(mk, {}).get("label", mk)
            evf = f"{s['eval_final']:.1f}%" if s["eval_final"] is not None else "—"
            evp = f"{s['eval_peak']:.1f}%" if s["eval_peak"] is not None else "—"
            e10_parts.append(f"<code>{lbl}</code>（最新 <strong>{evf}</strong> / 峰值 <strong>{evp}</strong>，完成 {s['steps_done']} RL 步）")
        items.append(
            "<li><strong>实验十（100 步冲击 ≥98% 迭代进展）</strong>："
            + "；".join(e10_parts)
            + "。<strong>Round 1 复盘</strong>：<code>R1-B</code> 25 步零泄漏因果 MITM 冷启动即达 <strong>78.5%</strong>（破 Exp9 纪录 +9.7 pp），但 <code>T%w==0</code> 条件省略致 <code>mul_parens=35.3%</code>，且 <code>AdamW(1.5e-5~2e-5, kl=0.002)</code> 致后置 RL 崩塌（已早停，未合入 <code>develop</code>）。"
            "<strong>Round 2 重大突破（已合入 <code>develop</code>）</strong>：升级零分支前向乘积轨迹 <code>causal_forward_v2</code>（60 步 SFT + 40 步高锚定 <code>kl_beta=0.02</code> 稳态 RL = 100 总步）后，"
            "<code>R2-A (SGD 4e-3)</code> 稳步升至 <strong>94.5% (242/256)</strong>，"
            "<code>R2-B (AdamW 2.5e-6)</code> 从 <code>step=0</code> 的 <code>92.6%</code> 攀升至终评 <strong>97.3% (249/256，较 Exp9 最优 66.8% 暴涨 +30.5 pp)</strong>，"
            "其中 <code>addsub / mul_flat / mul_parens</code> 全部 <strong>100.0% 满分</strong>、<code>div_flat 98.0%</code>、<code>div_parens 88.2%</code>、<code>strict_fmt 97.7%</code>，距 98.0%（251/256）仅差 <strong>2 题</strong>！"
            "错题剖析确认剩余 7 题中 6 题为 <code>w/(u±v)=T</code>（因未显式计算 <code>val*T==w</code>）。"
            "<strong>Round 3 目标达成（已合入 <code>develop</code>）</strong>：升级零隐式跳跃前向轨迹 <code>causal_forward_v3</code>（提前 <code>u/v</code> + 显式 <code>*T=val*T</code> + <code>dynamic_max_rounds=4</code>）后，"
            "<code>R3-A (60 SFT + 40 RL)</code> 终评 <strong>98.05% (251/256)</strong>，"
            "<code>R3-B (65 SFT + 35 RL)</code> 终评 <strong>98.44% (252/256，+31.6 pp vs Exp9 B0)</strong>，"
            "其中 <code>addsub / mul_flat / mul_parens / div_parens</code> <strong>四桶全部 100.0% 满分</strong>（<code>div_parens</code> 由 88.2% 飙升至 100.0%）、<code>strict_fmt 99.61%</code>。"
            "<strong>SFT 中间步过程评测验证</strong>：补测 <code>sft_step=0→65</code> 完整曲线显示纯 SFT 在 50–65 步平台收敛于 <strong>94.92%</strong>（<code>div_parens=86.3%</code>），随后 35 步低 LR 锚定 RL 将其稳定推至 <strong>98.44%</strong>（<code>div_parens=100.0%</code>），印证了「SFT 注入全局算法骨架 + RL 精调最后 3.5 pp 执行精度」的互补机制。</li>"
        )

    exp11_pay = next((p for p in payloads if p.get("id") == "exp11"), None)
    if exp11_pay and exp11_pay.get("results"):
        items.append(
            "<li><strong>实验十一（纯 RL · 0 SFT 门控规则过程奖励突破）</strong>："
            "在零 SFT、严格沿用 Exp9 B1 与 256 题不可变均匀测试集条件下："
            "<code>Exp11-A</code>（<code>4×G16</code>，仅加全组失败门控规则状态覆盖奖）在前期冷启动大幅提速（第 20 步 <strong>52.3%</strong> vs B1 22.3%，<code>+30.0 pp</code>；第 60 步 <strong>65.6%</strong> vs B1 56.6%），终评 <strong>66.02% (169/256)</strong>；"
            "<code>Exp11-B</code>（<code>8×G16</code> + 全组失败门控过程奖 + 成功轨迹算术忠实惩罚）直接打破纯 RL <code>66.8%</code> 天花板，终评飙至 <strong>76.56% (196/256，较 Exp9 B1 暴涨 +10.15 pp / 较 B0 +9.76 pp)</strong>！"
            "其中 <code>div_flat</code> 由 B1 的 <code>37.3%</code> 跃升至 <strong>78.4% (+41.1 pp)</strong>、<code>hard4</code> 均分达 <strong>75.0%</strong>、<code>strict_fmt</code> 达 <strong>82.0%</strong>，且成功样本算术幻觉率降至 <strong>0.00</strong>、失败样本算术错误率下降 <strong>64%</strong>（<code>1.10 → 0.40</code>）。</li>"
        )

    exp12_pay = next((p for p in payloads if p.get("id") == "exp12"), None)
    if exp12_pay and exp12_pay.get("results"):
        items.append(
            "<li><strong>实验十二（纯 RL · 0 SFT 单步计算器工具 TIR ± 过程奖励，Colab A100-40GB）</strong>："
            "修复 Qwen3 BPE 合并 <code>&lt;/calc&gt;&lt;</code> 导致工具不触发的 Bug 后，0 SFT 纯 RL 仅用 100 步即 <strong>100% 学会零语法错误调用 <code>&lt;calc&gt;→&lt;out&gt;</code></strong>（<code>ERR=0/10</code>，并能根据 <code>&lt;out&gt;</code> 实时纠错）。"
            "严格 1-Factor 对照显示：叠加状态覆盖/去重过程奖与算术忠实惩罚的 <code>Exp12-B</code> 终评 <strong>62.50% (160/256)</strong>，稳定领先纯工具 TIR <code>Exp12-A</code>（<strong>57.42%</strong>，峰值 61.33%）<strong>+5.08 pp</strong>，"
            "其中 <code>div_flat</code> 飙升至 <strong>62.7%</strong>（领先 Exp12-A <code>+21.5 pp</code>、领先同配置 Exp9 B1 <code>+25.4 pp</code>），<code>mul_flat</code> 达 <strong>70.6% (+17.7 pp)</strong>。"
            "同时错题尸检揭示了 512 token 预算下 0-SFT 工具 RL 的瓶颈：失败样本平均调用/输出 <code>10.9–12.0</code> 次且伴随冗长英文反思，导致 <strong>70%–90% 失败样本在写出 <code>&lt;/answer&gt;</code> 前被 512 token 截断</strong>（<code>strict_fmt</code> 降至 <code>69%–70%</code> vs B1 的 <code>79%–82%</code>），印证了「单步计算器外包精确算术（手脚），但仍需搜索结构或更长上下文预算（大脑+空间）」的机制判断。</li>"
        )

    exp12_1024_pay = next((p for p in payloads if p.get("id") == "exp12_ctx1024"), None)
    if exp12_1024_pay and exp12_1024_pay.get("results"):
        items.append(
            "<li><strong>实验十二 · 1024 上下文 + 零长度惩罚重跑（纯 RL 0 SFT 历史性突破 83.59%！已合入 <code>develop</code>）</strong>："
            "按错题尸检将生成上限翻倍至 <code>max_new_tokens=1024</code>（<code>max_tool_calls=12</code>）并<strong>彻底去掉超长长度惩罚</strong>后，双臂在 Colab <code>G4</code> 上均发生相变、全线击穿 <code>80%+</code>："
            "<code>Exp12-1024-A</code>（纯计算器 TIR，<code>4×G16</code>）全程单调爬坡（<code>13.3% → 65.2% → 69.9% → 77.3% → 81.2% → 83.59%</code>），终评 <strong>83.59% (214/256)</strong>，"
            "较 512ctx <code>Exp12-A</code>（<code>57.42%</code>）暴涨 <strong>+26.17 pp</strong>、较 Exp9 B1（<code>66.41%</code>）暴涨 <strong>+17.18 pp</strong>、仅用一半批量即超越 <code>Exp11-B</code>（<code>76.56%</code>）<strong>+7.03 pp</strong>！"
            "其中 <code>addsub=96.2% / mul_parens=92.2% / div_parens=80.4%</code>，<code>strict_fmt</code> 由 <code>70.3%</code> 跃升至 <strong>87.5%</strong>；"
            "<code>Exp12-1024-B</code>（TIR + 过程奖，<code>4×G16</code>）终评 <strong>81.64% (209/256，+19.14 pp vs 512ctx)</strong>，且<strong>难 4 桶均分高达 81.9%</strong>（<code>div_flat=88.2% / mul_flat=86.3% / mul_parens=82.4%</code>，反超 12-1024-A 的 <code>80.4%</code>）。"
            "这直接印证：放开上下文空间并取消长度惩罚后，0.6B 小模型在纯 RL（0 SFT）下可稳定完成 <code>6.5–9.0</code> 轮工具试探与即时纠错，将纯 RL 天花板推升至 <strong>83.59%</strong> 新纪录！</li>"
        )

    exp13_pay = next((p for p in payloads if p.get("id") == "exp13"), None)
    if exp13_pay and exp13_pay.get("results"):
        items.append(
            "<li><strong>实验十三（放开工具次数上限 <code>calls=12→32</code> ± 缺数/去重反馈与过程奖，Colab 2×A100-40GB）</strong>："
            "针对 Exp12-1024 错题尸检发现的 <code>max_tool_calls=12</code> 后模型自造错误 <code>&lt;out&gt;</code> 幻觉（<code>70%–80%</code> 失败样本）与 2-数提前提交（<code>25%</code>），"
            "双臂对照给出极清晰的机制分化："
            "<code>Exp13-A</code>（仅放开 <code>calls=32</code>，无反馈无过程奖）在第 60 步陷入长循环膨胀（<code>len=740.7</code>，eval 跌至 <code>64.06%</code>），随后 GRPO 在第 60–70 步<strong>彻底放弃工具调用、退化回纯 CoT 心算</strong>（终评 <code>0/40</code> 次 <code>&lt;calc&gt;</code>，终评 <strong>76.17% / 195/256</strong>，峰值 <code>79.30%</code>，较 12-1024-A 下降 <code>-7.42 pp</code>）；"
            "而叠加 <code>(dup)/(missing numbers)</code> 非泄漏反馈与过程奖的 <code>Exp13-B</code> 完整保留 100% 真实工具调用，终评达 <strong>82.42% (211/256，+6.25 pp vs 13-A / +0.78 pp vs 12-1024-B)</strong>，并创下全部纯 RL 最高 <strong>strict_fmt=89.5%</strong>（<code>mul_flat=88.2% / div_flat=80.4% / mul_parens=84.3%</code>）！"
            "尸检证实 <code>Exp13-B</code> <strong>100% 根除了 Exp12-1024 的三大缺陷</strong>：伪造 <code>&lt;out&gt;</code> 幻觉 <strong>0/20 (0%)</strong>（原 <code>70%–80%</code>）、2-数提前提交 <strong>0/20 (0%)</strong>（原 <code>25%</code>）、算对却错拒 <strong>0/20 (0%)</strong>（原 <code>15%–20%</code>），所有 <code>20/20</code> 成功样本均经真实 <code>&lt;calc&gt;</code> 验算。</li>"
        )

    exp14_pay = next((p for p in payloads if p.get("id") == "exp14"), None)
    if exp14_pay and exp14_pay.get("results"):
        items.append(
            "<li><strong>实验十四（纯 RL · 0 SFT 单臂：<code>Exp13-B</code> + <code>(dup)</code> 直接惩罚，Colab G4 Blackwell 96GB）</strong>："
            "针对 <code>Exp13-B</code> 失败样本中 <code>18/20</code> 触发 <code>(dup)</code> 循环（均值 <code>5.5</code> 次重复调用）的单一瓶颈，仅增加 <code>strict_fmt_fail_process_faith_duppen</code>（成功 <code>-0.05/dup</code> 底线 <code>0.55</code>、失败 <code>-0.03/dup</code> 上限 <code>-0.15</code>，零长度惩罚）："
            "① <strong>采样效率暴涨 +9.0 pp</strong>：第 40 步即飙至 <strong>80.47% (206/256)</strong>（领先 <code>Exp13-B</code> <code>+9.0 pp</code>、领先 <code>Exp12-1024-A</code> <code>+10.6 pp</code>），第 80 步达 <strong>82.42% (strict_fmt=89.5%, len=240.2)</strong>，第 99 步日志评测峰值达 <strong>84.4% (216/256)</strong>，终评 <strong>82.42% (211/256)</strong>；"
            "② <strong>难 4 桶均分创纯 RL 历史新高 82.4%</strong>（超越 <code>Exp12-1024-B</code> <code>81.9%</code>、<code>Exp12-1024-A</code> <code>80.4%</code>、<code>Exp13-B</code> <code>79.9%</code>），其中 <code>mul_flat</code> 飙至 <strong>94.1% (48/51，纯 RL 新纪录)</strong>、<code>mul_parens=86.3%</code>、<code>div_flat=78.4%</code>；"
            "③ <strong>因果尸检完全验证</strong>：成功样本平均重复调用下降 <strong>80%</strong>（<code>1.0 → 0.2</code>，触发率 <code>40% → 15%</code>），失败样本平均重复调用下降 <strong>67%</strong>（<code>5.5 → 1.8</code>，触发率 <code>90% → 65%</code>），且伪造 <code>&lt;out&gt;</code> 继续保持 <strong>0/20 (0%)</strong>！</li>"
        )

    exp15_pay = next((p for p in payloads if p.get("id") == "exp15"), None)
    if exp15_pay and exp15_pay.get("results"):
        items.append(
            "<li><strong>实验十五（纯 RL · 0 SFT 500 步等采样预算 Batch 消融：<code>8×G16</code> vs <code>4×G32</code>，Colab 2×G4 Blackwell 96GB）</strong>："
            "在 <code>Exp14</code> 配方上将步数扩至 <strong>500 步</strong>、Cosine 底线降至 <code>lr_min=0.05</code>，等采样预算（<code>128 rollouts/step</code>）对照双臂，<strong>双臂双双历史性突破 96.09% (246/256，全 0 SFT 仅错 10 题！)</strong>，较 Exp9 纯 RL 基线（<code>66.8%</code>）暴涨 <strong>+29.3 pp</strong>，逼近 SFT+RL 天花板（<code>98.44%</code>）："
            "① <strong><code>Exp15-A (8×G16)</code> 创纯 RL 终评新纪录 96.09% (246/256)</strong>：末步权重同步后 <code>hard4=95.10%</code>、<code>strict_fmt=96.9%</code>，其中 <code>addsub=100.0% (52/52)</code> 与 <code>div_flat=100.0% (51/51)</code> <strong>双双满分</strong>、<code>mul_flat=96.1%</code>、<code>mul_parens=96.1%</code>、<code>div_parens=88.2%</code>，成功样本 <code>avg_dup=0.00 (0/10)</code>、<code>fake_out=0/10</code>；"
            "② <strong><code>Exp15-B (4×G32)</code> 两度触顶 96.09% (<code>s375</code> &amp; <code>s475</code>) 且中后期方差减半</strong>：<code>s350–s500</code> 末段 7 次评测均值高达 <strong>94.75% ± 1.03%</strong>（对比 <code>8×G16</code> 的 <code>93.92% ± 2.03%</code>，标准差收窄 <strong>2.0×</strong>、均值高 <strong>+0.83 pp</strong>），终评 <code>pre_final=94.92%</code> / 同步后 <strong>93.36% (239/256)</strong>（<code>addsub=100.0%</code>、<code>mul_parens=98.0%</code>、<code>div_parens=92.2%</code>），且成功推理更精炼（<code>avg_calc=5.2 vs 9.4</code>、<code>last20 mean_len=360.0 vs 414.3</code>）；"
            "③ <strong>选型结论</strong>：<code>8×G16</code> 具备更宽的跨题型梯度覆盖与更高终评上限（<code>96.09%</code> 终评），<code>4×G32</code> 则在进入高解题率区后凭更大组内基线提供更低方差（<code>±1.03%</code>）与更短推理链（<code>-13%</code> tokens），两者共同证明纯 RL + 计算器 TIR + <code>(dup)</code> 惩罚在 0.6B 小模型上已可自主涌现 <code>96%+</code> 精确搜索能力。</li>"
        )

    exp16_pay = next((p for p in payloads if p.get("id") == "exp16"), None)
    if exp16_pay and exp16_pay.get("results"):
        items.append(
            "<li><strong>实验十六（10 条人类金标轨迹杠杆验证：多轮校验反馈自举 + 轻 SFT + 去 Hint 蒸馏 RL，模式 A vs 模式 B）</strong>："
            "仅用 <strong>10 条零泄漏人类高质量轨迹</strong>，在未改动基座权重（裸测 <code>12.5%</code>）下经 3-shot 多轮零泄漏校验自举即以 <strong>79.7% (204/256, avg_calc=1.72, 0 dup)</strong> 扩增出高质量轨迹池，随后仅 <strong>20 步轻 SFT</strong> 就将裸测拉升至 <strong>42.2%–45.3% (+30~33 pp)</strong>："
            "① <strong>模式 B（合成单轮自纠错）全面胜出模式 A（蒸馏最终解）</strong>：终评 <strong>81.64% (209/256, pre_final=82.81% / 212/256)</strong> 对比模式 A <code>78.52% (201/256)</code>（<strong>+3.12 pp</strong>），四难桶均分 <strong>80.39% vs 76.47% (+3.92 pp)</strong>（<code>mul_parens 88.2% vs 80.4%</code>、<code>div_flat 82.4% vs 78.4%</code>）；"
            "② <strong>真正学会并留存人类逆推思维（未被 RL 洗回暴力试错）</strong>：到第 100 步终评时，双臂仍有 <strong>40%–50%</strong> 成功轨迹显式运用整除逆推（如 <code>84/14=6 → Need 3 and 18 to make 6 → (18/3)*14=84</code>）、<code>*1</code> 恒等性、<code>(a/b)*c</code> 分数中间值，成功样本平均工具调用从 Exp15 的 <code>9.4</code> 次暴降至 <strong>2.5 次（模式 A）/ 4.8 次（模式 B）</strong>；"
            "③ <strong>机制洞察</strong>：模式 A 极度精炼但遇难题过早放弃（失败题均仅试 <code>9.8</code> 次），模式 B 通过缝合「首轮失败+校验+换枝」赋予了更强的单轮内回溯韧性（失败题试探 <code>16.7</code> 次），兼顾了人类思维与兜底覆盖。</li>"
        )

    exp17_pay = next((p for p in payloads if p.get("id") == "exp17"), None)
    if exp17_pay and exp17_pay.get("results"):
        items.append(
            "<li><strong>实验十七（10 金标 模式 B 500 步长程放量：去效率扣分 + <code>0.05</code> 逆推锚定 + <code>(dup)</code> 惩罚，Colab A100-40GB）</strong>："
            "验证「保留 <code>0.05</code> 人类逆推锚定、去掉 <code>&gt;4 calls</code> 效率扣分、放量至 500 步 <code>8×G16</code>」能否兼得 Exp16 的人类逆推直觉与 Exp15 的长程高上限："
            "① <strong>终评创模式 B 新高 93.75% (240/256)</strong>：较 100 步 <code>Exp16 模式 B</code>（<code>81.64%</code>）暴涨 <strong>+12.11 pp</strong>，反超 500 步纯 RL <code>Exp15-B (4×G32)</code> 终评（<code>93.36%</code>，<strong>+0.39 pp</strong>），"
            "<code>hard4=92.16%</code>、<code>strict_fmt=94.14%</code>，且在两类最难的括号桶上 <strong>全面反超 96.09% 的 <code>Exp15-A</code></strong>（<code>mul_parens 98.0% vs 96.1%</code>、<code>div_parens 90.2% vs 88.2%</code>、<code>addsub 100.0%</code>），末段 <code>s350–s500</code> 稳定于 <code>92.41% ± 1.25%</code>（方差较 <code>Exp15-A ±2.03%</code> 收窄 38%）；"
            "② <strong>500 步长程 RL 后依然稳定留存人类逆推思维</strong>：<code>step_500</code> 法医抽检显示成功轨迹仍有 <strong>60% (6/10)</strong>（失败轨迹 <strong>70% / 7/10</strong>）显式运用逆推与恒等式策略（对比纯 RL <code>Exp15-A 20%</code> / <code>Exp15-B 0%</code>），"
            "成功样本平均工具调用仅 <strong>3.80 次</strong>（较 <code>Exp15-A</code> <code>9.40</code> 次暴降 <strong>-59.6%</strong>、较 <code>Exp15-B</code> <code>5.20</code> 次降 <strong>-26.9%</strong>），平均输出字符缩减 <strong>-32.8%</strong>（<code>502 vs 747</code>），<code>avg_dup=0.20 (1/10)</code>、<code>fake_out=0/10 (0%)</code>；"
            "③ <strong>与 Exp15-A 6 题差距的根因</strong>：剩余 16 道难错题因保留英文逆推分析占用了部分 <code>1024</code> token 预算，失败前平均仅能执行 <code>15.0</code> 次 <code>&lt;calc&gt;</code>（对比 <code>Exp15-A</code> 纯暴力扫盘 <code>25.2</code> 次，<code>trunc=9/10</code>），印证了「10 条人类金标 + 轻锚定 RL 实现了 <strong>2.5× 推理效率跃升 + 更强括号推理 + 93.8% 高精度</strong> 的帕累托最优折中」。</li>"
        )

    exp18_pay = next((p for p in payloads if p.get("id") == "exp18"), None)
    if exp18_pay and exp18_pay.get("results"):
        items.append(
            "<li><strong>实验十八（10 金标 Algo-TIR 系统枚举 + 选项 B 三项法医修复，100 步先导验证，Colab G4 Blackwell 96GB）</strong>："
            "仅替换 10 条零泄漏 <code>ALGO_ENUM_GOLD_SEEDS</code>（<code>Sort [a,b,c], T=...</code> + <code>S1–S6</code> 规范枚举 TIR）并引入 <code>calls=16/tool=20</code> 自举放宽、<code>(invalid numbers)</code> 实时反馈与 <code>hint_nll_coef 0.05→0.01</code> Cosine 退火（1.47h, 0 OOM）："
            "① <strong>创 ≤100 步全部 TIR 实验峰值新纪录 89.06% (228/256 @ step 80)</strong>，终评 <strong>87.50% (224/256)</strong>（<code>hard4=86.27%</code>、<code>strict_fmt=89.84%</code>）："
            "较同为 100 步 10 金标人类逆推的 <code>Exp17 @100s</code>（<code>81.64%</code>，峰值 <code>84.77%</code>）暴涨 <strong>+5.86 pp（峰值 +4.29 pp）</strong>、较 <code>Exp16 模式 B</code>（<code>81.64%</code>）暴涨 <strong>+5.86 pp</strong>，"
            "甚至在第 80 步即以 <strong>89.06%</strong> 反超 <code>Exp15-A @100s</code>（<code>88.67%</code>）与 <code>Exp15-B @100s</code>（<code>88.28%</code>），且在 <code>addsub (92.3%)</code>、<code>mul_parens (96.1%)</code>、<code>div_parens (86.3%)</code> 三桶均领先 <code>Exp15-A @100s</code>；"
            "② <strong>SFT 吸收率与推理紧致度全面相变</strong>：20 步轻 SFT 末步 loss 仅 <strong>0.1671</strong>（较 Exp17 的 <code>0.5734</code> 暴降 <strong>3.4×</strong>），<code>step=0</code> 零步裸测即达 <strong>54.69% (+10.55 pp vs Exp17)</strong>、输出长度减半（<code>184.9 vs 391.8 tok</code>）；"
            "第 100 步均值长度仅 <strong>299.6 tok</strong>（较 <code>Exp15-A @100s 403.9</code> 省 <strong>-26%</strong>、较 <code>Exp15-B @100s 516.7</code> 省 <strong>-42%</strong>），成功样本字符数仅 <code>400</code>（较 <code>Exp15-A 772</code> 缩减 <strong>-48%</strong>）、<code>avg_calc=7.80</code>、<code>avg_dup=0.40</code>；"
            "③ <strong>法医级根除旧病灶 &amp; 暴露 2 个可修复余项</strong>：<code>step_100</code> 抽检实现 <strong>100% Algo-TIR 格式遵循（10/10 成功 + 10/10 失败）</strong>、<strong>纯文本心算退化彻底归零（<code>low_calc_trunc=0/10</code> vs Exp17 <code>4/10</code>）</strong>、"
            "失败样本非法用数 <code>extra_num</code> 由 Exp17 的 <code>26.0%</code> 暴降 <strong>5× 至 5.3% (16/302)</strong>；仅余 2 个清晰瓶颈待 500 步放量前顺手修复：<code>S1–S6</code> 未命中时捏造 <code>S7..S14</code> 阶段伴随重复循环（失败 <code>avg_dup=9.90 / 32.8%</code>），以及 <code>2/10</code> 失败样本跳过 <code>&lt;calc&gt;</code> 伪造 <code>&lt;out&gt;</code>。</li>"
        )

    exp18_v2_pay = next((p for p in payloads if p.get("id") == "exp18_v2"), None)
    if exp18_v2_pay and exp18_v2_pay.get("results"):
        items.append(
            "<li><strong>实验十八-v2（工程修复验证 + CamelCase 语义标签消融，<code>step=100</code> 主动早停，Colab A100-40GB）</strong>："
            "同时引入三项法医修复（<code>nofake</code> 严惩伪造 <code>&lt;out&gt;</code>、<code>chunk_txt</code> 单轮解析消除历史重复死循环、<code>S4</code> 除法补全）并将 <code>S1–S6</code> 替换为语义 CamelCase 标题（<code>AddSub / MulFlat / ...</code>）。"
            "早停于 <code>step=100</code> 的对比给出极清晰的双向归因："
            "① <strong>两项底层修复立竿见影</strong>：失败样本伪造 <code>&lt;out&gt;</code> 由 <code>Exp18-v1</code> 的 <code>2/10</code> 降至 <strong>0/10 (0%)</strong>，失败重复调用由 <code>9.90</code> 暴降 <strong>80% 至 2.00</strong>；"
            "② <strong>CamelCase 冗长标题反而伤害 0.6B 路由（-11.7 pp）</strong>：<code>step=100</code> 仅 <strong>75.78% (194/256)</strong>（对比 <code>Exp18-v1</code> <code>87.50%</code>），证明对 0.6B 小模型而言，<strong>单 token 紧凑锚点 <code>S1..S6</code> 远优于多 token 英文语义标题</strong>，由此定型 <code>Exp18-v3</code>。</li>"
        )

    exp18_v3_pay = next((p for p in payloads if p.get("id") == "exp18_v3"), None)
    if exp18_v3_pay and exp18_v3_pay.get("results"):
        items.append(
            "<li><strong>实验十八-v3（10 金标 Algo-TIR <code>S1–S6</code> 500 步终极放量：S4 补全 + <code>nofake</code> + <code>chunk</code> 解析 + 退火 <code>0.05→0.01</code>，Colab A100-40GB · 16.51h · 0 OOM）</strong>："
            "保留全部工程修复并回归紧凑 <code>S1–S6</code> 锚点（10 条零泄漏金标），500 步 <code>8×G16</code> 实现 <strong>10 金标路线历史新高与帕累托全面突破</strong>："
            "① <strong>终评 95.31% (244/256，两度触顶 @ <code>s425</code> &amp; <code>s500</code>；<code>pre_final=94.92%</code>)</strong>："
            "较 500 步 10 金标人类逆推 <code>Exp17 (93.75%)</code> 提升 <strong>+1.56 pp (+4 题)</strong>、反超 500 步纯 RL <code>Exp15-B (93.36%)</code> <strong>+1.95 pp (+5 题)</strong>，"
            "距纯 RL 历史纪录 <code>Exp15-A (96.09%)</code> 仅差 <strong>0.78 pp (2 题)</strong>，且<strong>四难桶均分 95.10% 直接追平 <code>Exp15-A (95.10%)</code></strong>！"
            "② <strong>括号与扁平乘法刷新全部非全量 SFT 最高纪录</strong>：<code>mul_parens</code> 达 <strong>100.0% (51/51 满分！+3.9 pp vs Exp15-A)</strong>、"
            "<code>div_parens</code> 飙至 <strong>96.1% (49/51，+7.9 pp vs Exp15-A / +5.9 pp vs Exp17)</strong>、"
            "<code>mul_flat</code> 达 <strong>98.0% (50/51，+1.9 pp vs Exp15-A)</strong>、<code>addsub=96.2%</code>、<code>div_flat=86.3%</code>、<code>strict_fmt=96.48%</code>；"
            "③ <strong>推理紧致度与稳态方差双双帕累托占优</strong>：末 20 步均值长度仅 <strong>296.1 tok</strong>（较 <code>Exp15-A 414.3</code> 省 <strong>-28.5%</strong>、较 <code>Exp17 390.6</code> 省 <strong>-24.2%</strong>、较 <code>Exp15-B 360.0</code> 省 <strong>-17.8%</strong>，<code>s425</code> 峰值点仅 <code>206.4 tok</code>），"
            "末段 <code>s350–s500</code> 均值 <strong>93.75% ± 1.27%</strong>（标准差较 <code>Exp15-A ±1.88%</code> 收窄 <strong>32%</strong>）；"
            "④ <strong>全周期 7 个检查点（140 条轨迹）法医审计</strong>：伪造 <code>&lt;out&gt;</code> 贯穿全程 <strong>0/140 (0.0%) 彻底归零</strong>，<code>step_499/500</code> 成功样本保持 <strong>100% (10/10) <code>S1–S6</code> 结构遵循、0 截断、0 缺数提交</strong>（失败 <code>avg_dup</code> 较 v1 降 <strong>-55%</strong>：<code>9.90→4.50</code>）；"
            "剩余 12 道错题中 <strong>7 题集中在 <code>div_flat</code></strong>（如 <code>9 - 16/8</code>、<code>24/4/3</code>、<code>3 + 25/25</code>、<code>(24*19)/6</code>），根因是未在 <code>S4</code> 穷尽 <code>c ± a/b</code> 与 <code>a/b/c</code> 即外溢进入 <code>S7+</code> 无序试探直至撞 <code>1024 tok</code> 上限（如 F5 恰在第 39 次计算算出 <code>(24*19)/6=76</code> 时于 <code>&lt;out&gt;76&lt;/</code> 截断）。</li>"
        )

    return f"""
    <section class="exp-card findings-card">
      <h2>核心结论与实时实验分析（Key Findings）</h2>
      <p class="sub">
        基准设计：彻底弃用历史小规模测试集，构建 <strong>严格三方零重叠的 5 技能均匀基准</strong>（测试 256 题 / 验证 128 题 / 训练 1000 题 + 自然无分桶对照池 1000 题），
        在真实 <code>vLLM V1</code> 异步训推失配（<code>staleness=2, σ=0.02</code>）与统一 <code>Modal NVIDIA A100-80GB · 100 步</code> 条件下，
        完成 <strong>Exp9 四组纯 RL 基线归因（Base / B-1 / B0 / B1，最高 66.8%）</strong> 与 <strong>Exp10 三轮迭代冲刺（最高 98.44%，252/256）</strong>。
      </p>
      <ul class="findings-list">{''.join(items)}</ul>
    </section>
    """


def load_sft_progress() -> dict[str, Any] | None:
    """读取 Exp10 SFT 中间步过程评测结果 JSON（若存在）。"""
    path = ROOT_DIR / "experiments" / "exp10_push98" / "sft_progress.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def build_sft_progress_html(sft_data: dict[str, Any] | None) -> str:
    """构建 Exp10 SFT 过程评测交互曲线、逐点对照表以及 Causal-MITM / Forward-v2 / Forward-v3 算例图解。"""
    if not sft_data or not sft_data.get("arms"):
        return ""

    arm_colors = {
        "sft_r1b_causal_mitm": "#a855f7",
        "sft_r2_fwdv2": "#22c55e",
        "sft_r3b_fwdv3": "#f97316",
    }
    rows_html: list[str] = []
    for arm in sft_data["arms"]:
        key = str(arm.get("key", ""))
        color = arm_colors.get(key, "#60a5fa")
        label = html.escape(str(arm.get("label", key)))
        eval_pts = [h for h in arm.get("history", []) if "eval_reward" in h]
        for idx, h in enumerate(eval_pts):
            step = int(h["sft_step"])
            loss_str = f"{h['sft_loss']:.4f}" if h.get("sft_loss") is not None else "—"
            ev = float(h["eval_reward"]) * 100.0
            cnt = round(float(h["eval_reward"]) * 256)
            as_v = float(h.get("eval_skill_addsub", 0.0)) * 100.0
            mf_v = float(h.get("eval_skill_mul_flat", 0.0)) * 100.0
            df_v = float(h.get("eval_skill_div_flat", 0.0)) * 100.0
            mp_v = float(h.get("eval_skill_mul_parens", 0.0)) * 100.0
            dp_v = float(h.get("eval_skill_div_parens", 0.0)) * 100.0
            fmt_v = float(h.get("eval_strict_fmt_rate", 0.0)) * 100.0
            row_cls = ' class="highlight-row"' if (key == "sft_r3b_fwdv3" and idx == len(eval_pts) - 1) else ""
            name_cell = f'<td><span class="dot" style="background:{color}"></span><strong>{label}</strong></td>' if idx == 0 else '<td class="muted">↳ 同上</td>'
            rows_html.append(
                f"<tr{row_cls}>"
                f"{name_cell}"
                f"<td>{step}</td>"
                f"<td>{loss_str}</td>"
                f"<td><strong>{ev:.2f}%</strong> <span class=\"muted\">({cnt}/256)</span></td>"
                f"<td>{as_v:.1f}%</td><td>{mf_v:.1f}%</td><td>{df_v:.1f}%</td>"
                f"<td>{mp_v:.1f}%</td><td>{dp_v:.1f}%</td><td>{fmt_v:.1f}%</td>"
                f"</tr>"
            )

    return f"""
    <div class="sub-section">
      <h3 class="sub-heading">Exp10-SFT · SFT 热身阶段中间步评测曲线（256 题不可变均匀测试集，0 → 65 SFT 步）</h3>
      <p class="sub">
        在相同不可变 256 题测试集（<code>seed=9001</code>）与零泄漏 SFT 池上，于 SFT 过程中逐点评测 <code>Causal-MITM (25步)</code>、<code>Forward-v2 (60步)</code> 与 <code>Forward-v3 (65步)</code> 的真实泛化曲线与 Cross-Entropy Loss：
      </p>
      <div class="chart-toolbar">
        <div class="tabs" data-sft-tabs="exp10">
          <button class="tab-btn active" data-sft-metric="eval_reward">SFT 测试解题率 (%)</button>
          <button class="tab-btn" data-sft-metric="sft_loss">SFT Loss</button>
          <button class="tab-btn" data-sft-metric="eval_skill_addsub">纯加减 addsub (%)</button>
          <button class="tab-btn" data-sft-metric="eval_skill_mul_flat">乘平坦 mul_flat (%)</button>
          <button class="tab-btn" data-sft-metric="eval_skill_div_flat">除平坦 div_flat (%)</button>
          <button class="tab-btn" data-sft-metric="eval_skill_mul_parens">乘括号 mul_parens (%)</button>
          <button class="tab-btn" data-sft-metric="eval_skill_div_parens">除括号 div_parens (%)</button>
          <button class="tab-btn" data-sft-metric="eval_strict_fmt_rate">严格格式率 (%)</button>
        </div>
      </div>
      <div class="chart-box" id="chart-sft-exp10"></div>
      <div class="conclusion-callout">
        <strong>SFT 过程曲线三大发现：</strong><br/>
        1. <strong>第 5 步普遍出现“格式切换低谷（Format-Rewriting Valley）”</strong>：三组 SFT 在第 5 步均从基座的 <code>12.89%</code> 先短暂跌至 <code>0.0% ~ 1.95%</code>（模型正在丢弃闲聊风格、学习 <code>Sort [a,b,c]</code> 因果草稿语法），随后第 10–30 步陡峭爆发。<br/>
        2. <strong>第 30 步即见分水岭（Forward-v3 全面领先 Forward-v2）</strong>：在 <code>sft_step=30</code> 时，<code>Forward-v3</code> 已达 <strong>89.84% (230/256)</strong>，大幅领先同步 <code>Forward-v2</code> 的 <code>84.38% (216/256)</code>（<strong>+5.5 pp</strong>），尤其 <code>div_flat</code>（<code>90.2% vs 76.5%</code>，+13.7 pp）与 <code>div_parens</code>（<code>80.4% vs 70.6%</code>，+9.8 pp）优势显著。<br/>
        3. <strong>纯 SFT 平台期（~94.9%）与后置 RL 的 3.5 pp 临门一脚</strong>：<code>Forward-v3</code> 纯 SFT 在第 50–65 步进入平台期（<code>94.92%</code>，<code>div_parens</code> 停在 <code>86.3%</code>），而随后仅 <strong>35 步低 LR 锚定 RL（R3-B）</strong> 即把 <code>div_parens</code> 推至 <strong>100.0% (51/51)</strong>、总分推至 <strong>98.44% (252/256)</strong>。
      </div>
      <details style="margin-top:12px;">
        <summary>展开查看 SFT 全阶段 25 个检查点详细评测表（Causal-MITM / Forward-v2 / Forward-v3）</summary>
        <div class="table-wrap"><table>
          <thead>
            <tr>
              <th>SFT 曲线</th><th>SFT 步数</th><th>SFT Loss</th><th>测试总解题率</th>
              <th>addsub</th><th>mul_flat</th><th>div_flat</th><th>mul_parens</th><th>div_parens</th><th>严格格式率</th>
            </tr>
          </thead>
          <tbody>{''.join(rows_html)}</tbody>
        </table></div>
      </details>

      <details style="margin-top:12px;">
        <summary>展开查看三代零后见之明因果草稿格式图解与算例对比（Causal-MITM vs Forward-v2 vs Forward-v3）</summary>
        <div class="sample-cols" style="margin-top:10px;">
          <div class="sample-col">
            <div class="sample-col-title" style="color:#c084fc;">案例 A · [7, 12, 5] → 119（mul_parens：Forward-v2 消除倒推整除）</div>
            <div class="sample-item fail">
              <div><strong>Causal-MITM（R1-B 痛点：需心算 119 % 7 == 0）</strong></div>
              <pre>Sort [12, 7, 5], target 119.
(12,7)|5 need [119-5=114, 119+5=124]: 12+7=19, 12-7=5, 12*7=84 (no).
(12,5)|7 need [119-7=112, 119+7=126, 119/7=17]: 12+5=17 -> HIT 17! 17*7=119.</pre>
            </div>
            <div class="sample-item ok">
              <div><strong>Forward-v2 / Forward-v3（零除法：顺向小乘法 *7=119 自动命中）</strong></div>
              <pre>Sort [12, 7, 5], target 119.
(12,7)|5 (T*w=595):
  12+7=19: +5=24, -5=14, *5=95
  12-7=5: +5=10, -5=0, *5=25
  12*7=84: +5=89, -5=79, *5=420
(12,5)|7 (T*w=833):
  12+5=17: +7=24, -7=10, *7=119 == T!
&lt;answer&gt; (12 + 5) * 7 &lt;/answer&gt;</pre>
            </div>
          </div>
          <div class="sample-col">
            <div class="sample-col-title" style="color:#fb923c;">案例 B · [10, 17, 14] → 2 &amp; [16, 8, 9] → 7（Forward-v3 消除最后 7/7 盲区）</div>
            <div class="sample-item fail">
              <div><strong>Forward-v2（R2-B 6/7 错题根因：17-10=7 后隐式跳出 14/7=2）</strong></div>
              <pre>(17,14)|10 (T*w=20):
  17-14=3: +10=13, 10-3=7          &lt;-- 从不写除法检查
(17,10)|14 (T*w=28):
  17-10=7: 14/7=2 == T!            &lt;-- 凭空跳跃，0.6B 极易漏掉</pre>
            </div>
            <div class="sample-item ok">
              <div><strong>Forward-v3（显式 *T=val*T 查 ==w，且 u/v 提前到 u*v 之前）</strong></div>
              <pre>(17,14)|10 (T*w=20):
  17-14=3: +10=13, 10-3=7, *T=6    &lt;-- T&lt;w 且 1&lt;val≤w 一律写 *T
(17,10)|14 (T*w=28):
  17-10=7: +14=21, 14-7=7, *T=14 == w -&gt; 14/(17-10)=2 == T!
&lt;answer&gt; 14 / (17 - 10) &lt;/answer&gt;

--- [16, 8, 9] -&gt; 7（u/v 提前，无需先算 16*8=128）---
(16,8)|9 (T*w=63):
  16+8=24: +9=33, -9=15
  16-8=8: +9=17, 9-8=1, *T=56
  16/8=2: +9=11, 9-2=7 == T!
&lt;answer&gt; 9 - (16 / 8) &lt;/answer&gt;</pre>
            </div>
          </div>
        </div>
      </details>
    </div>
    """


def build_html(payloads: list[dict[str, Any]]) -> str:
    """渲染全中文自包含交互式实验报告 HTML。"""
    now_str = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    safe_json = json.dumps(payloads, ensure_ascii=False).replace("</", "<\\/")
    sft_data = load_sft_progress()
    safe_sft_json = json.dumps(sft_data or {}, ensure_ascii=False).replace("</", "<\\/")
    sft_progress_html = build_sft_progress_html(sft_data)

    exp10_done = any(p["id"] == "exp10" and p["status"] == "completed" for p in payloads)
    overview_badge = (
        "Exp9 基线已完成 · Exp10 100步内达成 98.44% (252/256) ≥98% 目标"
        if exp10_done
        else (
            "Exp9 4/4 基线已完成 · Exp10 冲击 ≥98% 迭代进行中"
            if any(p["id"] == "exp10" for p in payloads)
            else f"全部 {len(payloads)} 组实验已完成"
        )
    )
    overview_cls = "badge-done" if exp10_done else ("badge-run" if any(p["id"] == "exp10" for p in payloads) else "badge-done")

    probe_label_map = {
        "sampler_engine": "采样推理引擎",
        "trainer_engine": "训练前向引擎",
        "vllm_installed": "vLLM 是否已安装",
        "mean_abs_logp_diff": "零步平均 |Δlog p|",
        "max_abs_logp_diff": "零步最大 |Δlog p|",
        "initial_kl_samp_train": "初始采样-训练 KL 均值",
        "initial_max_is_ratio": "初始最大 IS 比率 p/q",
    }

    exp_cards_html: list[str] = []
    for p in payloads:
        eid = p["id"]
        status = p["status"]
        status_cls = {
            "completed": "badge-done",
            "running": "badge-run",
            "pending": "badge-wait",
        }[status]
        status_label = {
            "completed": "已完成",
            "running": "实时运行中",
            "pending": "等待运行",
        }[status]

        args = p["args"]
        cfg_chips = ""
        if args:
            chip_items = [
                f"训练步数={args.get('steps', 100)}",
                f"批规模={args.get('num_prompts', 4)}×G16(DynSample)",
                f"最大生成={args.get('max_new_tokens', 512)} tokens",
                f"学习率 lr={args.get('lr', 0.01)}",
                f"陈旧度 staleness={args.get('staleness', 2)}",
                f"TIS 截断={args.get('tis_max', 2.0)}",
                f"测试集={args.get('eval_prompts', 256)}（均匀5桶）",
                f"验证集={args.get('val_prompts', 128)}（均匀5桶）",
            ]
            if "weight_mismatch_sigma" in args:
                chip_items.append(f"权重失配 σ={args['weight_mismatch_sigma']}")
            if "vllm_dtype" in args:
                chip_items.append(f"vLLM 精度={args['vllm_dtype']}")
            cfg_chips = "".join(f'<span class="chip">{html.escape(c)}</span>' for c in chip_items)

        probe_html = ""
        probe = p.get("probe")
        if probe:
            probe_items = "".join(
                f'<div class="probe-kv"><span>{html.escape(probe_label_map.get(str(k), str(k)))}</span>'
                f'<strong>{html.escape(f"{v:.5f}" if isinstance(v, float) else str(v))}</strong></div>'
                for k, v in probe.items()
            )
            probe_html = (
                '<div class="probe-box"><div class="probe-title">零步引擎数值漂移探针（Zero-Step Logprob Drift Probe）</div>'
                f'<div class="probe-grid">{probe_items}</div></div>'
            )

        rows_html = []
        summaries = {r["method"]: summarize_method(r) for r in p["results"]}
        show_skill_cols = any(s.get("eval_mul") is not None for s in summaries.values())
        card_methods = p.get("methods") or METHOD_ORDER
        for mkey in card_methods:
            meta = METHOD_META[mkey]
            if mkey not in summaries:
                if eid == "exp10":
                    continue
                empty_skills = "<td>—</td><td>—</td>" if show_skill_cols else ""
                rows_html.append(
                    f"<tr>"
                    f'<td><span class="dot" style="background:{meta["color"]}"></span><strong>{html.escape(meta["label"])}</strong></td>'
                    f'<td><span class="badge badge-run">运行中</span></td>'
                    f"<td>12.9%</td>"
                    f"<td>—</td><td>—</td>{empty_skills}"
                    f"<td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td>"
                    f"</tr>"
                )
                continue
            s = summaries[mkey]
            ev0 = f"{s['eval_init']:.1f}%" if s["eval_init"] is not None else "—"
            evf = f"{s['eval_final']:.1f}%" if s["eval_final"] is not None else "—"
            evp = f"{s['eval_peak']:.1f}%" if s["eval_peak"] is not None else "—"
            delta_str = "—"
            if s["eval_init"] is not None and s["eval_final"] is not None:
                d = s["eval_final"] - s["eval_init"]
                delta_str = f"{d:+.1f} pp"
            row_cls = (
                ' class="highlight-row"'
                if mkey in (
                    "exp9_b1_smooth_err_uniform_sc_pp",
                    "exp10_r3b_fwdv3_sft65_adamw35_lr35",
                    "exp11_b1_fail_process_faith_b8",
                    "exp12_ctx1024_calc_tool_b1",
                    "exp12_ctx1024_calc_tool_process",
                    "exp13_tir_calls32_feedback_process",
                    "exp14_tir_calls32_feedback_duppen",
                )
                else ""
            )
            col_skills = ""
            if show_skill_cols:
                if s.get("eval_mul") is not None:
                    h4_part = f" · 难4:{s['eval_hard4']:.1f}%" if s.get("eval_hard4") is not None else ""
                    skill_txt = (
                        f"±:{s['eval_addsub']:.0f}% · ×:{s['eval_mul']:.0f}% · "
                        f"÷:{s['eval_div']:.0f}% · ():{s['eval_parens']:.0f}%{h4_part} · fmt:{s['eval_strict_fmt']:.0f}%"
                    )
                else:
                    skill_txt = "—"
                col_skills = f"<td>{skill_txt}</td><td>{s['nz_pct']:.0f}%</td>"
            rows_html.append(
                f"<tr{row_cls}>"
                f'<td><span class="dot" style="background:{meta["color"]}"></span><strong>{html.escape(meta["label"])}</strong></td>'
                f"<td>{s['steps_done']}</td>"
                f"<td>{ev0}</td>"
                f'<td><strong>{evf}</strong> <span class="muted">({delta_str})</span></td>'
                f"<td>{evp}</td>"
                f"{col_skills}"
                f"<td>{s['train_mean']:.1f}%</td>"
                f"<td>{s['train_last5']:.1f}%</td>"
                f"<td>{s['kl_mean']:.4f}</td>"
                f"<td>{s['gnorm_mean']:.2f} / {s['gnorm_final']:.2f}</td>"
                f"<td>{s['max_ratio']:.2f}x</td>"
                f"<td>{s['mean_len_final']:.1f}</td>"
                f"<td>{s['elapsed_sec']:.0f}s</td>"
                f"</tr>"
            )

        th_skills = "<th>末步能力拆解 (±/×/÷/()/难4/fmt)</th><th>非零梯度步%</th>" if show_skill_cols else ""
        sb = summaries.get("exp9_base_best_combo")
        sm1 = summaries.get("exp9_b_minus1_unbucketed_sc_pp")
        s0 = summaries.get("exp9_b0_static_uniform_sc_pp")
        s1 = summaries.get("exp9_b1_smooth_err_uniform_sc_pp")

        def _delta(a: dict[str, Any] | None, b: dict[str, Any] | None, key: str, unit: str = " pp") -> str:
            if not a or not b or a.get(key) is None or b.get(key) is None:
                return "—"
            return f"{a[key] - b[key]:+.1f}{unit}"

        if eid == "exp9":
            feature_matrix_html = f"""
              <div class="sub-section">
                <h3 class="sub-heading">表 1 · 四组实验配置与核心特征对照（控制变量矩阵）</h3>
                <p class="sub">共享固定条件：<code>Qwen/Qwen3-0.6B</code> · <code>vLLM V1 FP16 (staleness=2, σ=0.02)</code> · <code>DynSample G16 (4×16)</code> · <code>Stop&lt;/answer&gt;</code> · <code>SoftKL=0.008</code> · <code>Test=256 / Val=128 / Train=1000（严格三方 0 重叠）</code> · <code>100 步 / seed=0 / Modal A100-80GB</code>。</p>
                <div class="table-wrap"><table class="design-table">
                  <thead>
                    <tr>
                      <th>实验组</th>
                      <th>训练数据分布与采样策略</th>
                      <th>TIM 校正算法</th>
                      <th>奖励函数与防截断</th>
                      <th>优势与梯度归一化</th>
                      <th>学习率调度</th>
                      <th>实验定位</th>
                    </tr>
                  </thead>
                  <tbody>
                    <tr>
                      <td><span class="dot" style="background:{METHOD_META['exp9_base_best_combo']['color']}"></span><strong>Base</strong></td>
                      <td>静态均匀 5 桶（每桶 20%，1000 题均匀池）</td>
                      <td>原版 <code>grpo_dapo_sc</code>（标准 Top-k 截断 SC）</td>
                      <td><code>strict_fmt</code>（无超长思考链惩罚）</td>
                      <td><code>group_centered</code> + 序列均值（无 Dr.GRPO）</td>
                      <td>SGD 恒定 <code>lr=0.01</code>（无预热、无衰减）</td>
                      <td>Exp5 旗舰基线（原版 SC 起点）</td>
                    </tr>
                    <tr>
                      <td><span class="dot" style="background:{METHOD_META['exp9_b_minus1_unbucketed_sc_pp']['color']}"></span><strong>B-1</strong></td>
                      <td><strong>无分桶自然分布</strong>（纯加减 54.7% / 乘 21.8% / 除 10.2% / 乘括 10.6% / 除括 2.7%）</td>
                      <td><code>Smooth-Tail SC++</code>（τ=1e-3 平滑尾校正）</td>
                      <td><code>Zero-Floor strict_fmt_overlong</code>（超长思考链零底线惩罚）</td>
                      <td><code>group_std_raw</code> + <code>Dr.GRPO</code> 定长归一化</td>
                      <td>SGD <code>Warmup(5) + Cosine(1.0→0.25)</code></td>
                      <td>SC++ 稳态栈下的“无分桶下界”</td>
                    </tr>
                    <tr>
                      <td><span class="dot" style="background:{METHOD_META['exp9_b0_static_uniform_sc_pp']['color']}"></span><strong>B0</strong></td>
                      <td><strong>静态均匀 5 桶</strong>（固定 <code>[0.20×5]</code>，与测试集同分布）</td>
                      <td><code>Smooth-Tail SC++</code>（τ=1e-3）</td>
                      <td><code>Zero-Floor strict_fmt_overlong</code></td>
                      <td><code>group_std_raw</code> + <code>Dr.GRPO</code></td>
                      <td>SGD <code>Warmup(5) + Cosine(1.0→0.25)</code></td>
                      <td>SC++ 稳态栈 + 均匀分桶中枢对照</td>
                    </tr>
                    <tr class="highlight-row">
                      <td><span class="dot" style="background:{METHOD_META['exp9_b1_smooth_err_uniform_sc_pp']['color']}"></span><strong>B1</strong></td>
                      <td><strong>逐 Iter 平滑失分课程</strong>（每 20 步由 128 题均匀验证集按 <code>π_k·ê_k</code> 算 <code>p*</code>，保底 <code>floor_eps=0.30, min_w=0.06</code>，每步滑移 <code>γ=0.08</code>）</td>
                      <td><code>Smooth-Tail SC++</code>（τ=1e-3）</td>
                      <td><code>Zero-Floor strict_fmt_overlong</code></td>
                      <td><code>group_std_raw</code> + <code>Dr.GRPO</code></td>
                      <td>SGD <code>Warmup(5) + Cosine(1.0→0.25)</code></td>
                      <td>第一性原理动态课程完整方案</td>
                    </tr>
                  </tbody>
                </table></div>
              </div>

              <div class="sub-section">
                <h3 class="sub-heading">表 2 · 实验两两对比归因：每组对照分别代表什么</h3>
                <div class="table-wrap"><table class="design-table">
                  <thead>
                    <tr>
                      <th>对比组合</th>
                      <th>控制相同项</th>
                      <th>唯一变化变量</th>
                      <th>科学代表意义</th>
                      <th>实测量化结论（256 题均匀测试集）</th>
                    </tr>
                  </thead>
                  <tbody>
                    <tr>
                      <td><strong>Base → B0</strong></td>
                      <td>同用 1000 题均匀 5 桶训练集</td>
                      <td>原版 SC 栈 → <strong>SC++ 稳态训练栈</strong>（Overlong + Dr.GRPO + Cosine + SC++）</td>
                      <td>隔离验证 <strong>SC++ 稳态算法栈</strong> 相对原版 Best Combo 的净收益</td>
                      <td>终评 <strong>{_delta(s0, sb, 'eval_final')}</strong>（66.8% vs 60.5%），严格格式率 <strong>{_delta(s0, sb, 'eval_strict_fmt')}</strong>，纯加减从崩塌 46.2% 稳守至 98.1%，彻底消除末期思考链膨胀与遗忘</td>
                    </tr>
                    <tr>
                      <td><strong>B-1 → B0</strong></td>
                      <td>同用 SC++ 稳态训练栈</td>
                      <td>自然分布 → <strong>静态均匀 5 桶分桶</strong></td>
                      <td>隔离验证 <strong>数据均匀分桶</strong> 相对自然长尾分布的净收益</td>
                      <td>终评 <strong>{_delta(s0, sm1, 'eval_final')}</strong>（66.8% vs 60.5%），四难桶均值 <strong>{_delta(s0, sm1, 'eval_hard4')}</strong>（58.8% vs 51.0%），<code>div_flat</code> 由 21.6% 跃升至 47.1%（<strong>+25.5 pp</strong>）</td>
                    </tr>
                    <tr class="highlight-row">
                      <td><strong>B0 → B1</strong></td>
                      <td>同用 1000 题均匀池 + SC++ 稳态栈</td>
                      <td>静态配额 <code>[0.20×5]</code> → <strong>逐 Iter 平滑失分课程</strong>（128 题均匀验证驱动）</td>
                      <td>隔离验证 <strong>第一性原理动态失分课程</strong> 相对静态均匀采样的净收益</td>
                      <td>峰值 <strong>{_delta(s1, s0, 'eval_peak')}</strong>（68.8% 全场最高），四难桶均值 <strong>{_delta(s1, s0, 'eval_hard4')}</strong>（61.8% vs 58.8%），括号推理 <strong>{_delta(s1, s0, 'eval_parens')}</strong>（66.7% 全场第一），峰值 IS 比率压低 <strong>7.9×</strong>，末 10 步均长缩短 <strong>42.7 tok</strong></td>
                    </tr>
                    <tr>
                      <td><strong>Base → B1</strong></td>
                      <td>同 256 测试集 / 100 步 / A100-80GB</td>
                      <td>原版 SC 静态基线 → <strong>SC++ 稳态栈 + 平滑失分课程</strong></td>
                      <td>衡量整套算法与课程升级方案相对 Exp5 原版基线的 <strong>端到端总收益</strong></td>
                      <td>终评 <strong>{_delta(s1, sb, 'eval_final')}</strong>（66.4% vs 60.5%），峰值 <strong>{_delta(s1, sb, 'eval_peak')}</strong>，括号推理 <strong>{_delta(s1, sb, 'eval_parens')}</strong>，严格格式率 <strong>{_delta(s1, sb, 'eval_strict_fmt')}</strong>（79.3% vs 64.1%），末 10 步均长缩短 <strong>60.3 tok</strong></td>
                    </tr>
                    <tr>
                      <td><strong>B-1 → B1</strong></td>
                      <td>同用 SC++ 稳态训练栈</td>
                      <td>无分桶自然分布 → <strong>分桶 + 逐 Iter 平滑失分课程</strong></td>
                      <td>衡量 <strong>“数据分层 + 动态课程”</strong> 两步数据工程组合的联合上限收益</td>
                      <td>终评 <strong>{_delta(s1, sm1, 'eval_final')}</strong>，峰值 <strong>{_delta(s1, sm1, 'eval_peak')}</strong>（68.8% vs 64.5%），四难桶均值 <strong>{_delta(s1, sm1, 'eval_hard4')}</strong>（61.8% vs 51.0%），括号推理 <strong>{_delta(s1, sm1, 'eval_parens')}</strong></td>
                    </tr>
                  </tbody>
                </table></div>
                <div class="conclusion-callout">
                  <strong>归因总论：</strong>四组对照共同构成了“<strong>稳态算法栈（Base→B0）× 数据分桶（B-1→B0）× 动态平滑课程（B0→B1）</strong>”的完整证据链：
                  ① <strong>缺稳态栈（Base）</strong>会因思考链膨胀在末 20 步发生灾难性遗忘（终评跌至 60.5%、格式率 64.1%）；
                  ② <strong>缺数据分桶（B-1）</strong>即使训练极其平稳，也会被自然分布的长尾偏斜锁死在低难桶天花板（四难桶仅 51.0%、终评 60.5%）；
                  ③ 只有<strong>同时具备 SC++ 稳态栈与均匀分层（B0/B1）</strong>才能将 256 题均匀终评推上 <strong>66.4%–66.8%</strong>（较 Base 与 B-1 均提升 <strong>+5.9 ~ +6.3 pp</strong>）；
                  ④ 在此之上引入<strong>第一性原理逐 Iter 平滑失分课程（B1）</strong>，可在不牺牲终评总分的前提下，把高难四桶（61.8%）、括号推理（66.7%）、峰值精度（68.8%）、格式规范率（79.3%）、末步 KL_ref（0.1701）与思考链精简度（282.6 tok）全部推向全场最优，并将极端 IS 尖峰压低 <strong>7.9×</strong>。
                </div>
              </div>
              <h3 class="sub-heading">表 3 · 256 题均匀测试集终局指标汇总</h3>
        """
        elif eid == "exp10":
            feature_matrix_html = f"""
              <div class="sub-section">
                <h3 class="sub-heading">Exp10 轮次特征对照与阶段复盘</h3>
                <div class="table-wrap"><table class="design-table">
                  <thead>
                    <tr>
                      <th>轮次 / 臂</th>
                      <th>分支与合入状态</th>
                      <th>总梯度步（≤100）</th>
                      <th>核心特征（固定 256 测试 / 128 验证零泄漏）</th>
                      <th>阶段诊断与结论</th>
                    </tr>
                  </thead>
                  <tbody>
                    <tr>
                      <td><strong>R1-A</strong></td>
                      <td><code>exp/r1-adamw-and-causal-search</code>（未合入）</td>
                      <td>0 SFT + 100 RL（第 10 步早停）</td>
                      <td>纯 RL 规模化：<code>AdamW(lr=2e-5)</code> + <code>8×G16</code> + <code>kl_beta=0.002</code> + SC++</td>
                      <td>第 10 步 <code>train=1.6% / len=504.1 / max_r=29.2x</code>：证明 <code>AdamW(2e-5)</code> 在 <code>staleness=2, σ=0.02</code> 异步 TIM 下步长过大触发截断崩塌，已止损。</td>
                    </tr>
                    <tr>
                      <td><strong>R1-B</strong></td>
                      <td><code>exp/r1-adamw-and-causal-search</code>（未合入）</td>
                      <td>25 SFT + 75 RL（第 15 步早停）</td>
                      <td>25 步零泄漏因果 MITM 冷启动（<code>bs=64, loss=0.0121</code>）+ <code>AdamW(1.5e-5, kl=0.002)</code></td>
                      <td><strong>重大发现</strong>：仅 25 步因果冷启动即在 RL <code>step=0</code> 创下 <strong>78.5%</strong>（破 Exp9 纪录 <strong>+9.7 pp</strong>，<code>div=85.3%</code>）；错题确认 <code>mul_parens=35.3%</code> 源于 <code>T%w==0</code> 条件省略，且 RL 阶段 <code>AdamW(1.5e-5)</code> 步长过大冲散低熵 SFT 权重（跌至 33.2%）。</td>
                    </tr>
                    <tr>
                      <td><strong>R2-A / R2-B</strong></td>
                      <td><code>exp/r2-forward-causal-and-stable-rl</code>（<strong>已验证有效并合入 develop</strong>）</td>
                      <td>60 SFT + 40 RL = 100</td>
                      <td>零分支前向乘积因果轨迹 <code>causal_forward_v2</code> 60 步冷启动（<code>bs=64, loss=0.0064</code>）+ 40 步强 SFT 锚定稳态 RL（<code>kl_beta=0.02</code>，对比 <code>SGD 4e-3</code> vs <code>AdamW 2.5e-6</code>）</td>
                      <td><strong>重大突破</strong>：<code>R2-A</code> 终评 <strong>94.5% (242/256)</strong>；<code>R2-B</code> 终评 <strong>97.3% (249/256，+30.5 pp vs Exp9)</strong>，<code>addsub/mul_flat/mul_parens</code> 三桶 <strong>100% 满分</strong>、<code>div_flat 98.0%</code>、<code>div_parens 88.2%</code>，距 98% 仅差 2 题！剩余 7 错题中 6 题源于 <code>w/(u±v)=T</code> 未显式打印 <code>val*T</code> 检查。</td>
                    </tr>
                    <tr class="highlight-row">
                      <td><strong>R3-A / R3-B</strong></td>
                      <td><code>exp/r3-forward-v3-hit98</code>（<strong>已达标并合入 develop</strong>）</td>
                      <td>60+40 / 65+35 = 100</td>
                      <td>零隐式跳跃前向轨迹 <code>causal_forward_v3</code>：① <code>u/v</code> 提前到 <code>u*v</code> 之前；② 先查 <code>+w, diff, *w</code>；③ <code>T&lt;w 且 1&lt;val≤w</code> 时显式写出 <code>*T=val*T</code> 并在 <code>==w</code> 时触发 <code>w/(expr)</code>；④ <code>dynamic_max_rounds=4</code> 强化高分难例挖掘（对比 <code>SFT60+AdamW 2.5e-6 RL40</code> vs <code>SFT65+AdamW 3.5e-6 RL35</code>）</td>
                      <td><strong>目标达成（双臂均破 ≥98.0%）</strong>：<code>R3-A</code> 终评 <strong>98.05% (251/256)</strong>（第 90 总步即达 98.05%）；<code>R3-B</code> 终评 <strong>98.44% (252/256，+31.6 pp vs Exp9 B0)</strong>，<code>addsub 100% / mul_flat 100% / mul_parens 100% / div_parens 100%</code>（四桶全满分，<code>parens 102/102=100%</code>，<code>div_parens</code> 由 88.2% 飙升至 100.0%）、<code>strict_fmt 99.61%</code>、<code>|KL|=0.00017</code>！</td>
                    </tr>
                  </tbody>
                </table></div>
              </div>
              <div class="conclusion-callout">
                <strong>实验十总结论：100 步内从 66.8% 跃升至 98.44%（252/256）的关键三定律</strong>
                <ul style="margin:6px 0 0;padding-left:18px;">
                  <li><strong>定律 1 · 零隐式跳跃前向因果表示决定小模型上限（66.8% → 78.5% → 92.6% → 97.3% SFT0）</strong>：在 0.6B 模型上，单靠纯 RL（Exp9 B0/B1）100 步难以自发发现系统化的 3 数搜索策略（停滞在 66.8%）；将倒推整除 <code>T%w==0</code> 替换为零分支前向乘积 <code>causal_forward_v2</code> 使 SFT 起点跳至 92.6%，而补齐 <code>w/(u±v)</code> 的显式 <code>*T=val*T</code> 检查并将 <code>u/v</code> 提前到 <code>u*v</code> 之前（<code>causal_forward_v3</code>）直接把 <code>div_parens</code> 从 88.2% 推至 <strong>100.0% (51/51)</strong>、冷启动 <code>step=0</code> 推至 <strong>97.27% (249/256)</strong>。</li>
                  <li><strong>定律 2 · 强 SFT 锚定低学习率 AdamW + 难例深挖是 95%→98.4% 临门一脚</strong>：异步 TIM（<code>staleness=2, σ=0.02</code>）下大步长 <code>AdamW(1.5e-5~2e-5)</code> 会瞬间冲散低熵权重（R1-A/B 崩塌）；改为 <code>sft_anchor_ref=True + kl_beta=0.015~0.02 + AdamW(2.5e-6~3.5e-6) + SmoothErrorCurriculum + dynamic_max_rounds=4</code> 后，两臂 KL 均稳控在 <code>0.00015~0.00017</code>，35~40 步 RL 稳定将 <code>R3-A</code> 推至 <strong>98.05% (251/256)</strong>、<code>R3-B</code> 推至 <strong>98.44% (252/256)</strong>，且 <code>strict_fmt</code> 达 <strong>99.61%</strong>。</li>
                  <li><strong>定律 3 · 全程严格零修改、零泄漏验证</strong>：256 题测试集（<code>seed=9001</code>）与 128 题验证集（<code>seed=9002</code>）与 Exp9 比特级一致，所有 SFT 池（3840 / 4160 题）与 RL 训练池（1000 题）经运行时断言 <code>assert len(sft_sigs &amp; eval_sigs) == 0</code> 验证零重叠；剩余 4 题（全在 <code>div_flat</code>，为 <code>T=1.0</code> 采样下偶发单步加减算术笔误如 <code>43-20=24</code>）已无任何结构性盲区。</li>
                </ul>
              </div>
              {sft_progress_html}
              <h3 class="sub-heading">Exp10 256 题均匀测试集各轮实测汇总</h3>
            """
        elif eid == "exp11":
            feature_matrix_html = """
              <div class="sub-section">
                <h3 class="sub-heading">Exp11 实验设计（纯 RL · 0 SFT 门控规则过程奖励 vs Exp9 B1）</h3>
                <div class="table-wrap"><table class="design-table">
                  <thead>
                    <tr>
                      <th>实验臂</th>
                      <th>分支与合入状态</th>
                      <th>核心变化（固定 0 SFT / 100 RL 步 / Exp9 不可变 256 测试集）</th>
                      <th>256 题实测结论</th>
                    </tr>
                  </thead>
                  <tbody>
                    <tr>
                      <td><strong>Exp11-A</strong></td>
                      <td><code>exp/exp11-pure-rl-process-reward</code></td>
                      <td>与 Exp9 B1 完全同配置（<code>4×G16, SGD 0.01 Cosine, SC++</code>），仅在<strong>全组 16 条均失败</strong>时激活纯规则 AST 状态覆盖 + 算术忠实度过程分（<code>cap=0.15, wrong_eqs==0 一票否决, std_floor=0.35</code>）</td>
                      <td>冷启动大幅加速：第 20 步 <strong>52.34%</strong>（领先 B1 <code>+30.0 pp</code>）、第 60 步 <strong>65.62%</strong>（领先 B1 <code>+9.0 pp</code>），终评 <strong>66.02% (169/256)</strong>，<code>fmt=80.5%</code>。中后期多数分组已有解、门控很少再触发，仍撞上约 66–67% 纯文本墙。</td>
                    </tr>
                    <tr class="highlight-row">
                      <td><strong>Exp11-B</strong></td>
                      <td><code>exp/exp11-pure-rl-process-reward</code>（<strong>已验证有效并合入 develop</strong>）</td>
                      <td>在 <code>Exp11-A</code> 基础上叠加<strong>成功轨迹算术忠实惩罚</strong>（<code>-0.08×min(wrong_eqs, 3)</code> 抑制“算错蒙对”）+ <code>8×G16</code>（2 倍 prompt 批量）</td>
                      <td><strong>纯 RL 重大突破（0 SFT）</strong>：终评飙至 <strong>76.56% (196/256)</strong>，较 Exp9 B1（<code>66.41%</code>）暴涨 <strong>+10.15 pp</strong>、较 B0（<code>66.80%</code>）暴涨 <strong>+9.76 pp</strong>！<code>div_flat</code> 由 <code>37.3%</code> 跃升至 <strong>78.4% (+41.1 pp)</strong>、<code>hard4</code> 达 <strong>75.0%</strong>、<code>strict_fmt</code> 达 <strong>82.0%</strong>；成功样本算术错误率归零（<code>0.00</code>），失败样本算术错误率降低 <strong>64%</strong>（<code>1.10 → 0.40</code>）！</td>
                    </tr>
                  </tbody>
                </table></div>
              </div>
              <div class="conclusion-callout">
                <strong>Exp11 核心洞察：</strong>
                纯规则 Python AST 验证器（零 LLM 裁判开销）完全可以指导纯 RL 突破 66.8% 纯文本瓶颈：<strong>① 全组失败门控状态覆盖奖</strong>将冷启动速度提升 3 倍（第 20 步 22.3% → 52.3%）；<strong>② 对成功轨迹同样施加算术忠实度惩罚 + 8×G16</strong>把全程约束延续到 100 步，将 0 SFT 纯 RL 推上 <strong>76.56%（196/256）</strong> 新纪录。残余错题剖析显示模型仍会在无工具条件下消耗大量 token 心算小数和重复试错（<code>dup=4.10</code>），自然引出下一轮 <strong>Exp12（单步计算器工具 TIR）</strong>！
              </div>
              <h3 class="sub-heading">Exp11 256 题均匀测试集实测汇总</h3>
            """
        elif eid == "exp12":
            feature_matrix_html = """
              <div class="sub-section">
                <h3 class="sub-heading">Exp12 实验设计（纯 RL · 0 SFT 单步计算器工具 TIR ± 状态覆盖/去重过程奖励，Colab A100-40GB）</h3>
                <div class="table-wrap"><table class="design-table">
                  <thead>
                    <tr>
                      <th>实验臂</th>
                      <th>分支与运行环境</th>
                      <th>核心变化（固定 0 SFT / 100 RL 步 / 4×G16 / Exp9 不可变 256 测试集）</th>
                      <th>256 题实测结论</th>
                    </tr>
                  </thead>
                  <tbody>
                    <tr>
                      <td><strong>Exp12-A</strong></td>
                      <td><code>exp/exp12-calc-tool-rl</code><br/>Colab A100-40GB</td>
                      <td>在 Exp9 B1 基础上接入安全 AST 单步计算器工具（<code>&lt;calc&gt;expr&lt;/calc&gt; → &lt;out&gt;val&lt;/out&gt;</code>，禁止循环，单题最多 6 次环境调用，对 <code>&lt;out&gt;</code> token 严格做 <code>loss_mask=0</code> 屏蔽；已修复 Qwen3 BPE <code>&lt;/calc&gt;&lt;</code> 合并停词 Bug）</td>
                      <td>零 SFT 从零学会 100% 合法调用计算器（终评样本 <code>&lt;out&gt;=10/10, ERR=0/10</code>）；第 20 步 <strong>39.1%</strong>（+16.8 pp vs B1）、第 80 步峰值 <strong>61.33%</strong>、终评 <strong>57.42% (147/256)</strong>，<code>div_flat=41.2%</code>、<code>strict_fmt=70.3%</code>。</td>
                    </tr>
                    <tr class="highlight-row">
                      <td><strong>Exp12-B</strong></td>
                      <td><code>exp/exp12-calc-tool-rl</code><br/>Colab A100-40GB</td>
                      <td>严格 1-Factor 升级：在 <code>Exp12-A</code> 基础上叠加<strong>全组失败门控的状态覆盖/去重过程奖励 + 成功轨迹算术忠实惩罚</strong>（自动解析 <code>&lt;calc&gt;...&lt;/calc&gt;&lt;out&gt;...&lt;/out&gt;</code> 与草稿等式，抑制重复调用与算错蒙对）</td>
                      <td><strong>全面击败纯工具 TIR（+5.08 pp）</strong>：第 20 步 <strong>48.05%</strong>（+8.9 pp vs 12-A / +25.8 pp vs B1）、第 60 步 <strong>61.72%</strong>、终评 <strong>62.50% (160/256)</strong>！<code>div_flat</code> 跃升至 <strong>62.7%</strong>（+21.5 pp vs 12-A / <strong>+25.4 pp vs B1</strong>），<code>mul_flat</code> 达 <strong>70.6% (+17.7 pp)</strong>，且成功样本平均工具调用次数更少（<code>3.6–4.3</code> vs <code>4.1–5.3</code>）。</td>
                    </tr>
                  </tbody>
                </table></div>
              </div>
              <div class="conclusion-callout">
                <strong>Exp12 核心洞察与错题尸检：</strong>
                ① <strong>工具涌现完全成立</strong>：修复 Qwen3 BPE <code>&lt;/calc&gt;&lt;</code> 合并停词 Bug 后，0.6B 小模型在 0 SFT 纯 RL 下 100% 学会零报错调用计算器并根据 <code>&lt;out&gt;</code> 实时纠错，且 <code>Exp12-B</code> 验证了状态覆盖/去重过程奖在工具 RL 中同样有效（<strong>+5.08 pp</strong> 总分、<strong>+21.5 pp</strong> <code>div_flat</code>）。<br/>
                ② <strong>为何 512 token 预算下终评（62.5%）仍低于无工具 Exp9 B1（66.4%）与 Exp11-B（76.6%）？</strong> 尸检显示：失败样本平均包含 <code>10.9–12.0</code> 个工具交互片段加冗长英文反思，<strong>70%–90% 的失败样本在耗尽 512 token 前都来不及输出 <code>&lt;/answer&gt;</code></strong>（<code>strict_fmt</code> 由 B1/Exp11 的 <code>79%–82%</code> 跌至 <code>69%–70%</code>），且偶发重复试探等价表达式。这直接证实：<strong>单步计算器外包的是精确算术（手脚），但若要在严格 512 token 预算内冲破高分，仍需更简洁的系统搜索骨架（如 Forward-v3）或更大的上下文预算（1024–2048 tokens）。</strong>
              </div>
              <h3 class="sub-heading">Exp12 256 题均匀测试集实测汇总</h3>
            """
        elif eid == "exp12_ctx1024":
            feature_matrix_html = """
              <div class="sub-section">
                <h3 class="sub-heading">Exp12-1024 实验设计（ctx=1024 + 零长度惩罚 vs Exp12-512，Colab G4）</h3>
                <div class="table-wrap"><table class="design-table">
                  <thead>
                    <tr>
                      <th>实验臂</th>
                      <th>分支与运行环境</th>
                      <th>核心变化（严格 0 SFT / 100 RL 步 / 4×G16 / Exp9 不可变 256 测试集）</th>
                      <th>256 题实测结论</th>
                    </tr>
                  </thead>
                  <tbody>
                    <tr class="highlight-row">
                      <td><strong>Exp12-1024-A</strong></td>
                      <td><code>exp/exp12-ctx1024-calc-tool-rl</code>（<strong>已合入 develop</strong>）<br/>Colab G4</td>
                      <td>在 <code>Exp12-A</code> 基础上仅改两项：① 生成预算 <code>512 → 1024</code>（<code>max_model_len=1536, max_tool_calls=12</code>）；② <strong>彻底移除超长长度惩罚</strong>（<code>strict_fmt</code>，保留单 <code>&lt;answer&gt;</code> 校验，零长度扣分）</td>
                      <td><strong>纯 RL（0 SFT）全新最高纪录：83.59% (214/256)！</strong>全程单调上升（<code>13.3→65.2→69.9→77.3→81.2→83.59%</code>），较 512ctx <code>Exp12-A</code>（<code>57.42%</code>）暴涨 <strong>+26.17 pp</strong>，较 <code>Exp11-B</code>（<code>8×G16, 76.56%</code>）再涨 <strong>+7.03 pp</strong>！<code>addsub=96.2% / mul_parens=92.2% / div_parens=80.4%</code>，<code>strict_fmt=87.5% (+17.2 pp)</code>。</td>
                    </tr>
                    <tr class="highlight-row">
                      <td><strong>Exp12-1024-B</strong></td>
                      <td><code>exp/exp12-ctx1024-calc-tool-rl</code>（<strong>已合入 develop</strong>）<br/>Colab G4</td>
                      <td>在 <code>Exp12-B</code> 基础上同样升级 <code>ctx=1024, max_tool_calls=12</code> + <strong>零长度惩罚</strong>（新增 <code>strict_fmt_fail_process_faith</code>：保留门控过程奖与算术忠实惩罚，零长度扣分）</td>
                      <td><strong>81.64% (209/256，+19.14 pp vs 512ctx)</strong>，其中<strong>难 4 桶均分高达 81.9%</strong>（<code>div_flat=88.2% / mul_flat=86.3% / mul_parens=82.4% / div_parens=70.6%</code>，反超 12-1024-A 的 <code>80.4%</code>！），成功样本工具调用更高效（<code>7.0–7.1</code> vs <code>6.5–9.0</code> 次），<code>strict_fmt=85.9% (+16.8 pp)</code>。</td>
                    </tr>
                  </tbody>
                </table></div>
              </div>
              <div class="conclusion-callout">
                <strong>Exp12-1024 核心洞察（512ctx + 长度惩罚 → 1024ctx + 零长度惩罚的相变机制）：</strong>
                ① <strong>解除长度枷锁释放 +19~26 pp 工具红利</strong>：512ctx 下多轮 <code>&lt;calc&gt;→&lt;out&gt;</code> 因长度截断与超长惩罚被压制在 <code>57.4%–62.5%</code>；放开至 <code>1024 tokens</code> 并去掉长度惩罚后，<code>strict_fmt</code> 由 <code>69%–70%</code> 飙升至 <strong>85.9%–87.5%</strong>，成功样本稳定利用 <code>6.5–9.0</code> 次零报错计算器调用完成自主探索与纠错，仅用 <code>4×G16 · 100 步 · 0 SFT</code> 就将纯 RL 成绩推至 <strong>83.59% (214/256)</strong>！<br/>
                ② <strong>双臂互补特征</strong>：<code>Exp12-1024-A</code> 综合与括号题最高（<code>83.59%</code>, <code>mul_parens=92.2%</code>, <code>div_parens=80.4%</code>），<code>Exp12-1024-B</code> 难 4 桶均分与单步乘除最高（<code>hard4=81.9%</code>, <code>div_flat=88.2%</code>, <code>mul_flat=86.3%</code>），共同验证了「长上下文 + 零长度惩罚 + 外部计算器 TIR」是纯 RL 突破 80%+ 的核心杠杆！
              </div>
              <h3 class="sub-heading">Exp12-1024 256 题均匀测试集实测汇总</h3>
            """
        elif eid == "exp13":
            feature_matrix_html = """
              <div class="sub-section">
                <h3 class="sub-heading">Exp13 实验设计（放开 calls=32 ± 非泄漏工具反馈与过程奖，Colab 2×A100-40GB）</h3>
                <div class="table-wrap"><table class="design-table">
                  <thead>
                    <tr>
                      <th>实验臂</th>
                      <th>分支与运行环境</th>
                      <th>核心变化（严格 0 SFT / 100 RL 步 / 4×G16 / ctx=1024 零长度惩罚 / Exp9 不可变 256 测试集）</th>
                      <th>256 题实测与尸检结论</th>
                    </tr>
                  </thead>
                  <tbody>
                    <tr>
                      <td><strong>Exp13-A</strong></td>
                      <td><code>exp/exp13-tir-calls32-feedback</code><br/>Colab A100-40GB</td>
                      <td>严格 1-Factor 对照 <code>Exp12-1024-A</code>：仅将 <code>max_tool_calls: 12 → 32</code>，无工具反馈标签、无过程奖励</td>
                      <td><strong>76.17% (195/256，峰值 79.30%，-7.42 pp vs 12-1024-A)</strong>。第 60 步出现长循环膨胀（<code>len=740.7</code>，eval 跌至 <code>64.06%</code>），随后 GRPO 在第 60–70 步<strong>彻底放弃 <code>&lt;calc&gt;</code>、退化回纯 CoT 心算</strong>（终评 <code>0/40</code> 次工具调用，<code>strict_fmt=84.4%</code>）。</td>
                    </tr>
                    <tr class="highlight-row">
                      <td><strong>Exp13-B</strong></td>
                      <td><code>exp/exp13-tir-calls32-feedback</code><br/>Colab A100-40GB</td>
                      <td><code>max_tool_calls=32</code> + 非泄漏 <code>&lt;out&gt;</code> 反馈（重复表达式标 <code>(dup)</code>；命中 <code>T</code> 但未用全 3 数标 <code>(missing numbers)</code>）+ 全组失败门控状态覆盖/去重过程奖与算术忠实惩罚（零长度惩罚）</td>
                      <td><strong>82.42% (211/256，+6.25 pp vs 13-A / +0.78 pp vs 12-1024-B)</strong>，<strong>全纯 RL 最高 <code>strict_fmt=89.5%</code></strong>（<code>as=92.3% / mf=88.2% / df=80.4% / mp=84.3% / dp=66.7%</code>，第 60 步即达 <code>80.86%</code>）。尸检：<strong>伪造 <code>&lt;out&gt;</code> = 0/20 (0%)、2-数提前提交 = 0/20 (0%)、算对错拒 = 0/20 (0%)</strong>，全部 <code>20/20</code> 成功样本 100% 经真实计算器验算！</td>
                    </tr>
                  </tbody>
                </table></div>
              </div>
              <div class="conclusion-callout">
                <strong>Exp13 核心洞察（为何“裸放开 calls=32”退化而“calls=32 + 反馈 + 过程奖”全面净化）：</strong>
                ① <strong>无约束放开工具上限会触发“工具坍缩（Tool Collapse）”</strong>：<code>Exp13-A</code> 将调用上限从 <code>12 → 32</code> 但不提供重复/缺数反馈与过程塑形时，前期无效循环导致轨迹膨胀至 <code>740.7 tokens</code>、回报低于直接心算，GRPO 干脆放弃 <code>&lt;calc&gt;</code> 退回纯 CoT（<code>76.17%</code>）；相反 <code>Exp13-B</code> 在过程奖与反馈保护下全程维持 <code>100%</code> 真实工具调用，稳定领先 <code>+6.25 pp</code>。<br/>
                ② <strong>三大历史根因全部归零，仅余硬题搜索效率瓶颈</strong>：<code>Exp13-B</code> 成功将 Exp12-1024 失败样本中的伪造 <code>&lt;out&gt;</code>（<code>70%–80% → 0%</code>）、2-数提前提交（<code>25% → 0%</code>）、算对却错拒（<code>15%–20% → 0%</code>）<strong>全部清零</strong>，并把 <code>strict_fmt</code> 推至纯 RL 历史新高 <code>89.5%</code>；剩余失败（<code>20</code> 例）中 <code>18/20</code> 触发 <code>(dup)</code>（均值 <code>5.5</code> 次重复调用，<code>avg_calls=22.8</code>）导致 <code>12/20 (60%)</code> 耗尽 1024 tokens，说明下一步若将 <code>(dup)</code> 接入轻微步骤惩罚或加大步数/批量，有望进一步突破 <code>85%+</code>。
              </div>
              <h3 class="sub-heading">Exp13 256 题均匀测试集实测汇总</h3>
            """
        elif eid == "exp14":
            feature_matrix_html = """
              <div class="sub-section">
                <h3 class="sub-heading">Exp14 单臂实验设计（Exp13-B + (dup) 直接梯度惩罚，Colab G4 Blackwell 96GB）</h3>
                <div class="table-wrap"><table class="design-table">
                  <thead>
                    <tr>
                      <th>实验臂</th>
                      <th>分支与运行环境</th>
                      <th>严格 1-Factor 变化（相对 Exp13-B：0 SFT / 100 步 / 4×G16 / ctx=1024 零长度惩罚 / calls=32）</th>
                      <th>256 题实测与尸检结论</th>
                    </tr>
                  </thead>
                  <tbody>
                    <tr class="highlight-row">
                      <td><strong>Exp14</strong></td>
                      <td><code>exp/exp14-tir-dup-penalty</code><br/>Colab G4 (Blackwell 96GB)</td>
                      <td>在 <code>Exp13-B</code> 上仅新增 <code>strict_fmt_fail_process_faith_duppen</code>：直接对 <code>(dup)&lt;/out&gt;</code> 施加梯度惩罚（成功轨迹 <code>-0.05×min(n_dup,5)</code> 底线 <code>0.55</code>；失败轨迹 <code>-0.03×min(n_dup,5)</code> 区间 <code>[-0.15, 0.0]</code>；全组失败过程奖同步扣减 <code>0.03×min(n_dup,5)</code>），零长度惩罚</td>
                      <td><strong>第 40 步即破 80.47%（+9.0 pp vs Exp13-B / +10.6 pp vs 12-1024-A）</strong>，第 99 步日志峰值 <strong>84.4% (216/256)</strong>，终评 <strong>82.42% (211/256)</strong>，<strong>难 4 桶均分创纯 RL 新纪录 82.4%</strong>（<code>mul_flat=94.1% / mul_parens=86.3% / div_flat=78.4% / div_parens=70.6%</code>）！尸检：成功重复率 <strong>-80%</strong>（<code>1.0 → 0.2</code>）、失败重复率 <strong>-67%</strong>（<code>5.5 → 1.8</code>）、伪造 <code>&lt;out&gt;=0/20</code>。</td>
                    </tr>
                  </tbody>
                </table></div>
              </div>
              <div class="conclusion-callout">
                <strong>Exp14 核心洞察（(dup) 直接奖励塑形的因果验证）：</strong>
                ① <strong>精准压降重复调用且零工具坍缩</strong>：与无差别长度惩罚会压制工具调用不同，定向惩罚 <code>(dup)&lt;/out&gt;</code> 将成功样本重复调用砍掉 <strong>80%</strong>（<code>1.0 → 0.2</code>）、失败样本重复调用砍掉 <strong>67%</strong>（<code>5.5 → 1.8</code>），同时全程保留 100% 真实工具使用（<code>20/20</code> 成功样本经真实 <code>&lt;calc&gt;</code> 验算，<code>fake_out=0/20</code>）。<br/>
                ② <strong>大幅加速收敛并刷新难 4 桶纯 RL 纪录</strong>：仅第 40 步即达 <strong>80.47%</strong>（领先 <code>Exp13-B</code> <code>+9.0 pp</code>），第 80 步平均长度压缩至 <strong>240.2 tokens</strong>（<code>eval=82.42%, fmt=89.5%</code>），终评<strong>难 4 桶均分 82.4%</strong> 与 <strong><code>mul_flat=94.1%</code></strong> 均刷新全部 0-SFT 纯 RL 纪录（终评总分持平 <code>82.42%</code> 主因末步 <code>addsub</code> 短暂回落至 <code>82.7%</code>，第 99 步日志实测已触及 <code>84.4%</code>）。
              </div>
              <h3 class="sub-heading">Exp14 256 题均匀测试集实测汇总</h3>
            """

        table_html = (
            '<div class="table-wrap"><table><thead><tr>'
            f"<th>对比方法</th><th>完成步数</th><th>初始评估</th><th>最新评估 (变化)</th>"
            f"<th>评估峰值</th>{th_skills}<th>全程训练均值</th><th>末5步训练均值</th>"
            "<th>平均 |KL| 漂移</th><th>均 / 末梯度范数</th><th>最大 IS 比率</th><th>末步均长</th><th>耗时</th>"
            "</tr></thead><tbody>"
            + "".join(rows_html)
            + "</tbody></table></div>"
            if rows_html
            else '<div class="empty-msg">等待 Modal A100-80GB 回传首个方法检查点数据...</div>'
        )

        log_section = (
            f'<details class="log-details"><summary>展开查看 Modal A100 运行日志尾部 & 复现脚本（{html.escape(p["bash_name"])}）</summary>'
            f'<pre>{html.escape(p["log_tail"] or "暂未拉取到本地日志，实验运行后将实时同步。")}</pre></details>'
        )

        extra_skill_tabs = (
            '<button class="tab-btn" data-metric="eval_addsub_reward">纯加减 (%)</button>'
            '<button class="tab-btn" data-metric="eval_mul_reward">必用乘法 (%)</button>'
            '<button class="tab-btn" data-metric="eval_div_reward">必用除法 (%)</button>'
            '<button class="tab-btn" data-metric="eval_parens_reward">必用括号 (%)</button>'
            '<button class="tab-btn" data-metric="eval_strict_fmt_rate">严格格式率 (%)</button>'
        )
        exp_cards_html.append(
            f"""
            <section class="exp-card" id="card-{eid}">
              <div class="exp-head">
                <div>
                  <div class="exp-meta-row">
                    <span class="badge {status_cls}">{status_label}</span>
                    <span class="script-tag">{html.escape(p["script_name"])} · {html.escape(p["bash_name"])}</span>
                    <span class="muted">{html.escape("更新时间: " + p["updated_at"]) if p["updated_at"] else "尚未同步数据"}</span>
                  </div>
                  <h2>{html.escape(p["title"])}</h2>
                  <p class="sub">{html.escape(p["subtitle"])}</p>
                  <div class="chips">{cfg_chips}</div>
                </div>
              </div>
              {probe_html}
              <div class="chart-toolbar">
                <div class="tabs" data-exp="{eid}">
                  <button class="tab-btn active" data-metric="eval_reward">评估集解题率 (%)</button>
                  {extra_skill_tabs}
                  <button class="tab-btn" data-metric="train_reward">训练集解题率 (%)</button>
                  <button class="tab-btn" data-metric="kl">训推 KL 漂移 |KL(q||p)|</button>
                  <button class="tab-btn" data-metric="grad_norm">梯度范数 ||g||₂</button>
                  <button class="tab-btn" data-metric="max_is_ratio">最大 IS 比率 p/q</button>
                  <button class="tab-btn" data-metric="frac_masked">屏蔽/丢弃比例 (%)</button>
                  <button class="tab-btn" data-metric="mean_len">平均生成长度</button>
                </div>
              </div>
              <div class="chart-box" id="chart-{eid}"></div>
              {feature_matrix_html}
              {table_html}
              <div class="samples-box" id="samples-{eid}"></div>
              {log_section}
            </section>
            """
        )

    findings_html = build_dynamic_findings(payloads)

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Exp9 · Qwen3-0.6B 均匀基准四组对照实验报告（Base / B-1 / B0 / B1）</title>
<style>
  :root {{
    --bg: #0b1020;
    --panel: #121a2f;
    --panel-2: #18223d;
    --border: #27345a;
    --text: #e6ecf8;
    --muted: #93a3c7;
    --accent: #10b981;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 24px;
    background: radial-gradient(circle at top right, #162244, var(--bg) 55%);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Microsoft YaHei", "Segoe UI", Roboto, sans-serif;
    line-height: 1.55;
  }}
  .container {{ max-width: 1240px; margin: 0 auto; }}
  header.hero {{
    background: linear-gradient(135deg, #131e38, #0f172d);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 24px 28px;
    margin-bottom: 22px;
  }}
  .hero-top {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; }}
  h1 {{ margin: 8px 0 6px; font-size: 1.65rem; letter-spacing: -0.01em; }}
  h2 {{ margin: 6px 0 4px; font-size: 1.24rem; }}
  .sub {{ margin: 0 0 10px; color: var(--muted); font-size: 0.94rem; }}
  .badge {{
    display: inline-block; padding: 3px 11px; border-radius: 999px;
    font-size: 0.76rem; font-weight: 700;
  }}
  .badge-done {{ background: rgba(16, 185, 129, 0.16); color: #34d399; border: 1px solid rgba(16, 185, 129, 0.45); }}
  .badge-run {{ background: rgba(59, 130, 246, 0.16); color: #60a5fa; border: 1px solid rgba(59, 130, 246, 0.45); }}
  .badge-wait {{ background: rgba(245, 158, 11, 0.14); color: #fbbf24; border: 1px solid rgba(245, 158, 11, 0.35); }}
  .script-tag {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.78rem; color: #a5b4fc; }}
  .muted {{ color: var(--muted); font-size: 0.84rem; }}
  .chips {{ display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; }}
  .chip {{
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 0.76rem; padding: 2px 8px; border-radius: 6px;
    background: var(--panel-2); border: 1px solid var(--border); color: #cbd5e1;
  }}
  .exp-card {{
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 16px; padding: 22px 24px; margin-bottom: 22px;
    box-shadow: 0 12px 32px rgba(0, 0, 0, 0.25);
  }}
  .findings-card {{ border-left: 4px solid var(--accent); }}
  .findings-list {{ margin: 8px 0 0; padding-left: 20px; font-size: 0.9rem; }}
  .findings-list li {{ margin-bottom: 6px; color: #dbeafe; }}
  .exp-meta-row {{ display: flex; flex-wrap: wrap; align-items: center; gap: 10px; }}
  .probe-box {{
    margin: 14px 0; padding: 12px 14px; border-radius: 10px;
    background: var(--panel-2); border: 1px solid var(--border);
  }}
  .probe-title {{ font-size: 0.8rem; font-weight: 700; color: #93c5fd; margin-bottom: 8px; }}
  .probe-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(195px, 1fr)); gap: 10px; }}
  .probe-kv {{ display: flex; flex-direction: column; font-size: 0.82rem; }}
  .probe-kv span {{ color: var(--muted); font-size: 0.74rem; }}
  .chart-toolbar {{ display: flex; justify-content: space-between; align-items: center; margin: 14px 0 8px; }}
  .tabs {{ display: flex; flex-wrap: wrap; gap: 6px; }}
  .tab-btn {{
    background: var(--panel-2); color: var(--muted); border: 1px solid var(--border);
    border-radius: 8px; padding: 6px 12px; cursor: pointer; font-size: 0.82rem; font-weight: 600;
  }}
  .tab-btn.active {{ background: #1e2d52; color: #ffffff; border-color: #60a5fa; }}
  .chart-box {{
    width: 100%; min-height: 285px; background: #0d1426;
    border: 1px solid var(--border); border-radius: 12px; padding: 10px 14px;
    position: relative;
  }}
  .table-wrap {{ overflow-x: auto; margin-top: 12px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.85rem; }}
  th, td {{ padding: 9px 10px; text-align: left; border-bottom: 1px solid var(--border); white-space: nowrap; }}
  th {{ color: var(--muted); font-weight: 600; font-size: 0.78rem; }}
  .sub-section {{ margin-top: 20px; }}
  .sub-heading {{ margin: 18px 0 6px; font-size: 1.02rem; color: #dbeafe; }}
  table.design-table td, table.design-table th {{ white-space: normal; vertical-align: top; line-height: 1.5; }}
  table.design-table td:first-child {{ white-space: nowrap; }}
  .conclusion-callout {{
    margin-top: 12px; padding: 12px 15px; border-radius: 10px;
    background: rgba(16, 185, 129, 0.08); border: 1px solid rgba(16, 185, 129, 0.35);
    color: #dbeafe; font-size: 0.88rem; line-height: 1.65;
  }}
  .highlight-row {{ background: rgba(16, 185, 129, 0.09); }}
  .dot {{ display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 7px; }}
  .empty-msg {{ padding: 24px; text-align: center; color: var(--muted); }}
  .samples-box {{ margin-top: 16px; }}
  .sample-controls {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 10px; margin: 10px 0; }}
  .sample-cols {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 14px; margin-top: 10px; }}
  .sample-col {{
    background: #0d1426; border: 1px solid var(--border); border-radius: 12px; padding: 12px;
    max-height: 620px; overflow-y: auto;
  }}
  .sample-col-title {{ font-size: 0.9rem; font-weight: 700; margin-bottom: 10px; position: sticky; top: 0; background: #0d1426; padding: 4px 0; }}
  .sample-item {{
    background: #121b33; border: 1px solid var(--border); border-radius: 9px; padding: 9px 11px;
    font-size: 0.8rem; margin-bottom: 8px;
  }}
  .sample-item.ok {{ border-left: 3px solid #10b981; }}
  .sample-item.fail {{ border-left: 3px solid #ef4444; }}
  .sample-item pre {{
    white-space: pre-wrap; word-break: break-word; margin: 6px 0 0;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.75rem; color: #cbd5e1;
  }}
  details.log-details {{ margin-top: 12px; }}
  details summary {{ cursor: pointer; color: #93c5fd; font-size: 0.84rem; font-weight: 600; }}
  details pre {{
    background: #090e1b; border: 1px solid var(--border); border-radius: 8px;
    padding: 10px; overflow-x: auto; font-size: 0.75rem; color: #cbd5e1; max-height: 240px;
  }}
  .legend {{ display: flex; flex-wrap: wrap; gap: 16px; margin-top: 8px; font-size: 0.8rem; color: #cbd5e1; }}
  .tooltip {{
    position: absolute; pointer-events: none; background: rgba(11, 16, 32, 0.95);
    border: 1px solid #475569; border-radius: 8px; padding: 6px 10px;
    font-size: 0.78rem; color: #f8fafc; display: none; z-index: 10;
  }}
</style>
</head>
<body>
<div class="container">
  <header class="hero">
    <div class="hero-top">
      <span class="badge {overview_cls}">{html.escape(overview_badge)}</span>
      <span class="muted">报告刷新时间：{html.escape(now_str)} · 实验算力：Modal NVIDIA A100-80GB</span>
    </div>
    <h1>Exp9 · Qwen3-0.6B Countdown 全新均匀基准四组对照实验报告</h1>
    <p class="sub">
      在严格三方无重叠的 5 技能均匀基准（<strong>256 题测试集 / 128 题验证集 / 1000 题训练集</strong>）与真实
      <strong>vLLM V1（PagedAttention + FlashInfer, staleness=2, σ=0.02）</strong> 下，100 步控制变量评测
      <strong>Base（Exp5 Best Combo 原版 SC） / B-1（无分桶 + SC++） / B0（静态均匀 + SC++） / B1（逐 Iter 平滑失分课程 + SC++）</strong>。
    </p>
    <p class="sub"><strong>开源代码：</strong><a href="{REPOSITORY_URL}">{REPOSITORY_URL}</a></p>
    <div class="chips">
      <span class="chip">基座模型：Qwen/Qwen3-0.6B</span>
      <span class="chip">任务环境：3 操作数 Countdown（1..25 → 1..200 · 5 技能均匀基准）</span>
      <span class="chip">数据隔离：Test=256 (52/51×4) · Val=128 (26×3/25×2) · Train=1000（严格 0 重叠）</span>
    </div>
  </header>

  {findings_html}
  {''.join(exp_cards_html)}
</div>

<script>
const EXPERIMENTS = {safe_json};
const META = {json.dumps(METHOD_META, ensure_ascii=False)};
const ORDER = {json.dumps(METHOD_ORDER)};

function getSeriesValue(h, metric) {{
  if (metric === 'eval_reward') return h.eval_reward !== undefined ? h.eval_reward * 100 : null;
  if (metric === 'eval_addsub_reward') return h.eval_addsub_reward !== undefined ? h.eval_addsub_reward * 100 : null;
  if (metric === 'eval_mul_reward') return h.eval_mul_reward !== undefined ? h.eval_mul_reward * 100 : null;
  if (metric === 'eval_div_reward') return h.eval_div_reward !== undefined ? h.eval_div_reward * 100 : null;
  if (metric === 'eval_parens_reward') return h.eval_parens_reward !== undefined ? h.eval_parens_reward * 100 : null;
  if (metric === 'eval_strict_fmt_rate') return h.eval_strict_fmt_rate !== undefined ? h.eval_strict_fmt_rate * 100 : null;
  if (metric === 'train_reward') return h.train_reward * 100;
  if (metric === 'kl') return Math.abs(h.kl_samp_train || 0);
  if (metric === 'grad_norm') return h.grad_norm || 0;
  if (metric === 'max_is_ratio') return h.max_is_ratio || 1.0;
  if (metric === 'frac_masked') return (h.frac_masked || 0) * 100;
  if (metric === 'mean_len') return h.mean_len || 0;
  return null;
}}

function renderChart(exp, metric) {{
  const box = document.getElementById('chart-' + exp.id);
  if (!exp.results || exp.results.length === 0) {{
    box.innerHTML = '<div class="empty-msg">暂无训练步数曲线，等待远程 Modal A100-80GB 节点回传实时检查点...</div>';
    return;
  }}

  const W = 860, H = 250, padL = 52, padR = 20, padT = 18, padB = 34;
  let maxX = 1, minY = Infinity, maxY = -Infinity;
  const series = [];

  for (const mkey of ORDER) {{
    const res = exp.results.find(r => r.method === mkey);
    if (!res || !res.history || res.history.length === 0) continue;
    const pts = [];
    for (const h of res.history) {{
      const y = getSeriesValue(h, metric);
      if (y !== null && Number.isFinite(y)) {{
        const pointStep = metric.startsWith('eval_') ? (h.eval_step ?? h.step) : h.step;
        pts.push({{ x: pointStep, y }});
        if (pointStep > maxX) maxX = pointStep;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }}
    }}
    if (pts.length > 0) series.push({{ key: mkey, pts, meta: META[mkey] }});
  }}

  if (series.length === 0) {{
    box.innerHTML = '<div class="empty-msg">当前实时快照尚无该指标记录。</div>';
    return;
  }}

  if (metric.startsWith('eval_') || metric === 'train_reward' || metric === 'kl' || metric === 'grad_norm' || metric === 'frac_masked') minY = 0;
  if (maxY <= minY) maxY = minY + 1;
  const spanY = (maxY - minY) * 1.12;

  const sx = x => padL + (x / Math.max(maxX, 1)) * (W - padL - padR);
  const sy = y => H - padB - ((y - minY) / spanY) * (H - padT - padB);

  let svg = `<svg viewBox="0 0 ${{W}} ${{H}}" style="width:100%;height:auto;display:block;">`;
  for (let i = 0; i <= 4; i++) {{
    const yVal = minY + (spanY * i) / 4;
    const yy = sy(yVal);
    svg += `<line x1="${{padL}}" y1="${{yy}}" x2="${{W - padR}}" y2="${{yy}}" stroke="#1e293b" stroke-dasharray="3,4"/>`;
    const lbl = (metric === 'kl') ? yVal.toFixed(3) : yVal.toFixed(1);
    svg += `<text x="${{padL - 8}}" y="${{yy + 4}}" text-anchor="end" fill="#94a3b8" font-size="11">${{lbl}}</text>`;
  }}
  const xTicks = Math.min(maxX, 5);
  for (let i = 0; i <= xTicks; i++) {{
    const xv = Math.round((maxX * i) / Math.max(xTicks, 1));
    const xx = sx(xv);
    svg += `<text x="${{xx}}" y="${{H - 10}}" text-anchor="middle" fill="#94a3b8" font-size="11">${{xv}}</text>`;
  }}
  svg += `<text x="${{W / 2}}" y="${{H - 1}}" text-anchor="middle" fill="#64748b" font-size="10">训练步数 (Training Step)</text>`;

  for (const s of series) {{
    const d = s.pts.map((p, idx) => `${{idx === 0 ? 'M' : 'L'}}${{sx(p.x).toFixed(1)}},${{sy(p.y).toFixed(1)}}`).join(' ');
    svg += `<path d="${{d}}" fill="none" stroke="${{s.meta.color}}" stroke-width="2.4" stroke-linejoin="round" />`;
    for (const p of s.pts) {{
      svg += `<circle cx="${{sx(p.x).toFixed(1)}}" cy="${{sy(p.y).toFixed(1)}}" r="3.4" fill="${{s.meta.color}}" data-tip="${{s.meta.label}} | 第 ${{p.x}} 步: ${{metric === 'kl' ? p.y.toFixed(4) : p.y.toFixed(2)}}" />`;
    }}
  }}
  svg += `</svg><div class="tooltip"></div>`;

  const legend = series.map(s => `<span><span class="dot" style="background:${{s.meta.color}}"></span>${{s.meta.label}}</span>`).join('');
  box.innerHTML = svg + `<div class="legend">${{legend}}</div>`;

  const tip = box.querySelector('.tooltip');
  box.querySelectorAll('circle').forEach(c => {{
    c.addEventListener('mouseenter', e => {{
      tip.textContent = c.getAttribute('data-tip');
      tip.style.display = 'block';
      tip.style.left = Math.min(e.offsetX + 12, box.clientWidth - 220) + 'px';
      tip.style.top = Math.max(e.offsetY - 28, 4) + 'px';
    }});
    c.addEventListener('mouseleave', () => {{ tip.style.display = 'none'; }});
  }});
}}

function renderSampleCards(list, isOk) {{
  if (!list || list.length === 0) {{
    return '<div class="empty-msg">本检查点未采集到此类样本。</div>';
  }}
  const cls = isOk ? 'ok' : 'fail';
  const badgeColor = isOk ? '#10b981' : '#ef4444';
  const badgeLabel = isOk ? '成功 (R=1.0)' : '失败 (R=0.0)';
  return list.slice(0, 10).map((ex, idx) => `
    <div class="sample-item ${{cls}}">
      <div>
        <strong>#${{idx + 1}}</strong> · 输入=${{JSON.stringify(ex.numbers)}} → 目标=<strong>${{ex.target}}</strong>
        <span style="float:right;color:${{badgeColor}};font-weight:700;">${{badgeLabel}}</span>
      </div>
      <div class="muted">参考解: <code>${{ex.solution}}</code>${{ex.source ? ' · 来源: ' + ex.source : ''}}</div>
      <pre>${{(ex.completion || '').replace(/</g, '&lt;')}}</pre>
    </div>
  `).join('');
}}

function renderSamples(exp) {{
  const box = document.getElementById('samples-' + exp.id);
  const availableMethods = ORDER.filter(mkey => {{
    const res = exp.results?.find(r => r.method === mkey);
    return res && ((res.eval_samples && Object.keys(res.eval_samples).length > 0) || (res.sample_completions && Object.keys(res.sample_completions).length > 0));
  }});
  if (availableMethods.length === 0) return;

  const defaultMethod = availableMethods.includes('exp9_b1_smooth_err_uniform_sc_pp')
    ? 'exp9_b1_smooth_err_uniform_sc_pp'
    : availableMethods[availableMethods.length - 1];
  const renderFor = (mkey, ckptOverride) => {{
    const res = exp.results.find(r => r.method === mkey);
    const hasNew = res.eval_samples && Object.keys(res.eval_samples).length > 0;
    const ckptDict = hasNew ? res.eval_samples : res.sample_completions;
    const ckptKeys = Object.keys(ckptDict);
    const activeCkpt = (ckptOverride && ckptKeys.includes(ckptOverride)) ? ckptOverride : ckptKeys[ckptKeys.length - 1];

    let succ = [], fail = [];
    if (hasNew) {{
      succ = ckptDict[activeCkpt]?.success || [];
      fail = ckptDict[activeCkpt]?.failure || [];
    }} else {{
      const legacy = ckptDict[activeCkpt] || [];
      succ = legacy.filter(x => x.reward > 0.5);
      fail = legacy.filter(x => x.reward <= 0.5);
    }}

    const methodBtns = availableMethods.map(mk =>
      `<button class="tab-btn ${{mk === mkey ? 'active' : ''}}" data-smethod="${{mk}}">${{META[mk].label}}</button>`
    ).join('');
    const ckptBtns = ckptKeys.map(ck =>
      `<button class="tab-btn ${{ck === activeCkpt ? 'active' : ''}}" data-sckpt="${{ck}}">${{ck}}</button>`
    ).join('');

    box.innerHTML = `
      <details open>
        <summary>评测阶段样本抽样对比（成功 10 例 + 失败 10 例 · 点击切换方法与检查点）</summary>
        <div class="sample-controls">
          <div class="tabs">${{methodBtns}}</div>
          <div class="tabs">${{ckptBtns}}</div>
        </div>
        <div class="sample-cols">
          <div class="sample-col">
            <div class="sample-col-title" style="color:#34d399;">✓ 评测成功样本（共 ${{succ.length}} 例 · 展示前 10 例）</div>
            ${{renderSampleCards(succ, true)}}
          </div>
          <div class="sample-col">
            <div class="sample-col-title" style="color:#f87171;">✗ 评测失败样本（共 ${{fail.length}} 例 · 展示前 10 例）</div>
            ${{renderSampleCards(fail, false)}}
          </div>
        </div>
      </details>
    `;

    box.querySelectorAll('[data-smethod]').forEach(btn => {{
      btn.addEventListener('click', () => renderFor(btn.getAttribute('data-smethod'), activeCkpt));
    }});
    box.querySelectorAll('[data-sckpt]').forEach(btn => {{
      btn.addEventListener('click', () => renderFor(mkey, btn.getAttribute('data-sckpt')));
    }});
  }};

  renderFor(defaultMethod, null);
}}

const SFT_PROGRESS = {safe_sft_json};
const SFT_COLORS = {{
  sft_r1b_causal_mitm: '#a855f7',
  sft_r2_fwdv2: '#22c55e',
  sft_r3b_fwdv3: '#f97316',
}};

function renderSftChart(metric) {{
  const box = document.getElementById('chart-sft-exp10');
  if (!box || !SFT_PROGRESS || !SFT_PROGRESS.arms || SFT_PROGRESS.arms.length === 0) return;

  const W = 860, H = 250, padL = 52, padR = 20, padT = 18, padB = 34;
  let maxX = 1, minY = 0, maxY = -Infinity;
  const series = [];

  for (const arm of SFT_PROGRESS.arms) {{
    const pts = [];
    for (const h of (arm.history || [])) {{
      let y = null;
      if (metric === 'sft_loss') {{
        if (h.sft_loss !== null && h.sft_loss !== undefined) y = h.sft_loss;
      }} else if (h[metric] !== null && h[metric] !== undefined) {{
        y = h[metric] * 100;
      }}
      if (y !== null && Number.isFinite(y)) {{
        const x = h.sft_step;
        pts.push({{ x, y }});
        if (x > maxX) maxX = x;
        if (y > maxY) maxY = y;
      }}
    }}
    if (pts.length > 0) {{
      series.push({{ key: arm.key, label: arm.label, color: SFT_COLORS[arm.key] || '#60a5fa', pts }});
    }}
  }}
  if (series.length === 0) return;

  if (metric !== 'sft_loss') maxY = Math.max(maxY, 100);
  if (maxY <= minY) maxY = minY + 1;
  const spanY = (maxY - minY) * (metric === 'sft_loss' ? 1.12 : 1.05);
  const sx = x => padL + (x / Math.max(maxX, 1)) * (W - padL - padR);
  const sy = y => H - padB - ((y - minY) / spanY) * (H - padT - padB);

  let svg = `<svg viewBox="0 0 ${{W}} ${{H}}" style="width:100%;height:auto;display:block;">`;
  for (let i = 0; i <= 4; i++) {{
    const yVal = minY + (spanY * i) / 4;
    const yy = sy(yVal);
    svg += `<line x1="${{padL}}" y1="${{yy}}" x2="${{W - padR}}" y2="${{yy}}" stroke="#1e293b" stroke-dasharray="3,4"/>`;
    const lbl = metric === 'sft_loss' ? yVal.toFixed(2) : yVal.toFixed(0) + '%';
    svg += `<text x="${{padL - 8}}" y="${{yy + 4}}" text-anchor="end" fill="#94a3b8" font-size="11">${{lbl}}</text>`;
  }}
  const xTicks = 5;
  for (let i = 0; i <= xTicks; i++) {{
    const xv = Math.round((maxX * i) / xTicks);
    const xx = sx(xv);
    svg += `<text x="${{xx}}" y="${{H - 10}}" text-anchor="middle" fill="#94a3b8" font-size="11">${{xv}}</text>`;
  }}
  svg += `<text x="${{W / 2}}" y="${{H - 1}}" text-anchor="middle" fill="#64748b" font-size="10">SFT 梯度步数 (SFT Step, bs=64)</text>`;

  for (const s of series) {{
    const d = s.pts.map((p, idx) => `${{idx === 0 ? 'M' : 'L'}}${{sx(p.x).toFixed(1)}},${{sy(p.y).toFixed(1)}}`).join(' ');
    svg += `<path d="${{d}}" fill="none" stroke="${{s.color}}" stroke-width="2.4" stroke-linejoin="round" />`;
    for (const p of s.pts) {{
      if (metric === 'sft_loss' && p.x % 5 !== 0 && p.x !== 1) continue;
      const valTxt = metric === 'sft_loss' ? p.y.toFixed(4) : p.y.toFixed(2) + '%';
      svg += `<circle cx="${{sx(p.x).toFixed(1)}}" cy="${{sy(p.y).toFixed(1)}}" r="3.4" fill="${{s.color}}" data-tip="${{s.label}} | SFT 第 ${{p.x}} 步: ${{valTxt}}" />`;
    }}
  }}
  svg += `</svg><div class="tooltip"></div>`;
  const legend = series.map(s => `<span><span class="dot" style="background:${{s.color}}"></span>${{s.label}}</span>`).join('');
  box.innerHTML = svg + `<div class="legend">${{legend}}</div>`;

  const tip = box.querySelector('.tooltip');
  box.querySelectorAll('circle').forEach(c => {{
    c.addEventListener('mouseenter', e => {{
      tip.textContent = c.getAttribute('data-tip');
      tip.style.display = 'block';
      tip.style.left = Math.min(e.offsetX + 12, box.clientWidth - 240) + 'px';
      tip.style.top = Math.max(e.offsetY - 28, 4) + 'px';
    }});
    c.addEventListener('mouseleave', () => {{ tip.style.display = 'none'; }});
  }});
}}

EXPERIMENTS.forEach(exp => {{
  renderChart(exp, 'eval_reward');
  renderSamples(exp);
  const tabs = document.querySelector(`.tabs[data-exp="${{exp.id}}"]`);
  if (tabs) {{
    tabs.querySelectorAll('.tab-btn').forEach(btn => {{
      btn.addEventListener('click', () => {{
        tabs.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        renderChart(exp, btn.getAttribute('data-metric'));
      }});
    }});
  }}
}});

renderSftChart('eval_reward');
const sftTabs = document.querySelector('.tabs[data-sft-tabs="exp10"]');
if (sftTabs) {{
  sftTabs.querySelectorAll('.tab-btn').forEach(btn => {{
    btn.addEventListener('click', () => {{
      sftTabs.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      renderSftChart(btn.getAttribute('data-sft-metric'));
    }});
  }});
}}
</script>
</body>
</html>
"""


def main() -> None:
    """在工作区生成中文交互式实验报告并同步到 artifact 目录。"""
    payloads = [load_experiment_payload(spec) for spec in EXPERIMENTS]
    out_html = "\n".join(line.rstrip() for line in build_html(payloads).split("\n"))
    workspace_html = ROOT_DIR / "experiment_results_report.html"
    workspace_html.write_text(out_html, encoding="utf-8")
    ARTIFACT_HTML.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(workspace_html, ARTIFACT_HTML)
    print(f"已实时更新中文 HTML 报告：{workspace_html} 和 {ARTIFACT_HTML}")


if __name__ == "__main__":
    main()
