#!/usr/bin/env python3
"""Generate crisp, visual-first editorial SVG charts for the mini_rl blog series."""
from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path("/Users/dongshizhou/Documents/mini_rl")
EXP_DIR = ROOT / "experiments"
OUT_DIR = ROOT / "blogs" / "assets"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FONT = "-apple-system, BlinkMacSystemFont, 'PingFang SC', 'Hiragino Sans GB', 'Microsoft YaHei', 'Helvetica Neue', sans-serif"
MONO = "'SFMono-Regular', Menlo, Monaco, Consolas, monospace"


def load_arm(rel: str, idx: int) -> dict:
    data = json.loads((EXP_DIR / rel / "results.json").read_text(encoding="utf-8"))
    return data["results"][idx]


def eval_points(arm: dict) -> list[tuple[int, float]]:
    pts = []
    for h in arm.get("history", []):
        if "eval_reward" in h:
            step = int(h["step"])
            if step == 99:
                step = 100
            elif step == 499:
                step = 500
            pts.append((step, h["eval_reward"] * 100.0))
    return pts


def svg_wrap(w: int, h: int, body: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        f'style="font-family:{FONT};background:#ffffff;">\n'
        f'  <rect x="0.5" y="0.5" width="{w-1}" height="{h-1}" rx="12" fill="#ffffff" stroke="#e2e8f0" stroke-width="1"/>\n'
        f'{body}\n'
        f'</svg>\n'
    )


def build_blog2_fig0() -> str:
    """Fig 0: Upfront controlled-variable & diff matrix across R0/R1/T1-T5/T5-500."""
    W, H = 900, 405
    parts = []
    parts.append('  <text x="30" y="36" font-size="18" font-weight="700" fill="#0f172a">总览 · 本文 8 组纯 RL 对照实验：控制变量与逐轮唯一改动</text>')

    # Shared conditions banner
    parts.append('  <rect x="28" y="48" width="844" height="34" rx="8" fill="#f1f5f9" stroke="#cbd5e1"/>')
    parts.append('  <text x="42" y="69" font-size="11.5" font-weight="700" fill="#334155">全部相同：</text>')
    parts.append('  <text x="108" y="69" font-size="11.2" fill="#475569">基座 Qwen3-0.6B  ·  全程 0 SFT（零例题示范）  ·  纯 RL (GRPO)  ·  固定 256 题五技能均匀考卷（基座裸考 12.9%）</text>')

    # Table headers
    cols = [
        ("实验", 36, 98),
        ("计算器", 136, 102),
        ("上下文 / 长度罚", 240, 128),
        ("环境反馈", 370, 126),
        ("Reward 新增项", 498, 174),
        ("步数 &amp; 批量", 674, 104),
        ("终评", 780, 88),
    ]
    hy = 104
    parts.append('  <rect x="28" y="90" width="844" height="28" rx="6" fill="#0f172a"/>')
    for title, cx, cw in cols:
        anchor = "middle" if title in ("终评", "步数 &amp; 批量") else "start"
        tx = cx + cw / 2 if anchor == "middle" else cx + 4
        parts.append(f'  <text x="{tx:.1f}" y="{hy+4}" text-anchor="{anchor}" font-size="11" font-weight="700" fill="#f8fafc">{title}</text>')

    # Rows: each cell is (text, highlight_style or None)
    # styles: "blue", "amber", "green", "red", "purple", "teal"
    pill_colors = {
        "blue": ("#dbeafe", "#1d4ed8"),
        "amber": ("#fef3c7", "#b45309"),
        "green": ("#d1fae5", "#047857"),
        "red": ("#fee2e2", "#b91c1c"),
        "purple": ("#ede9fe", "#6d28d9"),
        "teal": ("#ccfbf1", "#0f766e"),
    }

    rows = [
        ("R0 基线",     ("无（纯心算）", None),     ("512 / 有惩罚", None),     ("仅终答判对错", None),     ("仅结果奖励", None),             ("100s · 4×16", None),      ("66.4%", None)),
        ("R1 改Reward", ("无（纯心算）", None),     ("512 / 有惩罚", None),     ("仅终答判对错", None),     ("+失败过程奖 +忠实罚", "blue"),   ("100s · 8×16", "blue"),    ("76.6%", "blue")),
        ("T1 加工具",   ("+<calc> 限12次", "amber"),("512 / 有惩罚", None),     ("仅回 <out> 值", None),    ("仅结果奖励", None),             ("100s · 4×16", None),      ("57.4% ↓", "red")),
        ("T2 放空间",   ("<calc> 限12次", None),    ("1024 / 撤惩罚", "green"), ("仅回 <out> 值", None),    ("仅结果奖励", None),             ("100s · 4×16", None),      ("83.6%", "green")),
        ("T3 放次数",   ("放宽至 32 次", "red"),    ("1024 / 撤惩罚", None),    ("仅回 <out> 值", None),    ("仅结果奖励", None),             ("100s · 4×16", None),      ("76.2% ↓", "red")),
        ("T4 加反馈",   ("<calc> 限32次", None),    ("1024 / 撤惩罚", None),    ("+(dup)/(缺数)", "green"), ("+失败过程奖 +忠实罚", "green"),  ("100s · 4×16", None),      ("82.4%", "green")),
        ("T5 罚重复",   ("<calc> 限32次", None),    ("1024 / 撤惩罚", None),    ("(dup)/(缺数)", None),     ("+(dup) 直接扣分", "purple"),    ("100s · 4×16", None),      ("82.4%*", "purple")),
        ("T5-500 放量", ("<calc> 限32次", None),    ("1024 / 撤惩罚", None),    ("(dup)/(缺数)", None),     ("同 T5 完整 Reward", None),      ("500s · 8×16/4×32", "teal"),("96.1%!", "teal")),
    ]

    for r_idx, row in enumerate(rows):
        ry = 122 + r_idx * 32
        bg = "#ffffff" if r_idx % 2 == 0 else "#f8fafc"
        parts.append(f'  <rect x="28" y="{ry}" width="844" height="30" rx="4" fill="{bg}"/>')
        parts.append(f'  <line x1="28" y1="{ry+30}" x2="872" y2="{ry+30}" stroke="#f1f5f9" stroke-width="1"/>')
        # Col 0: ID
        parts.append(f'  <text x="{cols[0][1]+4}" y="{ry+19}" font-size="11.2" font-weight="700" fill="#0f172a">{row[0]}</text>')
        for c_idx in range(1, len(cols)):
            raw_txt, style = row[c_idx]
            esc_txt = raw_txt.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            cx, cw = cols[c_idx][1], cols[c_idx][2]
            is_center = c_idx in (5, 6)
            if style:
                pbg, pfg = pill_colors[style]
                px = cx + 2
                pw = cw - 4
                parts.append(f'  <rect x="{px}" y="{ry+4}" width="{pw}" height="22" rx="5" fill="{pbg}"/>')
                tx = cx + cw / 2 if is_center else cx + 8
                anchor = "middle" if is_center else "start"
                parts.append(f'  <text x="{tx:.1f}" y="{ry+19}" text-anchor="{anchor}" font-size="10.5" font-weight="700" fill="{pfg}">{esc_txt}</text>')
            else:
                tx = cx + cw / 2 if is_center else cx + 4
                anchor = "middle" if is_center else "start"
                parts.append(f'  <text x="{tx:.1f}" y="{ry+19}" text-anchor="{anchor}" font-size="10.5" fill="#64748b">{esc_txt}</text>')

    parts.append('  <text x="32" y="394" font-size="10.5" fill="#64748b">注：高亮色块表示相对上一对照组的唯一关键改动；*T5 第 40 步即达 80.5%（比 T4 快 +9.0 pp），错卷重复调用降 71%；T5-500 双臂（8×16 / 4×32）均触顶 96.1%。</text>')
    return svg_wrap(W, H, "\n".join(parts))


def build_blog2_fig1() -> str:
    """Fig 1: 100-step Pure RL comparison with clean standalone experiment IDs (R0/R1/T1-T5)."""
    W, H = 900, 510
    ml, mr, mt, mb = 68, 252, 86, 62
    pw, ph = W - ml - mr, H - mt - mb

    def sx(step: float) -> float:
        return ml + (step / 100.0) * pw

    def sy(pct: float) -> float:
        return mt + (95.0 - pct) / 95.0 * ph

    series = [
        ("R0 · 纯文本基线 (无工具)", load_arm("exp9_uniform_smooth_curriculum", 3), "#94a3b8", "6,4", 2.0),
        ("R1 · 无工具，只改Reward (+10.2pp)", load_arm("exp11_pure_rl_process_reward", 1), "#2563eb", "6,4", 2.2),
        ("T1 · 加计算器+旧限制 (反跌-9pp)", load_arm("exp12_calc_tool_rl", 0), "#f59e0b", "4,4", 2.3),
        ("T2 · 放开1024+撤长度罚 (编&lt;out&gt;)", load_arm("exp12_ctx1024_calc_tool_rl", 0), "#10b981", "", 2.8),
        ("T3 · 放宽32次无Reward (弃工具-7.4pp)", load_arm("exp13_tir_calls32", 0), "#ef4444", "", 2.5),
        ("T5 · 32次+反馈+(dup)扣分 (s40 +9pp)", load_arm("exp14_tir_dup_penalty", 0), "#7c3aed", "", 3.0),
    ]

    parts = []
    parts.append('  <text x="30" y="38" font-size="18" font-weight="700" fill="#0f172a">图 1 · 100 步纯 RL（0 SFT）全景对比：光给工具反而跌点，改对 Reward 才真正起飞</text>')
    parts.append('  <text x="30" y="60" font-size="12.5" fill="#64748b">Qwen3-0.6B · 256 题五技能均匀考卷（基座裸考 12.9%）· R 系列为无工具对照，T 系列为接入计算器</text>')

    for yv in [0, 20, 40, 60, 80, 95]:
        yy = sy(yv)
        stroke = "#cbd5e1" if yv == 0 else "#f1f5f9"
        parts.append(f'  <line x1="{ml}" y1="{yy:.1f}" x2="{ml+pw}" y2="{yy:.1f}" stroke="{stroke}" stroke-width="1"/>')
        if yv <= 80:
            parts.append(f'  <text x="{ml-10}" y="{yy+4:.1f}" text-anchor="end" font-size="11.5" fill="#64748b">{yv}%</text>')
    for xv in [0, 20, 40, 60, 80, 100]:
        xx = sx(xv)
        parts.append(f'  <line x1="{xx:.1f}" y1="{mt}" x2="{xx:.1f}" y2="{mt+ph}" stroke="#f8fafc" stroke-width="1"/>')
        parts.append(f'  <text x="{xx:.1f}" y="{mt+ph+22}" text-anchor="middle" font-size="11.5" fill="#64748b">step {xv}</text>')
    parts.append(f'  <text x="{ml+pw/2:.1f}" y="{H-14}" text-anchor="middle" font-size="12" fill="#475569">RL 训练步数（0 → 100 步）</text>')

    end_labels = []
    for label, arm, color, dash, sw in series:
        pts = eval_points(arm)
        pt_str = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in pts)
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'  <polyline fill="none" stroke="{color}" stroke-width="{sw}"{dash_attr} stroke-linejoin="round" stroke-linecap="round" points="{pt_str}"/>')
        for x, y in pts:
            r = 4.0 if x == 100 else 3.0
            parts.append(f'  <circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="{r}" fill="{color}" stroke="#ffffff" stroke-width="1.2"/>')
        end_labels.append((pts[-1][1], label, color))

    end_labels.sort(key=lambda t: -t[0])
    ys_placed = []
    for pct, label, color in end_labels:
        target_y = sy(pct)
        if ys_placed and target_y - ys_placed[-1] < 38:
            target_y = ys_placed[-1] + 38
        ys_placed.append(target_y)
        x0 = ml + pw + 8
        parts.append(f'  <line x1="{ml+pw+2}" y1="{sy(pct):.1f}" x2="{x0+8}" y2="{target_y:.1f}" stroke="{color}" stroke-width="1" opacity="0.5"/>')
        parts.append(f'  <circle cx="{x0+11}" cy="{target_y:.1f}" r="4" fill="{color}"/>')
        parts.append(f'  <text x="{x0+20}" y="{target_y-2:.1f}" font-size="11.5" font-weight="700" fill="{color}">{pct:.1f}%</text>')
        parts.append(f'  <text x="{x0+20}" y="{target_y+12:.1f}" font-size="10.2" fill="#475569">{label}</text>')

    # Callout 1: T5 s40 jump
    x14, y14 = sx(40), sy(80.47)
    parts.append(f'  <line x1="{x14:.1f}" y1="{y14-5:.1f}" x2="{x14-16:.1f}" y2="{y14-34:.1f}" stroke="#7c3aed" stroke-width="1.3"/>')
    parts.append(f'  <rect x="{x14-142:.1f}" y="{y14-60:.1f}" width="194" height="26" rx="6" fill="#f5f3ff" stroke="#c4b5fd"/>')
    parts.append(f'  <text x="{x14-45:.1f}" y="{y14-43:.1f}" text-anchor="middle" font-size="10.8" font-weight="600" fill="#6d28d9">T5 加(dup)扣分：s40 飙至 80.5%</text>')

    # Callout 2: T3 drop #2
    x13, y13 = sx(60), sy(64.06)
    parts.append(f'  <line x1="{x13:.1f}" y1="{y13+5:.1f}" x2="{x13+8:.1f}" y2="{y13+50:.1f}" stroke="#ef4444" stroke-width="1.3"/>')
    parts.append(f'  <rect x="{x13-80:.1f}" y="{y13+50:.1f}" width="206" height="36" rx="6" fill="#fef2f2" stroke="#fca5a5"/>')
    parts.append(f'  <text x="{x13+23:.1f}" y="{y13+65:.1f}" text-anchor="middle" font-size="10.5" font-weight="700" fill="#b91c1c">跌点②（T3）：放宽32次不改Reward</text>')
    parts.append(f'  <text x="{x13+23:.1f}" y="{y13+79:.1f}" text-anchor="middle" font-size="10" fill="#dc2626">s60 长度爆到 741 → 直接弃用计算器</text>')

    # Callout 3: T1 drop #1
    parts.append(f'  <rect x="{sx(19):.1f}" y="{sy(24):.1f}" width="234" height="36" rx="6" fill="#fffbeb" stroke="#fcd34d"/>')
    parts.append(f'  <text x="{sx(19)+117:.1f}" y="{sy(24)+15:.1f}" text-anchor="middle" font-size="10.5" font-weight="700" fill="#b45309">跌点①（T1）：加计算器反跌到 57.4% (-9pp)</text>')
    parts.append(f'  <text x="{sx(19)+117:.1f}" y="{sy(24)+29:.1f}" text-anchor="middle" font-size="10" fill="#92400e">512ctx + 长度惩罚把 70%–90% 错题截断</text>')

    return svg_wrap(W, H, "\n".join(parts))


def build_blog2_fig2() -> str:
    """Fig 2: Reward shapes thinking — forensic metrics + real draft contrast (T2/T3/T4/T5)."""
    W, H = 900, 505
    parts = []
    parts.append('  <text x="30" y="36" font-size="18" font-weight="700" fill="#0f172a">图 2 · 改一条 Reward，草稿怎么变？——行为数据与真实错卷对比</text>')
    parts.append('  <text x="30" y="58" font-size="12.5" fill="#64748b">左：没反馈/过程奖，工具要么造假要么被弃用；右：把 (dup) 写进 Reward，连没做对的错卷也学会了“不走回头路”</text>')

    # Top-Left panel
    parts.append('  <rect x="28" y="74" width="410" height="278" rx="10" fill="#f8fafc" stroke="#e2e8f0"/>')
    parts.append('  <text x="46" y="98" font-size="13" font-weight="700" fill="#0f172a">A · 工具保卫战（T2 vs T3 vs T4）</text>')
    parts.append('  <rect x="46" y="110" width="10" height="10" rx="2" fill="#10b981"/>')
    parts.append('  <text x="61" y="119" font-size="10.8" fill="#334155">真实调用 &lt;calc&gt; 占比</text>')
    parts.append('  <rect x="196" y="110" width="10" height="10" rx="2" fill="#ef4444"/>')
    parts.append('  <text x="211" y="119" font-size="10.8" fill="#334155">失败样本伪造 &lt;out&gt; 率</text>')

    y0_l, h_l = 294, 138
    for pct in [0, 50, 100]:
        yy = y0_l - pct / 100.0 * h_l
        parts.append(f'  <line x1="66" y1="{yy:.1f}" x2="416" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'  <text x="60" y="{yy+4:.1f}" text-anchor="end" font-size="10.2" fill="#64748b">{pct}%</text>')

    left_groups = [
        ("T2", "限12次 · 无反馈", 100, 75, "超12次自己编&lt;out&gt;", "#b91c1c"),
        ("T3", "放宽32次 · 无反馈", 0, 0, "直接弃用计算器!", "#b91c1c"),
        ("T4", "放宽32次 + 反馈/奖", 100, 0, "真工具 + 0造假", "#047857"),
    ]
    for i, (t1, t2, use_pct, fake_pct, note, ncol) in enumerate(left_groups):
        gx = 90 + i * 110
        h1 = use_pct / 100.0 * h_l
        h2 = fake_pct / 100.0 * h_l
        parts.append(f'  <rect x="{gx}" y="{y0_l - h1:.1f}" width="32" height="{max(h1, 2):.1f}" rx="4" fill="#10b981"/>')
        parts.append(f'  <text x="{gx+16}" y="{y0_l - h1 - 5:.1f}" text-anchor="middle" font-size="10.8" font-weight="700" fill="#047857">{use_pct}%</text>')
        parts.append(f'  <rect x="{gx+38}" y="{y0_l - h2:.1f}" width="32" height="{max(h2, 2):.1f}" rx="4" fill="#ef4444"/>')
        parts.append(f'  <text x="{gx+54}" y="{y0_l - h2 - 5:.1f}" text-anchor="middle" font-size="10.8" font-weight="700" fill="#b91c1c">{fake_pct}%</text>')
        parts.append(f'  <text x="{gx+35}" y="{y0_l+16}" text-anchor="middle" font-size="11.5" font-weight="700" fill="#1e293b">{t1}</text>')
        parts.append(f'  <text x="{gx+35}" y="{y0_l+30}" text-anchor="middle" font-size="9.8" fill="#64748b">{t2}</text>')
        parts.append(f'  <text x="{gx+35}" y="{y0_l+45}" text-anchor="middle" font-size="10" font-weight="700" fill="{ncol}">{note}</text>')

    # Top-Right panel
    parts.append('  <rect x="460" y="74" width="412" height="278" rx="10" fill="#f8fafc" stroke="#e2e8f0"/>')
    parts.append('  <text x="478" y="98" font-size="13" font-weight="700" fill="#0f172a">B · 单因子重复惩罚（T4 vs T5）</text>')
    parts.append('  <rect x="478" y="110" width="10" height="10" rx="2" fill="#94a3b8"/>')
    parts.append('  <text x="493" y="119" font-size="10.8" fill="#334155">T4（仅提示不扣分）</text>')
    parts.append('  <rect x="626" y="110" width="10" height="10" rx="2" fill="#7c3aed"/>')
    parts.append('  <text x="641" y="119" font-size="10.8" fill="#334155">T5（(dup) 写进 Reward）</text>')

    metrics = [
        ("失败轨迹平均重复调用（错卷）", 5.55, 1.60, 6.5, "次", "-71%（错卷也会避重!）"),
        ("成功轨迹平均重复调用", 0.90, 0.20, 1.5, "次", "-78%（触发率 40%→15%）"),
        ("第 40 步测试集解题率", 71.5, 80.5, 100.0, "%", "+9.0 pp（采样效率飙升）"),
    ]
    for i, (title, v_old, v_new, vmax, unit, badge) in enumerate(metrics):
        by = 148 + i * 66
        bx, bw_max = 482, 256
        parts.append(f'  <text x="{bx}" y="{by}" font-size="11.2" font-weight="600" fill="#1e293b">{title}</text>')
        parts.append(f'  <text x="854" y="{by}" text-anchor="end" font-size="10.5" font-weight="700" fill="#6d28d9">{badge}</text>')
        w1 = v_old / vmax * bw_max
        w2 = v_new / vmax * bw_max
        s1 = f"{v_old:.2f}{unit}" if unit == "次" else f"{v_old:.1f}{unit}"
        s2 = f"{v_new:.2f}{unit}" if unit == "次" else f"{v_new:.1f}{unit}"
        parts.append(f'  <rect x="{bx}" y="{by+8}" width="{w1:.1f}" height="14" rx="4" fill="#cbd5e1"/>')
        parts.append(f'  <text x="{bx+w1+6:.1f}" y="{by+19}" font-size="10.5" fill="#475569">{s1}</text>')
        parts.append(f'  <rect x="{bx}" y="{by+26}" width="{w2:.1f}" height="14" rx="4" fill="#7c3aed"/>')
        parts.append(f'  <text x="{bx+w2+6:.1f}" y="{by+37}" font-size="10.5" font-weight="700" fill="#6d28d9">{s2}</text>')

    # Bottom strip: Real draft comparison cards
    parts.append('  <rect x="28" y="366" width="410" height="120" rx="10" fill="#fff1f2" stroke="#fecdd3"/>')
    parts.append('  <text x="44" y="388" font-size="11.8" font-weight="700" fill="#9f1239">真实错卷 · T4（仅提示不扣分）：明明写了 (dup) 照样回头</text>')
    parts.append(f'  <text x="44" y="408" font-family="{MONO}" font-size="10.2" fill="#334155">&lt;calc&gt; 17 + 2 * 1 &lt;/calc&gt;&lt;out&gt;19&lt;/out&gt;        # 刚算过</text>')
    parts.append(f'  <text x="44" y="425" font-family="{MONO}" font-size="10.2" fill="#334155">&lt;calc&gt; 2 * 17 + 1 &lt;/calc&gt;&lt;out&gt;35&lt;/out&gt;</text>')
    parts.append(f'  <text x="44" y="442" font-family="{MONO}" font-size="10.2" fill="#be123c" font-weight="700">&lt;calc&gt; 17 + 2 * 1 &lt;/calc&gt;&lt;out&gt;19 (dup)&lt;/out&gt; # 又绕回来！</text>')
    parts.append(f'  <text x="44" y="460" font-family="{MONO}" font-size="10.2" fill="#334155">&lt;calc&gt; 1 + (17 * 2) &lt;/calc&gt;&lt;out&gt;35&lt;/out&gt;     # 原地打转 9 次至截断</text>')
    parts.append('  <text x="44" y="476" font-size="10" fill="#9f1239">20 条错卷中 18 条反复踩旧坑（均重复 5.55 次）</text>')

    parts.append('  <rect x="460" y="366" width="412" height="120" rx="10" fill="#f5f3ff" stroke="#ddd6fe"/>')
    parts.append('  <text x="476" y="388" font-size="11.8" font-weight="700" fill="#5b21b6">真实草稿 · T5（(dup) 直接扣分）：没给示范，自己学会换枝</text>')
    parts.append(f'  <text x="476" y="408" font-family="{MONO}" font-size="10.2" fill="#334155">&lt;calc&gt; (7 * 23) + 10 &lt;/calc&gt;&lt;out&gt;171&lt;/out&gt;   # 过大 → 换组合</text>')
    parts.append(f'  <text x="476" y="425" font-family="{MONO}" font-size="10.2" fill="#334155">&lt;calc&gt; 7 * (23 + 10) &lt;/calc&gt;&lt;out&gt;231&lt;/out&gt;   # 不回头</text>')
    parts.append(f'  <text x="476" y="442" font-family="{MONO}" font-size="10.2" fill="#334155">&lt;calc&gt; (7 + 23) * 10 &lt;/calc&gt;&lt;out&gt;300&lt;/out&gt;   # 继续探新分支</text>')
    parts.append('  <text x="476" y="462" font-size="10.5" font-weight="600" fill="#6d28d9">Reward 给“重复”定价（做错也扣 0.03）→ 错卷重复暴降 -71%</text>')
    parts.append('  <text x="476" y="477" font-size="10" fill="#5b21b6">模型自发学会了启发式剪枝：算过行不通的分支，少碰一次</text>')

    return svg_wrap(W, H, "\n".join(parts))


def build_blog2_fig3() -> str:
    """Fig 3: 500-step Pure RL Scaling (T5-500 8x16 vs 4x32) + 29-call failure case card."""
    W, H = 900, 480
    parts = []
    parts.append('  <text x="30" y="36" font-size="18" font-weight="700" fill="#0f172a">图 3 · T5 配方放量到 500 步：双臂触顶 96.09%，也画出纯 RL 的边界</text>')
    parts.append('  <text x="30" y="58" font-size="12.5" fill="#64748b">等预算（128 rollouts/步）：宽批量 8×16 终评 96.09% (246/256)，深分组 4×32 方差砍半、工具调用少 45%</text>')

    ml, pw, mt, ph = 66, 444, 102, 296
    def sx(st: float) -> float:
        return ml + (st / 500.0) * pw
    def sy(pct: float) -> float:
        return mt + (100.0 - pct) / 90.0 * ph

    for yv in [10, 30, 50, 70, 90, 100]:
        yy = sy(yv)
        parts.append(f'  <line x1="{ml}" y1="{yy:.1f}" x2="{ml+pw}" y2="{yy:.1f}" stroke="{"#cbd5e1" if yv==10 else "#f1f5f9"}" stroke-width="1"/>')
        parts.append(f'  <text x="{ml-8}" y="{yy+4:.1f}" text-anchor="end" font-size="11" fill="#64748b">{yv}%</text>')
    for xv in [0, 100, 200, 300, 400, 500]:
        xx = sx(xv)
        parts.append(f'  <line x1="{xx:.1f}" y1="{mt}" x2="{xx:.1f}" y2="{mt+ph}" stroke="#f8fafc" stroke-width="1"/>')
        parts.append(f'  <text x="{xx:.1f}" y="{mt+ph+20}" text-anchor="middle" font-size="11" fill="#64748b">{xv}</text>')
    parts.append(f'  <text x="{ml+pw/2:.1f}" y="{mt+ph+44}" text-anchor="middle" font-size="11.5" fill="#475569">RL 训练步数（0 → 500 步）</text>')

    y96 = sy(96.09)
    parts.append(f'  <line x1="{ml}" y1="{y96:.1f}" x2="{ml+pw}" y2="{y96:.1f}" stroke="#10b981" stroke-width="1.2" stroke-dasharray="4,3"/>')
    parts.append(f'  <text x="{ml+6}" y="{y96-5:.1f}" font-size="10.5" font-weight="700" fill="#059669">纯 RL 纪录：96.09% (246/256)</text>')

    arm_a = load_arm("exp15_500steps_batch", 0)
    arm_b = load_arm("exp15_500steps_batch", 1)
    pts_a = eval_points(arm_a)
    pts_b = eval_points(arm_b)

    parts.append('  <line x1="66" y1="84" x2="88" y2="84" stroke="#2563eb" stroke-width="2.8"/>')
    parts.append('  <text x="94" y="88" font-size="11.2" font-weight="600" fill="#1e293b">T5-500 宽批量 (8×16) · 终评 96.09%</text>')
    parts.append('  <line x1="298" y1="84" x2="320" y2="84" stroke="#0d9488" stroke-width="2.6"/>')
    parts.append('  <text x="326" y="88" font-size="11.2" font-weight="600" fill="#1e293b">T5-500 深分组 (4×32) · 两度 96.09%</text>')

    parts.append(f'  <rect x="{sx(350):.1f}" y="{mt}" width="{sx(500)-sx(350):.1f}" height="{ph}" fill="#0d9488" opacity="0.05"/>')
    parts.append(f'  <text x="{sx(425):.1f}" y="{mt+ph-10}" text-anchor="middle" font-size="10" fill="#0f766e">s350–500 稳态区（4×32 方差减半）</text>')

    for pts, col, sw in [(pts_b, "#0d9488", 2.3), (pts_a, "#2563eb", 2.6)]:
        pstr = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in pts)
        parts.append(f'  <polyline fill="none" stroke="{col}" stroke-width="{sw}" stroke-linejoin="round" stroke-linecap="round" points="{pstr}"/>')
        for x, y in pts:
            r = 3.8 if y >= 96.0 else 2.4
            parts.append(f'  <circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="{r}" fill="{col}" stroke="#ffffff" stroke-width="1"/>')

    rx = 536
    parts.append(f'  <rect x="{rx}" y="76" width="336" height="236" rx="10" fill="#f8fafc" stroke="#e2e8f0"/>')
    parts.append(f'  <text x="{rx+14}" y="99" font-size="12.8" font-weight="700" fill="#0f172a">5 技能分桶终评 &amp; 效率对比</text>')

    last_a = [h for h in arm_a["history"] if "eval_reward" in h][-1]
    last_b = [h for h in arm_b["history"] if "eval_reward" in h][-1]
    skills = [
        ("纯加减 addsub", last_a["eval_skill_addsub"]*100, last_b["eval_skill_addsub"]*100),
        ("扁平乘 mul_flat", last_a["eval_skill_mul_flat"]*100, last_b["eval_skill_mul_flat"]*100),
        ("扁平除 div_flat", last_a["eval_skill_div_flat"]*100, last_b["eval_skill_div_flat"]*100),
        ("括号乘 mul_parens", last_a["eval_skill_mul_parens"]*100, last_b["eval_skill_mul_parens"]*100),
        ("括号除 div_parens", last_a["eval_skill_div_parens"]*100, last_b["eval_skill_div_parens"]*100),
    ]
    for i, (sname, va, vb) in enumerate(skills):
        yy = 114 + i * 31
        parts.append(f'  <text x="{rx+14}" y="{yy+10}" font-size="10.8" fill="#334155">{sname}</text>')
        bx, bw = rx + 122, 152
        wa, wb = va / 100.0 * bw, vb / 100.0 * bw
        parts.append(f'  <rect x="{bx}" y="{yy}" width="{wa:.1f}" height="8.5" rx="3" fill="#2563eb"/>')
        parts.append(f'  <text x="{bx+wa+5:.1f}" y="{yy+8}" font-size="9.8" font-weight="700" fill="#1d4ed8">{va:.1f}%</text>')
        parts.append(f'  <rect x="{bx}" y="{yy+11}" width="{wb:.1f}" height="8.5" rx="3" fill="#0d9488"/>')
        parts.append(f'  <text x="{bx+wb+5:.1f}" y="{yy+19}" font-size="9.8" font-weight="600" fill="#0f766e">{vb:.1f}%</text>')

    parts.append(f'  <line x1="{rx+14}" y1="274" x2="{rx+322}" y2="274" stroke="#e2e8f0"/>')
    parts.append(f'  <text x="{rx+14}" y="291" font-size="10.5" fill="#334155">宽批量 8×16: 均调 <tspan font-weight="700" fill="#2563eb">9.4次</tspan> · 414 tok · 稳态 ±1.88%</text>')
    parts.append(f'  <text x="{rx+14}" y="306" font-size="10.5" fill="#334155">深分组 4×32: 均调 <tspan font-weight="700" fill="#0d9488">5.2次</tspan> · 360 tok · 稳态 ±0.95%</text>')

    parts.append(f'  <rect x="{rx}" y="324" width="336" height="136" rx="10" fill="#fffbeb" stroke="#fde68a"/>')
    parts.append(f'  <text x="{rx+14}" y="346" font-size="12" font-weight="700" fill="#92400e">纯 RL 的盲区 · s500 真实错卷 [1, 2, 17] → 34</text>')
    parts.append(f'  <text x="{rx+14}" y="366" font-family="{MONO}" font-size="10.2" fill="#334155">&lt;calc&gt;17 + 2 + 1&lt;/calc&gt;&lt;out&gt;20&lt;/out&gt;</text>')
    parts.append(f'  <text x="{rx+14}" y="382" font-family="{MONO}" font-size="10.2" fill="#334155">&lt;calc&gt;17 * 2 + 1&lt;/calc&gt;&lt;out&gt;35&lt;/out&gt;  # 擦肩</text>')
    parts.append(f'  <text x="{rx+14}" y="398" font-family="{MONO}" font-size="10.2" fill="#334155">&lt;calc&gt;17 * 2 - 1&lt;/calc&gt;&lt;out&gt;33&lt;/out&gt;  # 擦肩</text>')
    parts.append(f'  <text x="{rx+14}" y="414" font-family="{MONO}" font-size="10.2" fill="#334155">&lt;calc&gt;(17 - 1) * 2&lt;/calc&gt;&lt;out&gt;32&lt;/out&gt;</text>')
    parts.append(f'  <text x="{rx+14}" y="434" font-size="10.5" font-weight="700" fill="#b45309">连按 29 次计算器直至截断，愣是没想到 17×2×1</text>')
    parts.append(f'  <text x="{rx+14}" y="450" font-size="10" fill="#78350f">纯 RL 擅长局部试探，但难凭空悟出“盯目标找因子”</text>')

    return svg_wrap(W, H, "\n".join(parts))


def build_blog1_fig0() -> str:
    """Blog 1 Fig 0: Upfront controlled-variable & diff matrix across 6 runs."""
    W, H = 900, 355
    parts = []
    parts.append('  <text x="30" y="36" font-size="18" font-weight="700" fill="#0f172a">总览 · 100 步冲击 95%+ 对照实验：控制变量与逐轮唯一改动</text>')

    parts.append('  <rect x="28" y="48" width="844" height="34" rx="8" fill="#f1f5f9" stroke="#cbd5e1"/>')
    parts.append('  <text x="42" y="69" font-size="11.5" font-weight="700" fill="#334155">全部相同：</text>')
    parts.append('  <text x="108" y="69" font-size="11.2" fill="#475569">基座 Qwen3-0.6B  ·  纯文本（无计算器） ·  总训练预算 ≤100 步  ·  固定 256 题五技能均匀考卷（裸考 12.9%）</text>')

    cols = [
        ("实验", 36, 108),
        ("SFT 草稿框架", 146, 178),
        ("步数切分", 326, 108),
        ("后置 RL 配置", 436, 176),
        ("SFT 后裸测", 614, 96),
        ("100 步终评", 712, 156),
    ]
    hy = 104
    parts.append('  <rect x="28" y="90" width="844" height="28" rx="6" fill="#0f172a"/>')
    for title, cx, cw in cols:
        anchor = "middle" if title in ("步数切分", "SFT 后裸测", "100 步终评") else "start"
        tx = cx + cw / 2 if anchor == "middle" else cx + 4
        parts.append(f'  <text x="{tx:.1f}" y="{hy+4}" text-anchor="{anchor}" font-size="11" font-weight="700" fill="#f8fafc">{title}</text>')

    pills = {
        "blue": ("#dbeafe", "#1d4ed8"),
        "amber": ("#fef3c7", "#b45309"),
        "green": ("#d1fae5", "#047857"),
        "red": ("#fee2e2", "#b91c1c"),
        "purple": ("#ede9fe", "#6d28d9"),
        "teal": ("#ccfbf1", "#0f766e"),
    }

    rows = [
        ("RL-0 纯RL基线",  ("无（0 SFT）", None),               ("0 + 100 RL", None),       ("标准 GRPO 稳态栈", None),        ("12.9%", None),      ("66.8% (171/256)", None)),
        ("F1 逆向折半",    ("逆向折半（需心算 T%w）", "amber"),  ("25 + 75 RL", "amber"),    ("高 LR AdamW (1.5e-5)", "red"),  ("78.5%", "amber"),   ("33.2% 崩塌 ↓", "red")),
        ("F2-SGD",        ("前向枚举 v1（零除法）", "blue"),    ("60 + 40 RL", "blue"),     ("高锚定 SGD (4e-3)", "blue"),     ("92.6%", "blue"),    ("94.5% (242/256)", "blue")),
        ("F2-Adam",       ("前向枚举 v1（零除法）", None),       ("60 + 40 RL", None),       ("低 LR 锚定 AdamW (2.5e-6)", "green"), ("92.6%", None), ("97.3% (249/256)", "green")),
        ("F3-A 无跳跃",   ("前向枚举 v2（显式 *T==w）", "purple"), ("60 + 40 RL", None),     ("低 LR 锚定 AdamW", None),        ("96.5%", "purple"),  ("98.05% (251/256)", "purple")),
        ("F3-B 终极版",   ("前向枚举 v2（显式 *T==w）", None),   ("65 + 35 RL", "teal"),     ("低 LR 锚定 AdamW (3.5e-6)", "teal"), ("97.3%*", "teal"), ("98.44% (252/256)!", "teal")),
    ]

    for r_idx, row in enumerate(rows):
        ry = 122 + r_idx * 34
        bg = "#ffffff" if r_idx % 2 == 0 else "#f8fafc"
        parts.append(f'  <rect x="28" y="{ry}" width="844" height="32" rx="4" fill="{bg}"/>')
        parts.append(f'  <line x1="28" y1="{ry+32}" x2="872" y2="{ry+32}" stroke="#f1f5f9" stroke-width="1"/>')
        parts.append(f'  <text x="{cols[0][1]+4}" y="{ry+20}" font-size="11.2" font-weight="700" fill="#0f172a">{row[0]}</text>')
        for c_idx in range(1, len(cols)):
            raw_txt, style = row[c_idx]
            esc_txt = raw_txt.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            cx, cw = cols[c_idx][1], cols[c_idx][2]
            is_center = c_idx in (2, 4, 5)
            if style:
                pbg, pfg = pills[style]
                parts.append(f'  <rect x="{cx+2}" y="{ry+5}" width="{cw-4}" height="22" rx="5" fill="{pbg}"/>')
                tx = cx + cw / 2 if is_center else cx + 8
                anchor = "middle" if is_center else "start"
                parts.append(f'  <text x="{tx:.1f}" y="{ry+20}" text-anchor="{anchor}" font-size="10.4" font-weight="700" fill="{pfg}">{esc_txt}</text>')
            else:
                tx = cx + cw / 2 if is_center else cx + 4
                anchor = "middle" if is_center else "start"
                parts.append(f'  <text x="{tx:.1f}" y="{ry+20}" text-anchor="{anchor}" font-size="10.4" fill="#64748b">{esc_txt}</text>')

    parts.append('  <text x="32" y="343" font-size="10.5" fill="#64748b">注：所有 SFT 轨迹均从独立训练池自动生成，与 256 题测试集严格零重叠；*独立重跑纯 SFT 逐步评测时 65 步稳停 94.92%（243/256），RL 启动点随采样波动在 94.9%–97.3%。</text>')
    return svg_wrap(W, H, "\n".join(parts))


def build_blog1_fig1() -> str:
    """Blog 1 Fig 1: Visual evolution of the 3 SFT CoT draft designs (F1 -> F2 -> F3)."""
    W, H = 900, 445
    parts = []
    parts.append('  <text x="30" y="36" font-size="18" font-weight="700" fill="#0f172a">图 1 · Neon 改出的三代 SFT 草稿：把“没命中时下一步试什么”全写死</text>')
    parts.append('  <text x="30" y="58" font-size="12.5" fill="#64748b">好示范不只是每步都对，而是把答案盖住以后，0.6B 小模型照着草稿规矩依然能一步步推出来</text>')

    # Left column: Case A [7, 12, 5] -> 119 (F1 vs F2)
    parts.append('  <rect x="28" y="74" width="414" height="350" rx="10" fill="#f8fafc" stroke="#e2e8f0"/>')
    parts.append('  <text x="46" y="99" font-size="13.2" font-weight="700" fill="#0f172a">改版① · 拿 [7, 12, 5] 凑 119（消灭倒推整除）</text>')

    # F1 bad box
    parts.append('  <rect x="44" y="112" width="382" height="110" rx="8" fill="#fff1f2" stroke="#fecdd3"/>')
    parts.append('  <text x="58" y="132" font-size="11.2" font-weight="700" fill="#9f1239">F1 逆向折半（痛点：逼 0.6B 心算 119 % 7 == 0）</text>')
    f1_lines = [
        "Sort [12, 7, 5], T = 119.",
        "(12,7)|5 need [119-5=114, 119+5=124]  # 跳过除法",
        "(12,5)|7 need [..., 119/7=17]: 12+5=17 -> HIT!",
    ]
    for i, ln in enumerate(f1_lines):
        parts.append(f'  <text x="58" y="{153+i*18}" font-family="{MONO}" font-size="10.1" fill="#334155">{ln}</text>')
    parts.append('  <text x="58" y="211" font-size="10.2" font-weight="600" fill="#be123c">→ 小模型根本算不准三位数整除，括号乘法仅 43.1%</text>')

    # F2 good box
    parts.append('  <rect x="44" y="234" width="382" height="176" rx="8" fill="#ecfdf5" stroke="#a7f3d0"/>')
    parts.append('  <text x="58" y="254" font-size="11.2" font-weight="700" fill="#065f46">F2 前向枚举 v1（零除法：全换小数字顺向乘）</text>')
    f2_lines = [
        "(12,7)|5:  12+7=19 -> +5=24, -5=14, *5=95",
        "           12-7=5  -> +5=10, -5=0,  *5=25",
        "           12*7=84 -> +5=89, -5=79, *5=420",
        "(12,5)|7:  12+5=17 -> +7=24, -7=10, *7=119 == T!",
        "<answer> (12 + 5) * 7 </answer>",
    ]
    for i, ln in enumerate(f2_lines):
        esc = ln.replace("<", "&lt;").replace(">", "&gt;")
        col = "#047857" if "119 == T" in ln or "answer" in ln else "#334155"
        fw = "700" if col == "#047857" else "400"
        parts.append(f'  <text x="58" y="{276+i*20}" font-family="{MONO}" font-size="10.1" font-weight="{fw}" fill="{col}">{esc}</text>')
    parts.append('  <text x="58" y="396" font-size="10.2" font-weight="700" fill="#047857">→ 走不通的分支照样留痕；括号乘法直飙 98%–100%！</text>')

    # Right column: Case B [10, 17, 14] -> 2 (F2 blindspot -> F3 fix)
    parts.append('  <rect x="458" y="74" width="414" height="350" rx="10" fill="#f8fafc" stroke="#e2e8f0"/>')
    parts.append('  <text x="476" y="99" font-size="13.2" font-weight="700" fill="#0f172a">改版② · 拿 [10, 17, 14] 凑 2（补齐最后 6/7 错题）</text>')

    parts.append('  <rect x="474" y="112" width="382" height="110" rx="8" fill="#fffbeb" stroke="#fde68a"/>')
    parts.append('  <text x="488" y="132" font-size="11.2" font-weight="700" fill="#92400e">F2 遗留盲区（只剩 7 错题，6 道都是 w/(u±v)=T）</text>')
    f2b_lines = [
        "(17,14)|10: 17-14=3 -> +10=13, 10-3=7  # 不写除法",
        "(17,10)|14: 17-10=7 -> 14/7=2 == T!    # 凭空跳出",
    ]
    for i, ln in enumerate(f2b_lines):
        parts.append(f'  <text x="488" y="{155+i*20}" font-family="{MONO}" font-size="10.1" fill="#334155">{ln}</text>')
    parts.append('  <text x="488" y="211" font-size="10.2" font-weight="600" fill="#b45309">→ 平时不写、命中才写，小模型学不会什么时候该除</text>')

    parts.append('  <rect x="474" y="234" width="382" height="176" rx="8" fill="#f5f3ff" stroke="#ddd6fe"/>')
    parts.append('  <text x="488" y="254" font-size="11.2" font-weight="700" fill="#5b21b6">F3 前向枚举 v2（无条件显式写 *T=val*T 查 ==w）</text>')
    f3_lines = [
        "(17,14)|10: 17-14=3 -> +10=13, 10-3=7, *T=6",
        "            # 没命中也照写 *T，形成肌肉记忆！",
        "(17,10)|14: 17-10=7 -> +14=21, 14-7=7,",
        "            *T=14 == w -> 14/(17-10)=2 == T!",
        "<answer> 14 / (17 - 10) </answer>",
    ]
    for i, ln in enumerate(f3_lines):
        esc = ln.replace("<", "&lt;").replace(">", "&gt;")
        col = "#6d28d9" if "*T=14" in ln or "answer" in ln else ("#7c3aed" if "# " in ln else "#334155")
        fw = "700" if "*T=14" in ln or "answer" in ln else "400"
        parts.append(f'  <text x="488" y="{276+i*20}" font-family="{MONO}" font-size="10.1" font-weight="{fw}" fill="{col}">{esc}</text>')
    parts.append('  <text x="488" y="396" font-size="10.2" font-weight="700" fill="#5b21b6">→ 再把 u/v 提前，纯 SFT 就冲到 94.92%，终评 98.44%！</text>')

    return svg_wrap(W, H, "\n".join(parts))


def build_blog1_fig2() -> str:
    """Blog 1 Fig 2: Pure SFT generalization curve (0->65 steps) from sft_progress.json + RL finish."""
    W, H = 900, 440
    parts = []
    parts.append('  <text x="30" y="36" font-size="18" font-weight="700" fill="#0f172a">图 2 · 光靠 SFT 就能泛化多远？——0 → 65 步独立测试集爬坡曲线</text>')
    parts.append('  <text x="30" y="58" font-size="12.5" fill="#64748b">在 256 题零重叠测试集上每隔 5–10 步裸考：F3 在第 30 步即领先 14 题，50–65 步纯 SFT 稳停 94.92%</text>')

    sft_data = json.loads((EXP_DIR / "exp10_push98" / "sft_progress.json").read_text(encoding="utf-8"))
    arms_map = {a["key"]: a for a in sft_data["arms"]}

    # Left panel: Overall accuracy 0..65 SFT + dotted transition to 100 (RL)
    ml, pw, mt, ph = 64, 468, 102, 266
    def sx(st: float) -> float:
        return ml + (st / 100.0) * pw
    def sy(pct: float) -> float:
        return mt + (100.0 - pct) / 100.0 * ph

    # Shaded RL zone (65 -> 100)
    parts.append(f'  <rect x="{sx(65):.1f}" y="{mt}" width="{sx(100)-sx(65):.1f}" height="{ph}" fill="#0d9488" opacity="0.06"/>')
    parts.append(f'  <line x1="{sx(65):.1f}" y1="{mt}" x2="{sx(65):.1f}" y2="{mt+ph}" stroke="#0d9488" stroke-width="1.2" stroke-dasharray="4,3"/>')
    parts.append(f'  <text x="{sx(82.5):.1f}" y="{mt+ph-10}" text-anchor="middle" font-size="10.5" font-weight="600" fill="#0f766e">后置 35 步 RL 精调</text>')
    parts.append(f'  <text x="{sx(32.5):.1f}" y="{mt+ph-10}" text-anchor="middle" font-size="10.5" font-weight="600" fill="#64748b">纯 SFT 阶段（0 → 65 步）</text>')

    for yv in [0, 20, 40, 60, 80, 95, 100]:
        yy = sy(yv)
        stroke = "#cbd5e1" if yv == 0 else ("#f59e0b" if yv == 95 else "#f1f5f9")
        dash = ' stroke-dasharray="4,3"' if yv == 95 else ""
        parts.append(f'  <line x1="{ml}" y1="{yy:.1f}" x2="{ml+pw}" y2="{yy:.1f}" stroke="{stroke}" stroke-width="1"{dash}/>')
        if yv in (0, 20, 40, 60, 80, 100):
            parts.append(f'  <text x="{ml-8}" y="{yy+4:.1f}" text-anchor="end" font-size="11" fill="#64748b">{yv}%</text>')
    parts.append(f'  <text x="{ml+4}" y="{sy(95)-4:.1f}" font-size="10" font-weight="700" fill="#d97706">目标线 95%</text>')

    for xv in [0, 20, 40, 65, 80, 100]:
        xx = sx(xv)
        parts.append(f'  <text x="{xx:.1f}" y="{mt+ph+20}" text-anchor="middle" font-size="11" fill="#64748b">{xv}</text>')
    parts.append(f'  <text x="{ml+pw/2:.1f}" y="{mt+ph+44}" text-anchor="middle" font-size="11.5" fill="#475569">总训练步数（SFT + RL ≤ 100 步）</text>')

    # Legend
    parts.append('  <line x1="64" y1="84" x2="84" y2="84" stroke="#f59e0b" stroke-width="2.4"/>')
    parts.append('  <text x="90" y="88" font-size="11" fill="#334155">F1 逆向折半</text>')
    parts.append('  <line x1="176" y1="84" x2="196" y2="84" stroke="#2563eb" stroke-width="2.5"/>')
    parts.append('  <text x="202" y="88" font-size="11" fill="#334155">F2 前向 v1</text>')
    parts.append('  <line x1="282" y1="84" x2="302" y2="84" stroke="#7c3aed" stroke-width="2.8"/>')
    parts.append('  <text x="308" y="88" font-size="11" font-weight="700" fill="#5b21b6">F3 无跳跃前向 v2 (65 SFT + 35 RL)</text>')

    # Plot SFT curves
    for key, col, sw in [("sft_r1b_causal_mitm", "#f59e0b", 2.2), ("sft_r2_fwdv2", "#2563eb", 2.4), ("sft_r3b_fwdv3", "#7c3aed", 2.8)]:
        pts = [(h["sft_step"], h["eval_reward"]*100.0) for h in arms_map[key]["history"] if "eval_reward" in h]
        pstr = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in pts)
        parts.append(f'  <polyline fill="none" stroke="{col}" stroke-width="{sw}" stroke-linejoin="round" stroke-linecap="round" points="{pstr}"/>')
        for x, y in pts:
            parts.append(f'  <circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="3" fill="{col}" stroke="#ffffff" stroke-width="1"/>')

    # Add RL phase continuation for F2-Adam (60->100) and F3-B (65->100)
    d10 = json.loads((EXP_DIR / "exp10_push98" / "results.json").read_text(encoding="utf-8"))
    by10 = {r["method"]: r for r in d10["results"]}
    # F2-Adam RL points shifted +60
    r2b = [(60 + (40 if int(h["step"])==39 else int(h["step"])), h["eval_reward"]*100.0) for h in by10["exp10_r2b_fwdv2_sft60_adamw40"]["history"] if "eval_reward" in h]
    parts.append(f'  <polyline fill="none" stroke="#2563eb" stroke-width="2.2" stroke-dasharray="4,3" points="{" ".join(f"{sx(x):.1f},{sy(y):.1f}" for x,y in r2b)}"/>')
    parts.append(f'  <circle cx="{sx(100):.1f}" cy="{sy(97.27):.1f}" r="3.8" fill="#2563eb" stroke="#ffffff" stroke-width="1.2"/>')

    # F3-B RL points shifted +65 (connect from 65@94.92% -> 100@98.44% using actual eval points)
    r3b = [(65, 94.92)] + [(65 + (35 if int(h["step"])==34 else int(h["step"])), h["eval_reward"]*100.0) for h in by10["exp10_r3b_fwdv3_sft65_adamw35_lr35"]["history"] if "eval_reward" in h and int(h["step"]) > 0]
    parts.append(f'  <polyline fill="none" stroke="#0d9488" stroke-width="3.0" points="{" ".join(f"{sx(x):.1f},{sy(y):.1f}" for x,y in r3b)}"/>')
    for x, y in r3b[1:]:
        parts.append(f'  <circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="3.6" fill="#0d9488" stroke="#ffffff" stroke-width="1.2"/>')

    # Callouts on curve
    # s30 gap
    x30, y30 = sx(30), sy(89.84)
    parts.append(f'  <line x1="{x30:.1f}" y1="{y30+5:.1f}" x2="{x30+34:.1f}" y2="{y30+46:.1f}" stroke="#7c3aed" stroke-width="1.2"/>')
    parts.append(f'  <rect x="{x30+14:.1f}" y="{y30+46:.1f}" width="160" height="34" rx="6" fill="#f5f3ff" stroke="#c4b5fd"/>')
    parts.append(f'  <text x="{x30+94:.1f}" y="{y30+60:.1f}" text-anchor="middle" font-size="10.2" font-weight="700" fill="#5b21b6">第 30 步已拉开差距</text>')
    parts.append(f'  <text x="{x30+94:.1f}" y="{y30+74:.1f}" text-anchor="middle" font-size="9.8" fill="#6d28d9">F3 230/256 vs F2 216 (+14题)</text>')

    # s65 & s100 badges
    parts.append(f'  <text x="{sx(63):.1f}" y="{sy(94.92)+22:.1f}" text-anchor="end" font-size="10.5" font-weight="700" fill="#6d28d9">纯SFT: 94.92%</text>')
    parts.append(f'  <text x="{sx(99):.1f}" y="{sy(98.44)-7:.1f}" text-anchor="end" font-size="11" font-weight="700" fill="#0f766e">98.44%!</text>')

    # Right panel: div_parens breakthrough (the hardest bucket!)
    rx = 556
    parts.append(f'  <rect x="{rx}" y="76" width="316" height="334" rx="10" fill="#f8fafc" stroke="#e2e8f0"/>')
    parts.append(f'  <text x="{rx+16}" y="102" font-size="13" font-weight="700" fill="#0f172a">为什么需要最后 35 步 RL？</text>')
    parts.append(f'  <text x="{rx+16}" y="120" font-size="11" fill="#64748b">看最难的一类题：带括号除法 div_parens（51题）</text>')

    stages = [
        ("裸考（0 步）", 0.0, "#94a3b8", "0 / 51"),
        ("RL-0（100 步纯 RL）", 52.9, "#64748b", "27 / 51"),
        ("F2 纯 SFT（60 步）", 78.4, "#2563eb", "40 / 51"),
        ("F3 纯 SFT（65 步）", 86.3, "#7c3aed", "44 / 51"),
        ("F3-B + 35 步 RL", 100.0, "#0d9488", "51 / 51 满分!"),
    ]
    for i, (lbl, pct, col, cnt) in enumerate(stages):
        yy = 144 + i * 44
        parts.append(f'  <text x="{rx+16}" y="{yy}" font-size="11" font-weight="600" fill="#1e293b">{lbl}</text>')
        parts.append(f'  <text x="{rx+300}" y="{yy}" text-anchor="end" font-size="10.5" font-weight="700" fill="{col}">{cnt}</text>')
        bw = 284 * (pct / 100.0)
        parts.append(f'  <rect x="{rx+16}" y="{yy+7}" width="284" height="12" rx="4" fill="#e2e8f0"/>')
        parts.append(f'  <rect x="{rx+16}" y="{yy+7}" width="{max(bw, 3):.1f}" height="12" rx="4" fill="{col}"/>')

    parts.append(f'  <line x1="{rx+16}" y1="364" x2="{rx+300}" y2="364" stroke="#e2e8f0"/>')
    parts.append(f'  <text x="{rx+16}" y="383" font-size="10.8" font-weight="700" fill="#0f766e">互补分工：SFT 搭算法骨架，RL 修最后手抖</text>')
    parts.append(f'  <text x="{rx+16}" y="399" font-size="10.2" fill="#475569">65 步纯 SFT 已打下 94.92%，35 步 RL 补齐最后 9 题</text>')

    return svg_wrap(W, H, "\n".join(parts))


def build_blog1_fig3() -> str:
    """Blog 1 Fig 3: Final 100-step scoreboard + 5-skill grand slam comparison."""
    W, H = 900, 390
    parts = []
    parts.append('  <text x="30" y="36" font-size="18" font-weight="700" fill="#0f172a">图 3 · 100 步终评总账：F3-B 拿下 98.44%（四类题全部 100% 满分）</text>')
    parts.append('  <text x="30" y="58" font-size="12.5" fill="#64748b">左：6 组实验 100 步终评阶梯（含 F1 高学习率 RL 崩塌反面教材）；右：五技能分桶对比</text>')

    # Left: horizontal bar ladder
    parts.append('  <rect x="28" y="74" width="420" height="296" rx="10" fill="#f8fafc" stroke="#e2e8f0"/>')
    parts.append('  <text x="44" y="99" font-size="13" font-weight="700" fill="#0f172a">A · 100 步终评准确率对比（256 题）</text>')

    bars = [
        ("F1 逆向折半（高LR崩塌）", 33.20, "#ef4444", "85/256"),
        ("RL-0 纯 RL 基线（0 SFT）", 66.80, "#94a3b8", "171/256"),
        ("F2-SGD（60+40 SGD）", 94.53, "#3b82f6", "242/256"),
        ("F2-Adam（60+40 锚定）", 97.27, "#10b981", "249/256"),
        ("F3-A（60+40 无跳跃）", 98.05, "#7c3aed", "251/256"),
        ("F3-B（65+35 无跳跃）", 98.44, "#0d9488", "252/256"),
    ]
    for i, (lbl, pct, col, cnt) in enumerate(bars):
        yy = 122 + i * 40
        parts.append(f'  <text x="44" y="{yy}" font-size="11" font-weight="600" fill="#1e293b">{lbl}</text>')
        parts.append(f'  <text x="432" y="{yy}" text-anchor="end" font-size="10.8" font-weight="700" fill="{col}">{pct:.2f}% ({cnt})</text>')
        bw = 388 * (pct / 100.0)
        parts.append(f'  <rect x="44" y="{yy+6}" width="388" height="12" rx="4" fill="#e2e8f0"/>')
        parts.append(f'  <rect x="44" y="{yy+6}" width="{bw:.1f}" height="12" rx="4" fill="{col}"/>')

    # Right: 5-skill comparison (RL-0 vs F3 Pure SFT 65 vs F3-B 65+35)
    rx = 468
    parts.append(f'  <rect x="{rx}" y="74" width="404" height="296" rx="10" fill="#f8fafc" stroke="#e2e8f0"/>')
    parts.append(f'  <text x="{rx+16}" y="99" font-size="13" font-weight="700" fill="#0f172a">B · 五技能分桶对比：四桶 100% 满分</text>')
    parts.append(f'  <rect x="{rx+16}" y="110" width="9" height="9" rx="2" fill="#94a3b8"/>')
    parts.append(f'  <text x="{rx+30}" y="118" font-size="10.5" fill="#475569">RL-0 纯RL (66.8%)</text>')
    parts.append(f'  <rect x="{rx+146}" y="110" width="9" height="9" rx="2" fill="#7c3aed"/>')
    parts.append(f'  <text x="{rx+160}" y="118" font-size="10.5" fill="#475569">纯SFT 65步 (94.9%)</text>')
    parts.append(f'  <rect x="{rx+282}" y="110" width="9" height="9" rx="2" fill="#0d9488"/>')
    parts.append(f'  <text x="{rx+296}" y="118" font-size="10.5" font-weight="700" fill="#0f766e">F3-B (98.4%)</text>')

    sk_rows = [
        ("纯加减 addsub",     98.1, 98.1, 100.0),
        ("扁平乘 mul_flat",   70.6, 98.0, 100.0),
        ("扁平除 div_flat",   47.1, 96.1, 92.2),
        ("括号乘 mul_parens", 64.7, 96.1, 100.0),
        ("括号除 div_parens", 52.9, 86.3, 100.0),
    ]
    for i, (sn, v0, vsft, vfin) in enumerate(sk_rows):
        yy = 136 + i * 44
        parts.append(f'  <text x="{rx+16}" y="{yy+16}" font-size="11" fill="#334155">{sn}</text>')
        bx, bw_max = rx + 124, 214
        for j, (v, col) in enumerate([(v0, "#cbd5e1"), (vsft, "#7c3aed"), (vfin, "#0d9488")]):
            w = v / 100.0 * bw_max
            by = yy + j * 9.5
            parts.append(f'  <rect x="{bx}" y="{by:.1f}" width="{w:.1f}" height="7.5" rx="2.5" fill="{col}"/>')
            if j == 2:
                tag = "100% ★" if v >= 99.9 else f"{v:.1f}%"
                parts.append(f'  <text x="{bx+w+6:.1f}" y="{by+7:.1f}" font-size="10" font-weight="700" fill="#0f766e">{tag}</text>')

    return svg_wrap(W, H, "\n".join(parts))


def build_blog3_fig0() -> str:
    """Blog 3 Fig 0: Upfront controlled-variable & diff matrix across 7 runs (P0 / H1 / H2 / A1-A3)."""
    W, H = 900, 385
    parts = []
    parts.append('  <text x="30" y="36" font-size="18" font-weight="700" fill="#0f172a">总览 · 10 条示范引导对照实验：控制变量与逐轮唯一改动</text>')

    parts.append('  <rect x="28" y="48" width="844" height="34" rx="8" fill="#f1f5f9" stroke="#cbd5e1"/>')
    parts.append('  <text x="42" y="69" font-size="11.5" font-weight="700" fill="#334155">全部相同：</text>')
    parts.append('  <text x="108" y="69" font-size="11.2" fill="#475569">基座 Qwen3-0.6B  ·  相同计算器环境  ·  测试时零提示裸考（固定 256 题五技能均匀考卷，基座裸考 12.9%）</text>')

    cols = [
        ("实验", 36, 108),
        ("10 条示范框架", 146, 152),
        ("自举与锚定改动", 300, 198),
        ("RL 步数", 500, 74),
        ("终评", 576, 104),
        ("工具/长度效率", 682, 186),
    ]
    hy = 104
    parts.append('  <rect x="28" y="90" width="844" height="28" rx="6" fill="#0f172a"/>')
    for title, cx, cw in cols:
        anchor = "middle" if title in ("RL 步数", "终评") else "start"
        tx = cx + cw / 2 if anchor == "middle" else cx + 4
        parts.append(f'  <text x="{tx:.1f}" y="{hy+4}" text-anchor="{anchor}" font-size="11" font-weight="700" fill="#f8fafc">{title}</text>')

    pills = {
        "blue": ("#dbeafe", "#1d4ed8"),
        "amber": ("#fef3c7", "#b45309"),
        "green": ("#d1fae5", "#047857"),
        "red": ("#fee2e2", "#b91c1c"),
        "purple": ("#ede9fe", "#6d28d9"),
        "teal": ("#ccfbf1", "#0f766e"),
    }

    rows = [
        ("P0 纯RL对照",  ("无（0 示范）", None),          ("500 步纯 RL 硬搜", None),          ("500s", None),       ("96.09%", None),       ("均调 9.4次 · 末20长 414", None)),
        ("H1-A 逆推纯解",("人类逆推（10条）", "blue"),     ("只留正确解 + 轻SFT20步", "blue"),   ("100s", None),       ("78.52%", None),       ("均调 2.5次 · 遇难早放弃", "blue")),
        ("H1-B 逆推纠错",("人类逆推（10条）", None),       ("+缝合“首轮错→校验→换枝”", "blue"),   ("100s", None),       ("81.64%", "blue"),     ("均调 4.8次 · +3.1pp", "blue")),
        ("H2 逆推500步", ("人类逆推（10条）", None),       ("撤效率扣分 + 0.05 锚定", "teal"),   ("500s", "teal"),     ("93.75%", "teal"),     ("均调 3.8次 (-60%) · 391 tok", "teal")),
        ("A1 枚举先导",  ("S1–S6 分阶段枚举", "purple"),   ("退火锚定 0.05→0.01", "purple"),    ("100s", None),       ("87.50%*", "purple"),  ("峰值 89.1% · 336 tok", "purple")),
        ("A2 标题消融",  ("改英文长标题 CamelCase", "red"),("+禁伪造<out> +单轮解析", "green"),  ("100s 早停", "red"), ("75.78% ↓", "red"),    ("0伪造 / 重复-80%，但路由跌", "red")),
        ("A3 枚举500步", ("回归紧凑 S1–S6", "green"),      ("保留全部修复 + 退火锚定", "green"), ("500s", "green"),    ("95.31%!", "green"),   ("296 tok (-28.5%) · 0/140伪造", "green")),
    ]

    for r_idx, row in enumerate(rows):
        ry = 122 + r_idx * 34
        bg = "#ffffff" if r_idx % 2 == 0 else "#f8fafc"
        parts.append(f'  <rect x="28" y="{ry}" width="844" height="32" rx="4" fill="{bg}"/>')
        parts.append(f'  <line x1="28" y1="{ry+32}" x2="872" y2="{ry+32}" stroke="#f1f5f9" stroke-width="1"/>')
        parts.append(f'  <text x="{cols[0][1]+4}" y="{ry+20}" font-size="11.2" font-weight="700" fill="#0f172a">{row[0]}</text>')
        for c_idx in range(1, len(cols)):
            raw_txt, style = row[c_idx]
            esc_txt = raw_txt.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            cx, cw = cols[c_idx][1], cols[c_idx][2]
            is_center = c_idx in (3, 4)
            if style:
                pbg, pfg = pills[style]
                parts.append(f'  <rect x="{cx+2}" y="{ry+5}" width="{cw-4}" height="22" rx="5" fill="{pbg}"/>')
                tx = cx + cw / 2 if is_center else cx + 8
                anchor = "middle" if is_center else "start"
                parts.append(f'  <text x="{tx:.1f}" y="{ry+20}" text-anchor="{anchor}" font-size="10.2" font-weight="700" fill="{pfg}">{esc_txt}</text>')
            else:
                tx = cx + cw / 2 if is_center else cx + 4
                anchor = "middle" if is_center else "start"
                parts.append(f'  <text x="{tx:.1f}" y="{ry+20}" text-anchor="{anchor}" font-size="10.2" fill="#64748b">{esc_txt}</text>')

    parts.append('  <text x="32" y="373" font-size="10.5" fill="#64748b">注：H 系列与 A 系列仅人工手写 10 条零泄漏示范，经 3-shot 上下文自举扩充训练池、20 步轻 SFT 后进入去提示 RL；*A1 在第 80 步即触顶 89.06%。</text>')
    return svg_wrap(W, H, "\n".join(parts))


def build_blog3_fig1() -> str:
    """Blog 3 Fig 1: 10-Gold Pipeline + Real Opening Comparison across Pure RL / Backward / Algo-TIR."""
    W, H = 900, 470
    parts = []
    parts.append('  <text x="30" y="36" font-size="18" font-weight="700" fill="#0f172a">图 1 · 10 条示范怎样刻进权重里？——流程与三种思维框架的真实开局对比</text>')
    parts.append('  <text x="30" y="58" font-size="12.5" fill="#64748b">测试时完全不给提示（0-shot 裸考）：同样面对一道题，模型第一步提出什么问题，决定了后面省多少步</text>')

    # Top: 4-step pipeline flow
    steps = [
        ("① 10 条人工金标", "只写 10 条零泄漏示范\n（如逆推或 S1–S6 枚举）", "#eef2ff", "#4338ca", "#c7d2fe"),
        ("② 多轮校验自举", "3-shot 上下文解题\n错题给校验→再试（79.7%）", "#ecfeff", "#0e7490", "#a5f3fc"),
        ("③ 20 步轻 SFT", "把自举草稿快速刻进权重\n裸考立刻从 12.9%→45%", "#f5f3ff", "#6d28d9", "#ddd6fe"),
        ("④ 退火去提示 RL", "完全撤掉提示做 RL\n保留微弱锚定防洗回盲搜", "#ecfdf5", "#047857", "#a7f3d0"),
    ]
    for i, (t, sub, bg, fg, bd) in enumerate(steps):
        bx = 28 + i * 217
        parts.append(f'  <rect x="{bx}" y="76" width="194" height="78" rx="10" fill="{bg}" stroke="{bd}" stroke-width="1.2"/>')
        parts.append(f'  <text x="{bx+14}" y="100" font-size="12.5" font-weight="700" fill="{fg}">{t}</text>')
        lns = sub.split("\n")
        parts.append(f'  <text x="{bx+14}" y="121" font-size="10.5" fill="#334155">{lns[0]}</text>')
        parts.append(f'  <text x="{bx+14}" y="138" font-size="10.5" fill="#475569">{lns[1]}</text>')
        if i < 3:
            ax = bx + 197
            parts.append(f'  <line x1="{ax}" y1="115" x2="{ax+14}" y2="115" stroke="#94a3b8" stroke-width="2"/>')
            parts.append(f'  <polygon points="{ax+17},115 {ax+11},111 {ax+11},119" fill="#94a3b8"/>')

    # Bottom: 3 side-by-side real trajectory cards!
    cards = [
        (
            "P0 纯 RL（500 步）· 广度盲搜",
            "真实成功轨迹 [6, 8, 1] → 1（调 12 次计算器）",
            "#f8fafc", "#cbd5e1", "#475569",
            [
                "<calc>(8 - 6) / 1</calc><out>2</out>  # 错",
                "<calc>(6 - 8) + 1</calc><out>-1</out> # 错",
                "<calc>1 * (8 - 6)</calc><out>2</out>  # 错",
                "<calc>(8 / 6) + 1</calc><out>7/3</out># 错",
                "<calc>(8 - 6) * 1</calc><out>2</out>  # 错",
                "...一路摸了 12 次才命中",
            ],
            "成功平均 9.4 次调用 · 像勤奋的试错机器",
            "#475569",
        ),
        (
            "H2 10金标人类逆推 · 盯目标反推",
            "真实裸考轨迹 [6, 10, 16] → 1（仅 2 次！）",
            "#f0fdfa", "#99f6e4", "#0f766e",
            [
                "Target 1 divides 10: try 10/(a-b).",
                "Work backward: 10 / 10 = 1.",
                "<calc>10 / 10</calc><out>1 (missing)</out>",
                "Need 6 & 16 to make 10: 16 - 6 = 10.",
                "<calc>(16 - 6) / 10</calc><out>1</out>",
                "<answer> (16 - 6) / 10 </answer>",
            ],
            "成功仅 3.8 次 (-60%) · 60% 留存逆推习惯",
            "#0f766e",
        ),
        (
            "A3 10金标 S1–S6 · 分阶段系统扫盘",
            "真实裸考轨迹 [14, 3, 18] → 84（仅 4 次！）",
            "#f5f3ff", "#ddd6fe", "#6d28d9",
            [
                "Sort [18, 14, 3], T = 84.",
                "S1: <calc>18+14-3</calc><out>29</out>",
                "    <calc>18+3-14</calc><out>7</out>",
                "    <calc>18+14+3</calc><out>35</out>",
                "S2: <calc>18 * 14 / 3</calc><out>84</out>",
                "<answer> 18 * 14 / 3 </answer>",
            ],
            "末20步长仅 296 tok (-28.5%) · 0 废话",
            "#6d28d9",
        ),
    ]
    for i, (title, sub, bg, bd, tc, lines, foot, fc) in enumerate(cards):
        cx = 28 + i * 288
        parts.append(f'  <rect x="{cx}" y="172" width="272" height="276" rx="10" fill="{bg}" stroke="{bd}" stroke-width="1.2"/>')
        parts.append(f'  <text x="{cx+14}" y="198" font-size="12.5" font-weight="700" fill="{tc}">{title}</text>')
        parts.append(f'  <text x="{cx+14}" y="216" font-size="10.2" fill="#64748b">{sub}</text>')
        parts.append(f'  <rect x="{cx+12}" y="226" width="248" height="174" rx="7" fill="#ffffff" stroke="#e2e8f0"/>')
        for j, ln in enumerate(lines):
            esc = ln.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            hi = ("<answer>" in ln) or ("Work backward" in ln) or ("S2:" in ln)
            col = tc if hi else "#334155"
            fw = "700" if hi else "400"
            parts.append(f'  <text x="{cx+20}" y="{248+j*25}" font-family="{MONO}" font-size="9.6" font-weight="{fw}" fill="{col}">{esc}</text>')
        parts.append(f'  <text x="{cx+14}" y="424" font-size="10.8" font-weight="700" fill="{fc}">{foot}</text>')
        parts.append(f'  <text x="{cx+14}" y="440" font-size="9.8" fill="#64748b">500 步终评全程撤掉提示，靠权重自发写出</text>')

    return svg_wrap(W, H, "\n".join(parts))


def build_blog3_fig2() -> str:
    """Blog 3 Fig 2: 500-step curves (P0 vs H2 vs A3 + A2 ablation) & Efficiency Pareto."""
    W, H = 900, 445
    parts = []
    parts.append('  <text x="30" y="36" font-size="18" font-weight="700" fill="#0f172a">图 2 · 同样跑 500 步：换一套框架与标签，准确率、长度和稳态全变了</text>')
    parts.append('  <text x="30" y="58" font-size="12.5" fill="#64748b">左：500 步爬坡轨迹与 A2 长标题消融暴跌；右：精度 vs 长度/调用次数/方差的帕累托对比</text>')

    # Left: 0 -> 500 curves
    ml, pw, mt, ph = 64, 466, 102, 272
    def sx(st: float) -> float:
        return ml + (st / 500.0) * pw
    def sy(pct: float) -> float:
        return mt + (100.0 - pct) / 90.0 * ph

    for yv in [10, 30, 50, 70, 90, 100]:
        yy = sy(yv)
        parts.append(f'  <line x1="{ml}" y1="{yy:.1f}" x2="{ml+pw}" y2="{yy:.1f}" stroke="{"#cbd5e1" if yv==10 else "#f1f5f9"}" stroke-width="1"/>')
        parts.append(f'  <text x="{ml-8}" y="{yy+4:.1f}" text-anchor="end" font-size="11" fill="#64748b">{yv}%</text>')
    for xv in [0, 100, 200, 300, 400, 500]:
        xx = sx(xv)
        parts.append(f'  <line x1="{xx:.1f}" y1="{mt}" x2="{xx:.1f}" y2="{mt+ph}" stroke="#f8fafc" stroke-width="1"/>')
        parts.append(f'  <text x="{xx:.1f}" y="{mt+ph+20}" text-anchor="middle" font-size="11" fill="#64748b">{xv}</text>')
    parts.append(f'  <text x="{ml+pw/2:.1f}" y="{mt+ph+44}" text-anchor="middle" font-size="11.5" fill="#475569">RL 训练步数（0 → 500 步）</text>')

    p0_pts = eval_points(load_arm("exp15_500steps_batch", 0))
    h2_pts = eval_points(load_arm("exp17_mode_b_500steps", 0))
    a3_pts = eval_points(load_arm("exp18_v3_s1s6_500s", 0))
    a2_pts = eval_points(load_arm("exp18_v2_algo_enum_500s", 0))

    # Legend
    parts.append('  <line x1="64" y1="84" x2="84" y2="84" stroke="#94a3b8" stroke-width="2.2" stroke-dasharray="5,3"/>')
    parts.append('  <text x="89" y="88" font-size="10.8" fill="#475569">P0 纯RL (96.1%)</text>')
    parts.append('  <line x1="194" y1="84" x2="214" y2="84" stroke="#0d9488" stroke-width="2.4"/>')
    parts.append('  <text x="219" y="88" font-size="10.8" fill="#0f766e">H2 逆推 (93.8%)</text>')
    parts.append('  <line x1="322" y1="84" x2="342" y2="84" stroke="#7c3aed" stroke-width="2.8"/>')
    parts.append('  <text x="347" y="88" font-size="10.8" font-weight="700" fill="#5b21b6">A3 S1–S6 (95.3%)</text>')
    parts.append('  <line x1="464" y1="84" x2="484" y2="84" stroke="#ef4444" stroke-width="2.2"/>')
    parts.append('  <text x="489" y="88" font-size="10.8" fill="#b91c1c">A2 长标题</text>')

    for pts, col, sw, dash in [
        (p0_pts, "#94a3b8", 2.1, "5,3"),
        (h2_pts, "#0d9488", 2.3, ""),
        (a2_pts, "#ef4444", 2.2, ""),
        (a3_pts, "#7c3aed", 2.8, ""),
    ]:
        pstr = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in pts)
        da = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'  <polyline fill="none" stroke="{col}" stroke-width="{sw}"{da} stroke-linejoin="round" stroke-linecap="round" points="{pstr}"/>')
        for x, y in pts:
            r = 3.5 if x in (0, 100, 425, 500) else 2.2
            parts.append(f'  <circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="{r}" fill="{col}" stroke="#ffffff" stroke-width="1"/>')

    # Callout for A2 early stop @ 100
    xa2, ya2 = sx(100), sy(75.78)
    parts.append(f'  <line x1="{xa2:.1f}" y1="{ya2+5:.1f}" x2="{xa2+44:.1f}" y2="{ya2+42:.1f}" stroke="#ef4444" stroke-width="1.2"/>')
    parts.append(f'  <rect x="{xa2+14:.1f}" y="{ya2+42:.1f}" width="212" height="36" rx="6" fill="#fef2f2" stroke="#fca5a5"/>')
    parts.append(f'  <text x="{xa2+120:.1f}" y="{ya2+57:.1f}" text-anchor="middle" font-size="10.2" font-weight="700" fill="#b91c1c">A2 消融早停 @100s：75.8% (-11.7pp)</text>')
    parts.append(f'  <text x="{xa2+120:.1f}" y="{ya2+71:.1f}" text-anchor="middle" font-size="9.8" fill="#dc2626">对 0.6B，单 token S1..S6 完胜英文长标题</text>')

    # Callout for step 0 jump (placed cleanly in open space right of the steep ramp)
    parts.append(f'  <line x1="{sx(4):.1f}" y1="{sy(44):.1f}" x2="{sx(46):.1f}" y2="{sy(36):.1f}" stroke="#0f766e" stroke-width="1" opacity="0.7"/>')
    parts.append(f'  <text x="{sx(50):.1f}" y="{sy(36)+3:.1f}" font-size="10.2" font-weight="700" fill="#0f766e">20步轻SFT起步 40%–44%</text>')
    parts.append(f'  <text x="{sx(16):.1f}" y="{sy(14.45)+4:.1f}" font-size="10" fill="#64748b">纯RL起步 14.5%</text>')

    # Right panel: Multi-axis Efficiency comparison cards
    rx = 556
    parts.append(f'  <rect x="{rx}" y="76" width="316" height="340" rx="10" fill="#f8fafc" stroke="#e2e8f0"/>')
    parts.append(f'  <text x="{rx+16}" y="102" font-size="13" font-weight="700" fill="#0f172a">500 步综合效率对比（帕累托权衡）</text>')

    blocks = [
        ("末 20 步平均输出长度（越短越省算力）", [
            ("P0 纯 RL", 414.3, 450, "#94a3b8", "414 tok"),
            ("H2 逆推", 390.6, 450, "#0d9488", "391 tok"),
            ("A3 S1–S6", 296.1, 450, "#7c3aed", "296 tok (-28.5%)"),
        ]),
        ("成功样本平均工具调用（越少越像直觉）", [
            ("P0 纯 RL", 9.4, 10.5, "#94a3b8", "9.4 次"),
            ("H2 逆推", 3.8, 10.5, "#0d9488", "3.8 次 (-60%!)"),
            ("A3 S1–S6", 6.4, 10.5, "#7c3aed", "6.4 次 @s499"),
        ]),
        ("后半程稳态方差 s350–500（越小越稳）", [
            ("P0 纯 RL", 1.88, 2.2, "#94a3b8", "±1.88%"),
            ("H2 逆推", 1.16, 2.2, "#0d9488", "±1.16% (-38%)"),
            ("A3 S1–S6", 1.27, 2.2, "#7c3aed", "±1.27% (-32%)"),
        ]),
    ]
    for b_idx, (btitle, items) in enumerate(blocks):
        by = 128 + b_idx * 96
        parts.append(f'  <text x="{rx+16}" y="{by}" font-size="11" font-weight="700" fill="#1e293b">{btitle}</text>')
        for j, (nm, val, vmax, col, vstr) in enumerate(items):
            yy = by + 12 + j * 22
            parts.append(f'  <text x="{rx+16}" y="{yy+10}" font-size="10.2" fill="#475569">{nm}</text>')
            bx, bw_max = rx + 82, 132
            w = val / vmax * bw_max
            parts.append(f'  <rect x="{bx}" y="{yy}" width="{w:.1f}" height="12" rx="3.5" fill="{col}"/>')
            parts.append(f'  <text x="{bx+w+6:.1f}" y="{yy+10}" font-size="10" font-weight="700" fill="{col}">{vstr}</text>')

    return svg_wrap(W, H, "\n".join(parts))


def build_blog3_fig3() -> str:
    """Blog 3 Fig 3: 5-skill breakdown (P0 vs H2 vs A3) + A3 div_flat blindspot anatomy."""
    W, H = 900, 405
    parts = []
    parts.append('  <text x="30" y="36" font-size="18" font-weight="700" fill="#0f172a">图 3 · 你教给它的框架，既抬高了上限，也划定了盲区</text>')
    parts.append('  <text x="30" y="58" font-size="12.5" fill="#64748b">左：A3 在最难的双括号桶全面碾压纯 RL（100% / 96.1%），四难桶追平；右：剩下的 12 道错题里 7 道集中在扁平除法</text>')

    # Left: 5-skill grouped bars
    parts.append('  <rect x="28" y="74" width="474" height="308" rx="10" fill="#f8fafc" stroke="#e2e8f0"/>')
    parts.append('  <text x="44" y="99" font-size="13" font-weight="700" fill="#0f172a">A · 500 步终评五技能对比（%）</text>')
    parts.append('  <rect x="44" y="110" width="9" height="9" rx="2" fill="#94a3b8"/>')
    parts.append('  <text x="58" y="118" font-size="10.5" fill="#475569">P0 纯RL (96.1%)</text>')
    parts.append('  <rect x="172" y="110" width="9" height="9" rx="2" fill="#0d9488"/>')
    parts.append('  <text x="186" y="118" font-size="10.5" fill="#0f766e">H2 逆推 (93.8%)</text>')
    parts.append('  <rect x="296" y="110" width="9" height="9" rx="2" fill="#7c3aed"/>')
    parts.append('  <text x="310" y="118" font-size="10.5" font-weight="700" fill="#5b21b6">A3 S1–S6 (95.3%)</text>')

    # Vertical grouped bars, y range 80%..100% -> y=322..146 (176px / 20% = 8.8 px/%)
    y0, hbar = 322, 176
    for pct in [80, 85, 90, 95, 100]:
        yy = y0 - (pct - 80) / 20.0 * hbar
        parts.append(f'  <line x1="66" y1="{yy:.1f}" x2="484" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'  <text x="60" y="{yy+4:.1f}" text-anchor="end" font-size="10.2" fill="#64748b">{pct}%</text>')

    groups = [
        ("纯加减",   100.0, 100.0, 96.2, False),
        ("扁平乘",    96.1,  92.2, 98.0, False),
        ("扁平除",   100.0,  88.2, 86.3, True),
        ("括号乘",    96.1,  98.0, 100.0, False),
        ("括号除",    88.2,  90.2, 96.1, False),
    ]
    for i, (gn, vp, vh, va, is_gap) in enumerate(groups):
        gx = 82 + i * 80
        for j, (v, col) in enumerate([(vp, "#94a3b8"), (vh, "#0d9488"), (va, "#f59e0b" if is_gap else "#7c3aed")]):
            bh = max((v - 80.0) / 20.0 * hbar, 4.0)
            bx = gx + j * 20
            parts.append(f'  <rect x="{bx}" y="{y0 - bh:.1f}" width="17" height="{bh:.1f}" rx="3.5" fill="{col}"/>')
            if j == 2:
                tag = "100!" if v >= 99.9 else (f"{v:.1f}!" if v == 96.1 else f"{v:.1f}")
                tcol = "#b45309" if is_gap else "#6d28d9"
                parts.append(f'  <text x="{bx+8.5:.1f}" y="{y0 - bh - 5:.1f}" text-anchor="middle" font-size="9.8" font-weight="700" fill="{tcol}">{tag}</text>')
        parts.append(f'  <text x="{gx+28}" y="{y0+18}" text-anchor="middle" font-size="11" font-weight="600" fill="#1e293b">{gn}</text>')
    parts.append('  <text x="44" y="366" font-size="10.5" font-weight="600" fill="#5b21b6">★ A3 括号乘 51/51 满分、括号除 +7.9pp 领先纯 RL；四难桶均分 95.10% 追平纯 RL</text>')

    # Right: Failure anatomy card for A3
    rx = 520
    parts.append(f'  <rect x="{rx}" y="74" width="352" height="308" rx="10" fill="#fffbeb" stroke="#fde68a"/>')
    parts.append(f'  <text x="{rx+16}" y="100" font-size="13" font-weight="700" fill="#92400e">B · 框架的代价：A3 剩余 12 道错题里 7 道是扁平除</text>')
    parts.append(f'  <text x="{rx+16}" y="119" font-size="10.8" fill="#78350f">凡是 S4 没及时扫到的 c±a/b、a/b/c，会被推到预算边缘</text>')

    misses = [
        ("[16, 8, 9] → 7",   "正解 9 - 16/8",    "S1..S50 没试 c-a/b，截断"),
        ("[24, 4, 3] → 2",   "正解 24 / 4 / 3",  "试完 24/4-3 就停，漏连除"),
        ("[25, 3, 25] → 4",  "正解 3 + 25/25",   "跑进 S62 无序枚举，截断"),
        ("[10, 20, 22] → 24","正解 22 + 20/10",  "漏 c+a/b，退回无效组合"),
    ]
    for i, (q, ans, why) in enumerate(misses):
        yy = 142 + i * 32
        parts.append(f'  <rect x="{rx+14}" y="{yy-13}" width="324" height="26" rx="5" fill="#ffffff" stroke="#fef08a"/>')
        parts.append(f'  <text x="{rx+22}" y="{yy+4}" font-family="{MONO}" font-size="9.8" font-weight="700" fill="#1e293b">{q}</text>')
        parts.append(f'  <text x="{rx+128}" y="{yy+4}" font-size="10" font-weight="700" fill="#047857">{ans}</text>')
        parts.append(f'  <text x="{rx+214}" y="{yy+4}" font-size="9.6" fill="#92400e">{why}</text>')

    # Dramatic F5 callout
    parts.append(f'  <rect x="{rx+14}" y="274" width="324" height="94" rx="7" fill="#fff1f2" stroke="#fecdd3"/>')
    parts.append(f'  <text x="{rx+24}" y="294" font-size="11" font-weight="700" fill="#9f1239">最戏剧化的一道错卷 · [6, 19, 24] → 76（第 500 步）</text>')
    parts.append(f'  <text x="{rx+24}" y="314" font-family="{MONO}" font-size="9.8" fill="#334155">S30: &lt;calc&gt;24 * 6 - 19&lt;/calc&gt;&lt;out&gt;125 (dup)&lt;/out&gt;</text>')
    parts.append(f'  <text x="{rx+24}" y="331" font-family="{MONO}" font-size="9.8" font-weight="700" fill="#be123c">S32: &lt;calc&gt;(24 * 19) / 6&lt;/calc&gt;&lt;out&gt;76&lt;/  [撞1024截断!]</text>')
    parts.append(f'  <text x="{rx+24}" y="355" font-size="10" fill="#881337">恰在第 39 次计算算中 76，却因前面走远路刚好差 2 个 token 截断</text>')

    return svg_wrap(W, H, "\n".join(parts))


def main() -> None:
    figs = {
        "blog1-fig0-exp-matrix.svg": build_blog1_fig0(),
        "blog1-fig1-draft-evolution.svg": build_blog1_fig1(),
        "blog1-fig2-sft-curves.svg": build_blog1_fig2(),
        "blog1-fig3-final-breakdown.svg": build_blog1_fig3(),
        "blog2-fig0-exp-matrix.svg": build_blog2_fig0(),
        "blog2-fig1-tool-vs-reward-100s.svg": build_blog2_fig1(),
        "blog2-fig2-reward-shapes-thinking.svg": build_blog2_fig2(),
        "blog2-fig3-500step-scaling.svg": build_blog2_fig3(),
        "blog3-fig0-exp-matrix.svg": build_blog3_fig0(),
        "blog3-fig1-pipeline-and-mindset.svg": build_blog3_fig1(),
        "blog3-fig2-efficiency-pareto.svg": build_blog3_fig2(),
        "blog3-fig3-framework-tradeoff.svg": build_blog3_fig3(),
    }
    for name, content in figs.items():
        ET.fromstring(content)
        (OUT_DIR / name).write_text(content, encoding="utf-8")
        print("OK:", name, len(content), "bytes")


if __name__ == "__main__":
    main()
