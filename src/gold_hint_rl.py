"""Exp16 utilities: 10 Human Gold Trajectories -> ICL Bootstrapping -> Light SFT -> Context-Distilled Hint-RL.

Strictly zero-leakage: all 10 handcrafted human reasoning trajectories are verified disjoint from
the immutable Exp9 256-problem test set and 128-problem val set. Every environment-injected
`<out>...</out>` span is masked out (`-100`) during SFT and Context-Distillation NLL updates.
"""
from __future__ import annotations

import gc
import math
import random
import re
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from src.countdown import (
    CountdownProblem,
    classify_problem_skill,
    compute_reward,
    count_unpaired_out_tags,
    evaluate_calc_expr,
    extract_answer,
    format_messages,
    has_strict_single_answer_format,
)
from src.engine import build_prompt_ids_list


@dataclass(frozen=True)
class GoldSeed:
    """One human-authored high-quality Countdown TIR trajectory."""

    numbers: tuple[int, ...]
    target: int
    solution: str
    skill: str
    strategy: str
    completion: str

    def to_problem(self) -> CountdownProblem:
        return CountdownProblem(
            numbers=list(self.numbers),
            target=self.target,
            solution=self.solution,
        )


# Exactly 10 human-authored trajectories covering all 5 skill buckets + Exp15 blind spots
# (*1 identity, (a/b)*c fraction-first, c/(a-b) paren division, and clean backward-chaining).
# NOTE: No <think>...</think> wrapper here because Qwen3's chat template with
# `enable_thinking=False` already emits `<think>\n\n</think>\n\n` before assistant turns
# and strips `<think>...</think>` blocks from multi-turn assistant history!
HUMAN_GOLD_SEEDS: tuple[GoldSeed, ...] = (
    GoldSeed(
        numbers=(7, 15, 4),
        target=18,
        solution="15 + 7 - 4",
        skill="addsub",
        strategy="direct_addsub",
        completion=(
            "Target 18 is close to 15 + 7 = 22, and 22 - 4 = 18.\n"
            "<calc>15 + 7 - 4</calc><out>18</out>\n"
            "Matches target 18.\n"
            "<answer> 15 + 7 - 4 </answer>"
        ),
    ),
    GoldSeed(
        numbers=(6, 9, 11),
        target=65,
        solution="6 * 9 + 11",
        skill="mul_flat",
        strategy="backward_sub_then_mul",
        completion=(
            "Work backward from target 65: subtract 11.\n"
            "<calc>65 - 11</calc><out>54</out>\n"
            "Can 6 and 9 make 54? Yes, 6 * 9 = 54.\n"
            "<calc>6 * 9 + 11</calc><out>65</out>\n"
            "Matches target 65.\n"
            "<answer> 6 * 9 + 11 </answer>"
        ),
    ),
    GoldSeed(
        numbers=(1, 3, 13),
        target=39,
        solution="(3 * 13) * 1",
        skill="mul_flat",
        strategy="identity_mul_one",
        completion=(
            "Notice 1 is available: multiplying or dividing by 1 preserves any value. Check 3 * 13.\n"
            "<calc>3 * 13</calc><out>39</out>\n"
            "That already equals 39, so multiply by 1 to use all numbers.\n"
            "<calc>(3 * 13) * 1</calc><out>39</out>\n"
            "<answer> (3 * 13) * 1 </answer>"
        ),
    ),
    GoldSeed(
        numbers=(18, 3, 7),
        target=13,
        solution="18 / 3 + 7",
        skill="div_flat",
        strategy="backward_sub_then_div",
        completion=(
            "Work backward from 13: 13 - 7 = 6, and 18 / 3 = 6.\n"
            "<calc>18 / 3 + 7</calc><out>13</out>\n"
            "Matches target 13.\n"
            "<answer> 18 / 3 + 7 </answer>"
        ),
    ),
    GoldSeed(
        numbers=(4, 8, 18),
        target=9,
        solution="(4 / 8) * 18",
        skill="div_flat",
        strategy="fraction_first_div_then_mul",
        completion=(
            "Target 9 is half of 18, and 4 / 8 = 1/2. Dividing first can produce a clean fraction.\n"
            "<calc>(4 / 8) * 18</calc><out>9</out>\n"
            "Matches target 9.\n"
            "<answer> (4 / 8) * 18 </answer>"
        ),
    ),
    GoldSeed(
        numbers=(5, 7, 8),
        target=96,
        solution="(5 + 7) * 8",
        skill="mul_parens",
        strategy="backward_div_then_add",
        completion=(
            "Target 96 is large: check if 96 is divisible by 8.\n"
            "<calc>96 / 8</calc><out>12</out>\n"
            "Need 5 and 7 to make 12: 5 + 7 = 12.\n"
            "<calc>(5 + 7) * 8</calc><out>96</out>\n"
            "<answer> (5 + 7) * 8 </answer>"
        ),
    ),
    GoldSeed(
        numbers=(19, 6, 7),
        target=91,
        solution="(19 - 6) * 7",
        skill="mul_parens",
        strategy="backward_div_then_sub",
        completion=(
            "Target 91 is large: check if 91 is divisible by 7.\n"
            "<calc>91 / 7</calc><out>13</out>\n"
            "Need 19 and 6 to make 13: 19 - 6 = 13.\n"
            "<calc>(19 - 6) * 7</calc><out>91</out>\n"
            "<answer> (19 - 6) * 7 </answer>"
        ),
    ),
    GoldSeed(
        numbers=(13, 15, 7),
        target=4,
        solution="(13 + 15) / 7",
        skill="div_parens",
        strategy="backward_mul_then_add",
        completion=(
            "Target 4 is small: try (a + b) / c. Work backward: 4 * 7 = 28.\n"
            "<calc>4 * 7</calc><out>28</out>\n"
            "Can 13 and 15 make 28? Yes, 13 + 15 = 28.\n"
            "<calc>(13 + 15) / 7</calc><out>4</out>\n"
            "<answer> (13 + 15) / 7 </answer>"
        ),
    ),
    GoldSeed(
        numbers=(22, 19, 15),
        target=5,
        solution="15 / (22 - 19)",
        skill="div_parens",
        strategy="backward_divisor_diff",
        completion=(
            "Target 5 is small and divides 15: try 15 / (a - b). Work backward: 15 / 5 = 3.\n"
            "<calc>15 / 5</calc><out>3</out>\n"
            "Can 22 and 19 make 3? Yes, 22 - 19 = 3.\n"
            "<calc>15 / (22 - 19)</calc><out>5</out>\n"
            "<answer> 15 / (22 - 19) </answer>"
        ),
    ),
    GoldSeed(
        numbers=(17, 11, 24),
        target=4,
        solution="24 / (17 - 11)",
        skill="div_parens",
        strategy="backward_pivot_backtrack",
        completion=(
            "Target 4 is small. First check if 4 * 11 = 44 can be made from 17 and 24: 17 + 24 = 41, no.\n"
            "Pivot to c / (a - b): 24 is divisible by 4.\n"
            "<calc>24 / 4</calc><out>6</out>\n"
            "Can 17 and 11 make 6? Yes, 17 - 11 = 6.\n"
            "<calc>24 / (17 - 11)</calc><out>4</out>\n"
            "<answer> 24 / (17 - 11) </answer>"
        ),
    ),
)

# Exp18: Exactly 10 zero-leakage systematic canonical enumeration TIR trajectories (Algo-TIR).
# Descending Sort [a, b, c], T=... followed by zero-chatter staged canonical search:
#   S1: add/sub | S2: a*b*c & (u*v)/w (covers *1 identity & fraction-first (a/b)*c) |
#   S3: u*v±w   | S4: u/v±w | S5: (u±v)*w | S6: (u±v)/w & w/(u±v).
ALGO_ENUM_GOLD_SEEDS: tuple[GoldSeed, ...] = (
    GoldSeed(
        numbers=(7, 15, 4),
        target=18,
        solution="15 + 7 - 4",
        skill="addsub",
        strategy="algo_s1_addsub_1",
        completion=(
            "Sort [15, 7, 4], T=18.\n"
            "S1: <calc>15 + 7 + 4</calc><out>26</out> <calc>15 + 7 - 4</calc><out>18</out>\n"
            "<answer> 15 + 7 - 4 </answer>"
        ),
    ),
    GoldSeed(
        numbers=(5, 16, 9),
        target=12,
        solution="16 + 5 - 9",
        skill="addsub",
        strategy="algo_s1_addsub_2",
        completion=(
            "Sort [16, 9, 5], T=12.\n"
            "S1: <calc>16 + 9 + 5</calc><out>30</out> <calc>16 + 9 - 5</calc><out>20</out> <calc>16 + 5 - 9</calc><out>12</out>\n"
            "<answer> 16 + 5 - 9 </answer>"
        ),
    ),
    GoldSeed(
        numbers=(1, 3, 13),
        target=39,
        solution="13 * 3 * 1",
        skill="mul_flat",
        strategy="algo_s2_identity_one",
        completion=(
            "Sort [13, 3, 1], T=39.\n"
            "S1: <calc>13 + 3 + 1</calc><out>17</out> <calc>13 + 3 - 1</calc><out>15</out>\n"
            "S2: <calc>13 * 3 * 1</calc><out>39</out>\n"
            "<answer> 13 * 3 * 1 </answer>"
        ),
    ),
    GoldSeed(
        numbers=(4, 8, 18),
        target=9,
        solution="(18 * 4) / 8",
        skill="div_flat",
        strategy="algo_s2_mul_div_frac",
        completion=(
            "Sort [18, 8, 4], T=9.\n"
            "S1: <calc>18 + 8 - 4</calc><out>22</out> <calc>18 + 4 - 8</calc><out>14</out>\n"
            "S2: <calc>(18 * 8) / 4</calc><out>36</out> <calc>(18 * 4) / 8</calc><out>9</out>\n"
            "<answer> (18 * 4) / 8 </answer>"
        ),
    ),
    GoldSeed(
        numbers=(6, 9, 11),
        target=43,
        solution="9 * 6 - 11",
        skill="mul_flat",
        strategy="algo_s3_mul_sub",
        completion=(
            "Sort [11, 9, 6], T=43.\n"
            "S1: <calc>11 + 9 + 6</calc><out>26</out> <calc>11 + 9 - 6</calc><out>14</out>\n"
            "S2: <calc>(11 * 9) / 6</calc><out>33/2</out>\n"
            "S3: <calc>11 * 9 - 6</calc><out>93</out> <calc>11 * 6 - 9</calc><out>57</out> <calc>9 * 6 - 11</calc><out>43</out>\n"
            "<answer> 9 * 6 - 11 </answer>"
        ),
    ),
    GoldSeed(
        numbers=(18, 3, 14),
        target=8,
        solution="14 - 18 / 3",
        skill="div_flat",
        strategy="algo_s4_div_sub",
        completion=(
            "Sort [18, 14, 3], T=8.\n"
            "S1: <calc>18 + 14 - 3</calc><out>29</out> <calc>18 + 3 - 14</calc><out>7</out>\n"
            "S2: <calc>(18 * 3) / 14</calc><out>27/7</out>\n"
            "S4: <calc>18 / 3 + 14</calc><out>20</out> <calc>14 - 18 / 3</calc><out>8</out>\n"
            "<answer> 14 - 18 / 3 </answer>"
        ),
    ),
    GoldSeed(
        numbers=(5, 7, 8),
        target=96,
        solution="(7 + 5) * 8",
        skill="mul_parens",
        strategy="algo_s5_mul_parens_sum",
        completion=(
            "Sort [8, 7, 5], T=96.\n"
            "S1: <calc>8 + 7 + 5</calc><out>20</out>\n"
            "S2: <calc>8 * 7 * 5</calc><out>280</out>\n"
            "S3: <calc>8 * 7 + 5</calc><out>61</out> <calc>8 * 5 + 7</calc><out>47</out>\n"
            "S5: <calc>(8 + 7) * 5</calc><out>75</out> <calc>(8 + 5) * 7</calc><out>91</out> <calc>(7 + 5) * 8</calc><out>96</out>\n"
            "<answer> (7 + 5) * 8 </answer>"
        ),
    ),
    GoldSeed(
        numbers=(19, 6, 7),
        target=91,
        solution="(19 - 6) * 7",
        skill="mul_parens",
        strategy="algo_s5_mul_parens_sub",
        completion=(
            "Sort [19, 7, 6], T=91.\n"
            "S1: <calc>19 + 7 + 6</calc><out>32</out>\n"
            "S3: <calc>19 * 7 - 6</calc><out>127</out> <calc>19 * 6 - 7</calc><out>107</out>\n"
            "S5: <calc>(19 - 7) * 6</calc><out>72</out> <calc>(19 - 6) * 7</calc><out>91</out>\n"
            "<answer> (19 - 6) * 7 </answer>"
        ),
    ),
    GoldSeed(
        numbers=(13, 15, 7),
        target=4,
        solution="(15 + 13) / 7",
        skill="div_parens",
        strategy="algo_s6_div_parens_sum",
        completion=(
            "Sort [15, 13, 7], T=4.\n"
            "S1: <calc>15 + 13 - 7</calc><out>21</out> <calc>15 + 7 - 13</calc><out>9</out> <calc>13 + 7 - 15</calc><out>5</out>\n"
            "S2: <calc>(15 * 7) / 13</calc><out>105/13</out> <calc>(13 * 7) / 15</calc><out>91/15</out>\n"
            "S6: <calc>(15 + 13) / 7</calc><out>4</out>\n"
            "<answer> (15 + 13) / 7 </answer>"
        ),
    ),
    GoldSeed(
        numbers=(22, 19, 15),
        target=5,
        solution="15 / (22 - 19)",
        skill="div_parens",
        strategy="algo_s6_full_prog_divisor_diff",
        completion=(
            "Sort [22, 19, 15], T=5.\n"
            "S1: <calc>22 + 19 - 15</calc><out>26</out> <calc>22 + 15 - 19</calc><out>18</out> <calc>19 + 15 - 22</calc><out>12</out>\n"
            "S2: <calc>(22 * 15) / 19</calc><out>330/19</out> <calc>(19 * 15) / 22</calc><out>285/22</out>\n"
            "S6: <calc>(22 + 19) / 15</calc><out>41/15</out> <calc>(22 - 19) / 15</calc><out>1/5</out> <calc>15 / (22 - 19)</calc><out>5</out>\n"
            "<answer> 15 / (22 - 19) </answer>"
        ),
    ),
)

# Exp18-v2: Upgraded 10 zero-leakage Algo-TIR trajectories with semantic stage headers
# (AddSub / MulDiv / MulAdd / DivAdd / ParMul / ParDiv) instead of numbered S1..S6,
# eliminating S7..S15 auto-increment drift while explicitly covering a-b-c, a*b*c, all (u*v)/w,
# complete DivAdd (u/v+w, u/v-w, w-u/v), and ParDiv ((u±v)/w & c/(a-b)).
ALGO_ENUM_V2_GOLD_SEEDS: tuple[GoldSeed, ...] = (
    GoldSeed(
        numbers=(7, 15, 4),
        target=18,
        solution="15 + 7 - 4",
        skill="addsub",
        strategy="algo_s1_addsub_1",
        completion=(
            "Sort [15, 7, 4], T=18.\n"
            "AddSub: <calc>15 + 7 + 4</calc><out>26</out> <calc>15 + 7 - 4</calc><out>18</out>\n"
            "<answer> 15 + 7 - 4 </answer>"
        ),
    ),
    GoldSeed(
        numbers=(5, 16, 9),
        target=12,
        solution="16 + 5 - 9",
        skill="addsub",
        strategy="algo_s1_addsub_2",
        completion=(
            "Sort [16, 9, 5], T=12.\n"
            "AddSub: <calc>16 + 9 + 5</calc><out>30</out> <calc>16 + 9 - 5</calc><out>20</out> <calc>16 - 9 - 5</calc><out>2</out> <calc>16 + 5 - 9</calc><out>12</out>\n"
            "<answer> 16 + 5 - 9 </answer>"
        ),
    ),
    GoldSeed(
        numbers=(1, 3, 13),
        target=39,
        solution="13 * 3 * 1",
        skill="mul_flat",
        strategy="algo_s2_identity_one",
        completion=(
            "Sort [13, 3, 1], T=39.\n"
            "AddSub: <calc>13 + 3 + 1</calc><out>17</out> <calc>13 + 3 - 1</calc><out>15</out> <calc>13 - 3 - 1</calc><out>9</out>\n"
            "MulDiv: <calc>13 * 3 * 1</calc><out>39</out>\n"
            "<answer> 13 * 3 * 1 </answer>"
        ),
    ),
    GoldSeed(
        numbers=(4, 8, 18),
        target=9,
        solution="(18 * 4) / 8",
        skill="div_flat",
        strategy="algo_s2_mul_div_frac",
        completion=(
            "Sort [18, 8, 4], T=9.\n"
            "AddSub: <calc>18 + 8 - 4</calc><out>22</out> <calc>18 + 4 - 8</calc><out>14</out> <calc>18 - 8 - 4</calc><out>6</out>\n"
            "MulDiv: <calc>(18 * 8) / 4</calc><out>36</out> <calc>(18 * 4) / 8</calc><out>9</out>\n"
            "<answer> (18 * 4) / 8 </answer>"
        ),
    ),
    GoldSeed(
        numbers=(6, 9, 11),
        target=43,
        solution="9 * 6 - 11",
        skill="mul_flat",
        strategy="algo_s3_mul_sub",
        completion=(
            "Sort [11, 9, 6], T=43.\n"
            "AddSub: <calc>11 + 9 + 6</calc><out>26</out> <calc>11 + 9 - 6</calc><out>14</out>\n"
            "MulDiv: <calc>(11 * 9) / 6</calc><out>33/2</out> <calc>(9 * 6) / 11</calc><out>54/11</out>\n"
            "MulAdd: <calc>11 * 9 - 6</calc><out>93</out> <calc>11 * 6 - 9</calc><out>57</out> <calc>9 * 6 - 11</calc><out>43</out>\n"
            "<answer> 9 * 6 - 11 </answer>"
        ),
    ),
    GoldSeed(
        numbers=(18, 3, 14),
        target=8,
        solution="14 - 18 / 3",
        skill="div_flat",
        strategy="algo_s4_div_sub",
        completion=(
            "Sort [18, 14, 3], T=8.\n"
            "AddSub: <calc>18 + 14 - 3</calc><out>29</out> <calc>18 + 3 - 14</calc><out>7</out> <calc>18 - 14 - 3</calc><out>1</out>\n"
            "MulDiv: <calc>(18 * 3) / 14</calc><out>27/7</out> <calc>(14 * 3) / 18</calc><out>7/3</out>\n"
            "DivAdd: <calc>18 / 3 + 14</calc><out>20</out> <calc>18 / 3 - 14</calc><out>-8</out> <calc>14 - 18 / 3</calc><out>8</out>\n"
            "<answer> 14 - 18 / 3 </answer>"
        ),
    ),
    GoldSeed(
        numbers=(5, 7, 8),
        target=96,
        solution="(7 + 5) * 8",
        skill="mul_parens",
        strategy="algo_s5_mul_parens_sum",
        completion=(
            "Sort [8, 7, 5], T=96.\n"
            "AddSub: <calc>8 + 7 + 5</calc><out>20</out>\n"
            "MulDiv: <calc>8 * 7 * 5</calc><out>280</out>\n"
            "MulAdd: <calc>8 * 7 + 5</calc><out>61</out> <calc>8 * 5 + 7</calc><out>47</out>\n"
            "ParMul: <calc>(8 + 7) * 5</calc><out>75</out> <calc>(8 + 5) * 7</calc><out>91</out> <calc>(7 + 5) * 8</calc><out>96</out>\n"
            "<answer> (7 + 5) * 8 </answer>"
        ),
    ),
    GoldSeed(
        numbers=(19, 6, 7),
        target=91,
        solution="(19 - 6) * 7",
        skill="mul_parens",
        strategy="algo_s5_mul_parens_sub",
        completion=(
            "Sort [19, 7, 6], T=91.\n"
            "AddSub: <calc>19 + 7 + 6</calc><out>32</out>\n"
            "MulAdd: <calc>19 * 7 - 6</calc><out>127</out> <calc>19 * 6 - 7</calc><out>107</out>\n"
            "ParMul: <calc>(19 - 7) * 6</calc><out>72</out> <calc>(19 - 6) * 7</calc><out>91</out>\n"
            "<answer> (19 - 6) * 7 </answer>"
        ),
    ),
    GoldSeed(
        numbers=(13, 15, 7),
        target=4,
        solution="(15 + 13) / 7",
        skill="div_parens",
        strategy="algo_s6_div_parens_sum",
        completion=(
            "Sort [15, 13, 7], T=4.\n"
            "AddSub: <calc>15 + 13 - 7</calc><out>21</out> <calc>15 + 7 - 13</calc><out>9</out> <calc>13 + 7 - 15</calc><out>5</out>\n"
            "MulDiv: <calc>(15 * 7) / 13</calc><out>105/13</out> <calc>(13 * 7) / 15</calc><out>91/15</out>\n"
            "DivAdd: <calc>15 / 7 + 13</calc><out>106/7</out> <calc>13 - 15 / 7</calc><out>76/7</out>\n"
            "ParDiv: <calc>(15 + 13) / 7</calc><out>4</out>\n"
            "<answer> (15 + 13) / 7 </answer>"
        ),
    ),
    GoldSeed(
        numbers=(22, 19, 15),
        target=5,
        solution="15 / (22 - 19)",
        skill="div_parens",
        strategy="algo_s6_full_prog_divisor_diff",
        completion=(
            "Sort [22, 19, 15], T=5.\n"
            "AddSub: <calc>22 + 19 - 15</calc><out>26</out> <calc>22 + 15 - 19</calc><out>18</out> <calc>19 + 15 - 22</calc><out>12</out>\n"
            "MulDiv: <calc>(22 * 15) / 19</calc><out>330/19</out> <calc>(19 * 15) / 22</calc><out>285/22</out>\n"
            "DivAdd: <calc>22 / 15 + 19</calc><out>307/15</out> <calc>19 - 22 / 15</calc><out>263/15</out>\n"
            "ParDiv: <calc>(22 + 19) / 15</calc><out>41/15</out> <calc>22 / (19 - 15)</calc><out>11/2</out> <calc>15 / (22 - 19)</calc><out>5</out>\n"
            "<answer> 15 / (22 - 19) </answer>"
        ),
    ),
)

# Exp18-v3: Keeps Exp18 v1's winning concise `S1..S6` 2-token stage headers (avoiding the -11.7pp
# CamelCase confusion of v2) while folding in the targeted S1 (`a-b-c`) and S4 (`u/v+w`, `u/v-w`,
# `w-u/v` across 3 seeds) completeness upgrades.
ALGO_ENUM_V3_GOLD_SEEDS: tuple[GoldSeed, ...] = (
    GoldSeed(
        numbers=(7, 15, 4),
        target=18,
        solution="15 + 7 - 4",
        skill="addsub",
        strategy="algo_s1_addsub_1",
        completion=(
            "Sort [15, 7, 4], T=18.\n"
            "S1: <calc>15 + 7 + 4</calc><out>26</out> <calc>15 + 7 - 4</calc><out>18</out>\n"
            "<answer> 15 + 7 - 4 </answer>"
        ),
    ),
    GoldSeed(
        numbers=(5, 16, 9),
        target=12,
        solution="16 + 5 - 9",
        skill="addsub",
        strategy="algo_s1_addsub_2",
        completion=(
            "Sort [16, 9, 5], T=12.\n"
            "S1: <calc>16 + 9 + 5</calc><out>30</out> <calc>16 + 9 - 5</calc><out>20</out> <calc>16 - 9 - 5</calc><out>2</out> <calc>16 + 5 - 9</calc><out>12</out>\n"
            "<answer> 16 + 5 - 9 </answer>"
        ),
    ),
    GoldSeed(
        numbers=(1, 3, 13),
        target=39,
        solution="13 * 3 * 1",
        skill="mul_flat",
        strategy="algo_s2_identity_one",
        completion=(
            "Sort [13, 3, 1], T=39.\n"
            "S1: <calc>13 + 3 + 1</calc><out>17</out> <calc>13 + 3 - 1</calc><out>15</out> <calc>13 - 3 - 1</calc><out>9</out>\n"
            "S2: <calc>13 * 3 * 1</calc><out>39</out>\n"
            "<answer> 13 * 3 * 1 </answer>"
        ),
    ),
    GoldSeed(
        numbers=(4, 8, 18),
        target=9,
        solution="(18 * 4) / 8",
        skill="div_flat",
        strategy="algo_s2_mul_div_frac",
        completion=(
            "Sort [18, 8, 4], T=9.\n"
            "S1: <calc>18 + 8 - 4</calc><out>22</out> <calc>18 + 4 - 8</calc><out>14</out> <calc>18 - 8 - 4</calc><out>6</out>\n"
            "S2: <calc>(18 * 8) / 4</calc><out>36</out> <calc>(18 * 4) / 8</calc><out>9</out>\n"
            "<answer> (18 * 4) / 8 </answer>"
        ),
    ),
    GoldSeed(
        numbers=(6, 9, 11),
        target=43,
        solution="9 * 6 - 11",
        skill="mul_flat",
        strategy="algo_s3_mul_sub",
        completion=(
            "Sort [11, 9, 6], T=43.\n"
            "S1: <calc>11 + 9 + 6</calc><out>26</out> <calc>11 + 9 - 6</calc><out>14</out>\n"
            "S2: <calc>(11 * 9) / 6</calc><out>33/2</out>\n"
            "S3: <calc>11 * 9 - 6</calc><out>93</out> <calc>11 * 6 - 9</calc><out>57</out> <calc>9 * 6 - 11</calc><out>43</out>\n"
            "<answer> 9 * 6 - 11 </answer>"
        ),
    ),
    GoldSeed(
        numbers=(18, 3, 14),
        target=8,
        solution="14 - 18 / 3",
        skill="div_flat",
        strategy="algo_s4_div_sub",
        completion=(
            "Sort [18, 14, 3], T=8.\n"
            "S1: <calc>18 + 14 - 3</calc><out>29</out> <calc>18 + 3 - 14</calc><out>7</out> <calc>18 - 14 - 3</calc><out>1</out>\n"
            "S2: <calc>(18 * 3) / 14</calc><out>27/7</out>\n"
            "S4: <calc>18 / 3 + 14</calc><out>20</out> <calc>18 / 3 - 14</calc><out>-8</out> <calc>14 - 18 / 3</calc><out>8</out>\n"
            "<answer> 14 - 18 / 3 </answer>"
        ),
    ),
    GoldSeed(
        numbers=(5, 7, 8),
        target=96,
        solution="(7 + 5) * 8",
        skill="mul_parens",
        strategy="algo_s5_mul_parens_sum",
        completion=(
            "Sort [8, 7, 5], T=96.\n"
            "S1: <calc>8 + 7 + 5</calc><out>20</out>\n"
            "S2: <calc>8 * 7 * 5</calc><out>280</out>\n"
            "S3: <calc>8 * 7 + 5</calc><out>61</out> <calc>8 * 5 + 7</calc><out>47</out>\n"
            "S5: <calc>(8 + 7) * 5</calc><out>75</out> <calc>(8 + 5) * 7</calc><out>91</out> <calc>(7 + 5) * 8</calc><out>96</out>\n"
            "<answer> (7 + 5) * 8 </answer>"
        ),
    ),
    GoldSeed(
        numbers=(19, 6, 7),
        target=91,
        solution="(19 - 6) * 7",
        skill="mul_parens",
        strategy="algo_s5_mul_parens_sub",
        completion=(
            "Sort [19, 7, 6], T=91.\n"
            "S1: <calc>19 + 7 + 6</calc><out>32</out>\n"
            "S3: <calc>19 * 7 - 6</calc><out>127</out> <calc>19 * 6 - 7</calc><out>107</out>\n"
            "S5: <calc>(19 - 7) * 6</calc><out>72</out> <calc>(19 - 6) * 7</calc><out>91</out>\n"
            "<answer> (19 - 6) * 7 </answer>"
        ),
    ),
    GoldSeed(
        numbers=(13, 15, 7),
        target=4,
        solution="(15 + 13) / 7",
        skill="div_parens",
        strategy="algo_s6_div_parens_sum",
        completion=(
            "Sort [15, 13, 7], T=4.\n"
            "S1: <calc>15 + 13 - 7</calc><out>21</out> <calc>15 + 7 - 13</calc><out>9</out> <calc>13 + 7 - 15</calc><out>5</out>\n"
            "S2: <calc>(15 * 7) / 13</calc><out>105/13</out> <calc>(13 * 7) / 15</calc><out>91/15</out>\n"
            "S4: <calc>15 / 7 + 13</calc><out>106/7</out> <calc>13 - 15 / 7</calc><out>76/7</out>\n"
            "S6: <calc>(15 + 13) / 7</calc><out>4</out>\n"
            "<answer> (15 + 13) / 7 </answer>"
        ),
    ),
    GoldSeed(
        numbers=(22, 19, 15),
        target=5,
        solution="15 / (22 - 19)",
        skill="div_parens",
        strategy="algo_s6_full_prog_divisor_diff",
        completion=(
            "Sort [22, 19, 15], T=5.\n"
            "S1: <calc>22 + 19 - 15</calc><out>26</out> <calc>22 + 15 - 19</calc><out>18</out> <calc>19 + 15 - 22</calc><out>12</out>\n"
            "S2: <calc>(22 * 15) / 19</calc><out>330/19</out> <calc>(19 * 15) / 22</calc><out>285/22</out>\n"
            "S4: <calc>22 / 15 + 19</calc><out>307/15</out> <calc>19 - 22 / 15</calc><out>263/15</out>\n"
            "S6: <calc>(22 + 19) / 15</calc><out>41/15</out> <calc>22 / (19 - 15)</calc><out>11/2</out> <calc>15 / (22 - 19)</calc><out>5</out>\n"
            "<answer> 15 / (22 - 19) </answer>"
        ),
    ),
)

GOLD_SEED_SETS: dict[str, tuple[GoldSeed, ...]] = {
    "human": HUMAN_GOLD_SEEDS,
    "algo_enum": ALGO_ENUM_GOLD_SEEDS,
    "algo_enum_v2": ALGO_ENUM_V2_GOLD_SEEDS,
    "algo_enum_v3": ALGO_ENUM_V3_GOLD_SEEDS,
}


def get_gold_seeds(seed_set: str = "human") -> tuple[GoldSeed, ...]:
    """Return the selected 10-seed gold trajectory bank."""
    if seed_set not in GOLD_SEED_SETS:
        raise ValueError(f"Unknown gold_seed_set={seed_set!r}; expected one of {list(GOLD_SEED_SETS)}")
    return GOLD_SEED_SETS[seed_set]


def verify_gold_seeds_no_leakage(
    exclude_sigs: set[tuple[tuple[int, ...], int]],
    seed_set: str = "human",
) -> None:
    """Assert zero overlap between the 10 gold seeds and held-out eval/val sets."""
    for seed in get_gold_seeds(seed_set):
        sig = (tuple(sorted(seed.numbers)), seed.target)
        assert sig not in exclude_sigs, f"GoldSeed leakage detected ({seed_set}): {sig}"
        prob = seed.to_problem()
        assert compute_reward(seed.completion, prob) > 0.99, f"GoldSeed invalid reward ({seed_set}): {sig}"
        assert has_strict_single_answer_format(seed.completion), f"GoldSeed bad format ({seed_set}): {sig}"


def select_exemplars_for_problem(
    problem: CountdownProblem,
    k: int = 3,
    rng: random.Random | None = None,
    seed_set: str = "human",
) -> list[GoldSeed]:
    """Pick k exemplars prioritizing matching skill + blind-spot coverage (e.g. contains 1)."""
    rng = rng or random.Random(0)
    seeds = get_gold_seeds(seed_set)
    skill = classify_problem_skill(problem)
    chosen: list[GoldSeed] = []
    if 1 in problem.numbers:
        one_seeds = [s for s in seeds if s.strategy in ("identity_mul_one", "algo_s2_identity_one")]
        chosen.extend(one_seeds[:1])
    same_skill = [s for s in seeds if s.skill == skill and s not in chosen]
    rng.shuffle(same_skill)
    chosen.extend(same_skill[: max(1, k - len(chosen) - 1)])
    others = [s for s in seeds if s not in chosen]
    rng.shuffle(others)
    for s in others:
        if len(chosen) >= k:
            break
        chosen.append(s)
    return chosen[:k]


def build_icl_hint_prompt_ids(
    problems: list[CountdownProblem],
    tokenizer: Any,
    exemplars_per_prompt: int = 3,
    rng: random.Random | None = None,
    seed_set: str = "human",
) -> list[list[int]]:
    """Build chat-templated Few-Shot ICL prompts using 2-3 exemplars from the selected 10-seed bank."""
    rng = rng or random.Random(0)
    out: list[list[int]] = []
    for prob in problems:
        exemplars = select_exemplars_for_problem(prob, k=exemplars_per_prompt, rng=rng, seed_set=seed_set)
        target_msgs = format_messages(prob, calc_tool=True)
        msgs: list[dict[str, str]] = [target_msgs[0]]  # system prompt
        for ex in exemplars:
            ex_msgs = format_messages(ex.to_problem(), calc_tool=True)
            msgs.append(ex_msgs[1])  # user
            msgs.append({"role": "assistant", "content": ex.completion})
        msgs.append(target_msgs[1])  # target user prompt
        try:
            ids = tokenizer.apply_chat_template(
                msgs,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=False,
                enable_thinking=False,
            )
        except TypeError:
            ids = tokenizer.apply_chat_template(
                msgs,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=False,
            )
        out.append(list(ids))
    return out


def tokenize_completion_with_out_mask(
    prompt_ids: list[int],
    completion: str,
    tokenizer: Any,
) -> tuple[list[int], list[bool]]:
    """Tokenize a TIR completion while setting loss_mask=False on all `<out>...</out>` spans."""
    eos_id = tokenizer.eos_token_id
    parts = re.split(r"(<out>.*?</out>)", completion, flags=re.DOTALL)
    comp_ids: list[int] = []
    comp_mask: list[bool] = []
    for part in parts:
        if not part:
            continue
        is_env = part.startswith("<out>") and part.endswith("</out>")
        toks = tokenizer.encode(part, add_special_tokens=False)
        comp_ids.extend(toks)
        comp_mask.extend([not is_env] * len(toks))
    if eos_id is not None and (not comp_ids or comp_ids[-1] != eos_id):
        comp_ids.append(int(eos_id))
        comp_mask.append(True)
    return list(prompt_ids) + comp_ids, [False] * len(prompt_ids) + comp_mask


def build_gold_seed_sft_records(
    tokenizer: Any,
    seed_set: str = "human",
) -> list[tuple[list[int], list[bool]]]:
    """Convert the 10 gold seeds into masked `(full_ids, loss_mask)` training records."""
    seeds = get_gold_seeds(seed_set)
    probs = [s.to_problem() for s in seeds]
    p_ids_list = build_prompt_ids_list(probs, tokenizer, calc_tool=True)
    return [
        tokenize_completion_with_out_mask(p_ids, seed.completion, tokenizer)
        for p_ids, seed in zip(p_ids_list, seeds)
    ]


def build_verifier_feedback(completion: str, problem: CountdownProblem) -> str:
    """Build cheap, zero-leakage environment verification feedback for a failed attempt."""
    expr = extract_answer(completion)
    if not expr:
        return (
            "Verification failed: no valid <answer>...</answer> equation was found. "
            f"Please use each number in {problem.numbers} exactly once to make {problem.target}."
        )
    used = [int(x) for x in re.findall(r"\d+", expr)]
    if sorted(used) != sorted(problem.numbers):
        return (
            f"Verification failed: your equation `{expr}` used {used}, which does not match "
            f"each number in {problem.numbers} exactly once. Try a different equation."
        )
    val_str = evaluate_calc_expr(expr)
    if val_str == "err":
        return (
            f"Verification failed: your equation `{expr}` could not be evaluated (e.g., division by zero or syntax error). "
            "Try a different valid equation."
        )
    return (
        f"Verification failed: your equation `{expr}` evaluates to {val_str}, not {problem.target}. "
        "Try a different decomposition or operation order."
    )


def _extract_think_inner(text: str) -> str:
    m = re.search(r"<think>(.*?)</think>", text, flags=re.DOTALL)
    if m:
        return m.group(1).strip()
    return re.sub(r"<answer>.*?</answer>", "", text, flags=re.DOTALL).strip()


def stitch_multiturn_self_correct(
    prev_completion: str,
    feedback: str,
    final_completion: str,
) -> str:
    """Mode B: stitch Turn-1 attempt + concise verifier check + Turn-2 pivot into one single-turn trajectory."""
    prev_expr = extract_answer(prev_completion)
    prev_think = _extract_think_inner(prev_completion)
    if len(prev_think) > 220:
        prev_think = prev_think[:220].rstrip() + "..."
    final_think = _extract_think_inner(final_completion)
    final_ans = extract_answer(final_completion) or ""
    short_fb = feedback.replace("Verification failed: ", "Check: ")
    prev_line = f"Initial attempt `{prev_expr}` -> {short_fb}" if prev_expr else f"{prev_think}\n{short_fb}"
    return (
        f"{prev_line}\n"
        "Pivot to a different strategy:\n"
        f"{final_think}\n"
        f"<answer> {final_ans} </answer>"
    )


def build_multiturn_retry_prompt_ids(
    problems: list[CountdownProblem],
    prev_completions: list[str],
    feedbacks: list[str],
    tokenizer: Any,
    exemplars_per_prompt: int = 3,
    rng: random.Random | None = None,
    seed_set: str = "human",
) -> list[list[int]]:
    """Build Turn-2/3 chat prompts: 3-shot exemplars + target user + Turn-1 assistant + verifier feedback."""
    rng = rng or random.Random(0)
    out: list[list[int]] = []
    for prob, prev_comp, fb in zip(problems, prev_completions, feedbacks):
        exemplars = select_exemplars_for_problem(prob, k=exemplars_per_prompt, rng=rng, seed_set=seed_set)
        target_msgs = format_messages(prob, calc_tool=True)
        msgs: list[dict[str, str]] = [target_msgs[0]]
        for ex in exemplars:
            ex_msgs = format_messages(ex.to_problem(), calc_tool=True)
            msgs.append(ex_msgs[1])
            msgs.append({"role": "assistant", "content": ex.completion})
        msgs.append(target_msgs[1])
        msgs.append({"role": "assistant", "content": prev_comp[:600]})
        msgs.append({"role": "user", "content": fb})
        try:
            ids = tokenizer.apply_chat_template(
                msgs,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=False,
                enable_thinking=False,
            )
        except TypeError:
            ids = tokenizer.apply_chat_template(
                msgs,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=False,
            )
        out.append(list(ids))
    return out


def run_icl_bootstrap_and_light_sft(
    trainer: Any,
    llm: Any,
    vllm_dtype: torch.dtype,
    tokenizer: Any,
    train_problems: list[CountdownProblem],
    exclude_sigs: set[tuple[tuple[int, ...], int]],
    device: torch.device,
    load_weights_fn: Any,
    vllm_generate_calc_fn: Any,
    bootstrap_prompts: int = 256,
    bootstrap_group: int = 8,
    bootstrap_max_calls: int = 6,
    bootstrap_max_tool_calls: int = 12,
    sft_steps: int = 20,
    sft_batch_size: int = 8,
    sft_micro_batch_size: int = 4,
    sft_lr: float = 1.5e-5,
    max_new_tokens: int = 512,
    max_grad_norm: float = 1.0,
    seed: int = 0,
    log_prefix: str = "Exp16",
    label: str = "",
    mt_turns: int = 1,
    distill_mode: str = "final_turn",
    seed_set: str = "human",
    calc_invalid_feedback: bool = False,
) -> tuple[list[tuple[list[int], list[bool]]], dict[str, Any]]:
    """Stage 0 (1-Turn or Multi-Turn Verifier-Feedback ICL Bootstrapping) + Stage 1 (Light Cold-Start SFT).

    `distill_mode`:
      - `"final_turn"` (Mode A): distill the clean final solving turn under the naked single-turn prompt.
      - `"stitch_self_correct"` (Mode B): when solved on Turn >= 2, stitch Turn-1 attempt + verifier check
        + Turn-2 pivot into one single-turn `<think>...</think><answer>...</answer>` trajectory.
    """
    verify_gold_seeds_no_leakage(exclude_sigs, seed_set=seed_set)
    rng = random.Random(seed + 1600)
    gold_records = build_gold_seed_sft_records(tokenizer, seed_set=seed_set)

    # Stage 0: ICL Self-Bootstrapping on strictly-disjoint training problems (untouched base weights)
    load_weights_fn(llm, [(k, v.detach().to(vllm_dtype)) for k, v in trainer.state_dict().items()])
    cand_probs = list(train_problems)
    rng.shuffle(cand_probs)
    cand_probs = cand_probs[: min(bootstrap_prompts, len(cand_probs))]

    naked_all = build_prompt_ids_list(cand_probs, tokenizer, calc_tool=True)
    naked_prompt_ids_map: dict[int, list[int]] = {idx: p_ids for idx, p_ids in enumerate(naked_all)}

    grouped_probs = [p for p in cand_probs for _ in range(bootstrap_group)]
    icl_prompt_ids = build_icl_hint_prompt_ids(
        grouped_probs, tokenizer, exemplars_per_prompt=3, rng=rng, seed_set=seed_set
    )
    tok_seqs, _lp_seqs, mask_seqs, texts = vllm_generate_calc_fn(
        llm=llm,
        prompt_id_lists=icl_prompt_ids,
        tokenizer=tokenizer,
        max_new_tokens=max_new_tokens,
        temperature=0.8,
        seed=seed + 7777,
        stop_strings=("</answer>",),
        logprobs_k=1,
        max_tool_calls=max(int(bootstrap_max_tool_calls), int(bootstrap_max_calls)),
        problems=grouped_probs,
        calc_feedback=True,
        calc_invalid_feedback=calc_invalid_feedback,
    )

    bootstrapped_records: list[tuple[list[int], list[bool]]] = []
    bootstrapped_calls: list[int] = []
    solved_turn1 = 0
    solved_mt = 0
    unsolved_indices: list[int] = []
    unsolved_prev_texts: list[str] = []

    for p_idx, prob in enumerate(cand_probs):
        best_choice: tuple[int, list[int], list[bool]] | None = None
        best_fail_text = ""
        for g in range(bootstrap_group):
            flat = p_idx * bootstrap_group + g
            txt = texts[flat]
            if compute_reward(txt, prob) <= 0.5:
                if not best_fail_text or (extract_answer(txt) and not extract_answer(best_fail_text)):
                    best_fail_text = txt
                continue
            if not has_strict_single_answer_format(txt) or count_unpaired_out_tags(txt) > 0:
                continue
            if (
                txt.count("(dup)</out>") > 0
                or txt.count("invalid numbers") > 0
                or count_unpaired_out_tags(txt) > 0
                or re.search(r"\bS(?:[7-9]|1\d):", txt)
            ):
                continue
            n_calc = len(re.findall(r"<calc>", txt))
            if n_calc > bootstrap_max_calls:
                continue
            if best_choice is None or n_calc < best_choice[0]:
                best_choice = (n_calc, tok_seqs[flat], mask_seqs[flat])
        if best_choice is not None:
            solved_turn1 += 1
            n_calc, t_seq, m_seq = best_choice
            p_ids = naked_prompt_ids_map[p_idx]
            bootstrapped_records.append((list(p_ids) + list(t_seq), [False] * len(p_ids) + list(m_seq)))
            bootstrapped_calls.append(n_calc)
        else:
            unsolved_indices.append(p_idx)
            unsolved_prev_texts.append(best_fail_text)

    # Optional Multi-Turn Verifier-Feedback Bootstrapping (Turn 2..mt_turns) for Turn-1 failures
    for turn in range(2, max(1, int(mt_turns)) + 1):
        if not unsolved_indices:
            break
        mt_probs = [cand_probs[i] for i in unsolved_indices]
        mt_fbs = [build_verifier_feedback(prev_t, prob) for prev_t, prob in zip(unsolved_prev_texts, mt_probs)]
        mt_group = max(4, bootstrap_group // 2)
        g_probs = [p for p in mt_probs for _ in range(mt_group)]
        g_prevs = [t for t in unsolved_prev_texts for _ in range(mt_group)]
        g_fbs = [fb for fb in mt_fbs for _ in range(mt_group)]
        mt_prompt_ids = build_multiturn_retry_prompt_ids(
            g_probs, g_prevs, g_fbs, tokenizer, exemplars_per_prompt=3, rng=rng, seed_set=seed_set
        )
        m_tok_seqs, _m_lp, m_mask_seqs, m_texts = vllm_generate_calc_fn(
            llm=llm,
            prompt_id_lists=mt_prompt_ids,
            tokenizer=tokenizer,
            max_new_tokens=max_new_tokens,
            temperature=0.85,
            seed=seed + 7777 + turn * 333,
            stop_strings=("</answer>",),
            logprobs_k=1,
            max_tool_calls=max(int(bootstrap_max_tool_calls), int(bootstrap_max_calls)),
            problems=g_probs,
            calc_feedback=True,
            calc_invalid_feedback=calc_invalid_feedback,
        )
        next_unsolved_idx: list[int] = []
        next_unsolved_prev: list[str] = []
        for local_i, orig_p_idx in enumerate(unsolved_indices):
            prob = cand_probs[orig_p_idx]
            best_mt: tuple[int, str, list[int], list[bool]] | None = None
            best_fail = unsolved_prev_texts[local_i]
            for g in range(mt_group):
                flat = local_i * mt_group + g
                txt = m_texts[flat]
                if compute_reward(txt, prob) <= 0.5:
                    if extract_answer(txt):
                        best_fail = txt
                    continue
                if not has_strict_single_answer_format(txt):
                    continue
                if txt.count("(dup)</out>") > 0 or txt.count("invalid numbers") > 0:
                    continue
                n_calc = len(re.findall(r"<calc>", txt))
                if n_calc > bootstrap_max_calls:
                    continue
                if best_mt is None or n_calc < best_mt[0]:
                    best_mt = (n_calc, txt, m_tok_seqs[flat], m_mask_seqs[flat])
            if best_mt is not None:
                solved_mt += 1
                n_calc, win_txt, t_seq, m_seq = best_mt
                p_ids = naked_prompt_ids_map[orig_p_idx]
                if distill_mode == "stitch_self_correct":
                    stitched = stitch_multiturn_self_correct(
                        unsolved_prev_texts[local_i], mt_fbs[local_i], win_txt
                    )
                    rec = tokenize_completion_with_out_mask(p_ids, stitched, tokenizer)
                else:
                    rec = (list(p_ids) + list(t_seq), [False] * len(p_ids) + list(m_seq))
                bootstrapped_records.append(rec)
                bootstrapped_calls.append(n_calc)
            else:
                next_unsolved_idx.append(orig_p_idx)
                next_unsolved_prev.append(best_fail)
        unsolved_indices = next_unsolved_idx
        unsolved_prev_texts = next_unsolved_prev

    solved_problems = solved_turn1 + solved_mt
    avg_b_calls = (sum(bootstrapped_calls) / len(bootstrapped_calls)) if bootstrapped_calls else 0.0
    print(
        f"[{log_prefix} {label:<24}] Stage-0 ICL Bootstrap (seed_set={seed_set}, turns={mt_turns}, mode={distill_mode}): "
        f"{solved_problems}/{len(cand_probs)} ({solved_problems * 100.0 / max(1, len(cand_probs)):.1f}%) "
        f"[T1={solved_turn1}, MT=+{solved_mt}] concise solutions (<= {bootstrap_max_calls} calls, 0 dup, avg_calc={avg_b_calls:.2f})",
        flush=True,
    )

    # Stage 1: Light Cold-Start SFT on (bootstrapped + 3x upsampled 10 gold seeds)
    sft_pool = list(bootstrapped_records) + gold_records * 3
    rng.shuffle(sft_pool)

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    opt = torch.optim.AdamW(trainer.parameters(), lr=sft_lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lr_lambda=lambda s: 0.20 + 0.80 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, s / max(1, sft_steps)))),
    )
    mb_sz = max(1, min(int(sft_micro_batch_size), int(sft_batch_size)))
    trainer.train()
    last_loss = 0.0

    for s_step in range(sft_steps):
        batch = [sft_pool[(s_step * sft_batch_size + j) % len(sft_pool)] for j in range(sft_batch_size)]
        total_sup = max(1, sum(sum(1 for m in mask if m) for _, mask in batch))
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for mb_start in range(0, len(batch), mb_sz):
            mb = batch[mb_start : mb_start + mb_sz]
            cur_bs = len(mb)
            max_len = max(len(ids) for ids, _ in mb)
            input_ids = torch.full((cur_bs, max_len), pad_id, dtype=torch.long, device=device)
            attn_mask = torch.zeros((cur_bs, max_len), dtype=torch.long, device=device)
            labels = torch.full((cur_bs, max_len), -100, dtype=torch.long, device=device)
            mb_sup = 0
            for i, (ids, msk) in enumerate(mb):
                L = len(ids)
                input_ids[i, :L] = torch.tensor(ids, dtype=torch.long, device=device)
                attn_mask[i, :L] = 1
                lbl_row = [tok if keep else -100 for tok, keep in zip(ids, msk)]
                labels[i, :L] = torch.tensor(lbl_row, dtype=torch.long, device=device)
                mb_sup += sum(1 for keep in msk if keep)
            mb_sup = max(1, mb_sup)
            pos_ids = (attn_mask.cumsum(dim=-1) - 1).clamp_min(0)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = trainer(
                    input_ids=input_ids,
                    attention_mask=attn_mask,
                    position_ids=pos_ids,
                    labels=labels,
                    use_cache=False,
                )
            w = float(mb_sup) / float(total_sup)
            (out.loss * w).backward()
            step_loss += float(out.loss.item()) * w
            del out, input_ids, attn_mask, labels, pos_ids
        torch.nn.utils.clip_grad_norm_(trainer.parameters(), max_norm=max_grad_norm)
        opt.step()
        sched.step()
        last_loss = step_loss

    del opt, sched
    gc.collect()
    torch.cuda.empty_cache()
    print(
        f"[{log_prefix} {label:<24}] Stage-1 Light SFT ({sft_steps} steps, bs={sft_batch_size}, "
        f"lr={sft_lr}, pool={len(sft_pool)}) done | last_loss={last_loss:.4f}",
        flush=True,
    )
    anchor_records = list(gold_records) + bootstrapped_records[:64]
    stats = {
        "bootstrap_candidates": len(cand_probs),
        "bootstrap_solved": solved_problems,
        "bootstrap_avg_calc": avg_b_calls,
        "light_sft_steps": sft_steps,
        "light_sft_last_loss": last_loss,
    }
    return anchor_records, stats


def hint_explore_failed_problems(
    llm: Any,
    failed_problems: list[CountdownProblem],
    tokenizer: Any,
    vllm_generate_calc_fn: Any,
    hint_group_size: int = 8,
    max_new_tokens: int = 1024,
    max_tool_calls: int = 16,
    seed: int = 0,
    mt_turns: int = 1,
    distill_mode: str = "final_turn",
    seed_set: str = "human",
    calc_invalid_feedback: bool = False,
) -> list[tuple[list[int], list[bool]]]:
    """Stage 2 (Context-Distilled Hint-RL): retry all-fail prompts with 3-shot hints
    (and optional Turn-2 verifier feedback), then strip hints for naked-prompt distillation."""
    if not failed_problems:
        return []
    rng = random.Random(seed)
    grouped_probs = [p for p in failed_problems for _ in range(hint_group_size)]
    hint_prompt_ids = build_icl_hint_prompt_ids(
        grouped_probs, tokenizer, exemplars_per_prompt=3, rng=rng, seed_set=seed_set
    )
    tok_seqs, _lp_seqs, mask_seqs, texts = vllm_generate_calc_fn(
        llm=llm,
        prompt_id_lists=hint_prompt_ids,
        tokenizer=tokenizer,
        max_new_tokens=max_new_tokens,
        temperature=0.85,
        seed=seed,
        stop_strings=("</answer>",),
        logprobs_k=1,
        max_tool_calls=max_tool_calls,
        problems=grouped_probs,
        calc_feedback=True,
        calc_invalid_feedback=calc_invalid_feedback,
    )
    naked_prompts = build_prompt_ids_list(failed_problems, tokenizer, calc_tool=True)
    discovered: list[tuple[list[int], list[bool]]] = []
    still_failed: list[tuple[int, str]] = []
    for p_idx, prob in enumerate(failed_problems):
        best_choice: tuple[int, list[int], list[bool]] | None = None
        best_fail_txt = ""
        for g in range(hint_group_size):
            flat = p_idx * hint_group_size + g
            txt = texts[flat]
            if compute_reward(txt, prob) <= 0.5:
                if not best_fail_txt or (extract_answer(txt) and not extract_answer(best_fail_txt)):
                    best_fail_txt = txt
                continue
            if not has_strict_single_answer_format(txt) or count_unpaired_out_tags(txt) > 0:
                continue
            n_calc = len(re.findall(r"<calc>", txt))
            if best_choice is None or n_calc < best_choice[0]:
                best_choice = (n_calc, tok_seqs[flat], mask_seqs[flat])
        if best_choice is not None:
            _, t_seq, m_seq = best_choice
            p_ids = naked_prompts[p_idx]
            discovered.append((list(p_ids) + list(t_seq), [False] * len(p_ids) + list(m_seq)))
        else:
            still_failed.append((p_idx, best_fail_txt))

    if mt_turns >= 2 and still_failed:
        mt_probs = [failed_problems[i] for i, _ in still_failed]
        mt_prevs = [t for _, t in still_failed]
        mt_fbs = [build_verifier_feedback(t, p) for t, p in zip(mt_prevs, mt_probs)]
        mt_g = max(4, hint_group_size // 2)
        g_probs = [p for p in mt_probs for _ in range(mt_g)]
        g_prevs = [t for t in mt_prevs for _ in range(mt_g)]
        g_fbs = [fb for fb in mt_fbs for _ in range(mt_g)]
        mt_pids = build_multiturn_retry_prompt_ids(
            g_probs, g_prevs, g_fbs, tokenizer, exemplars_per_prompt=3, rng=rng, seed_set=seed_set
        )
        m_toks, _m_lp, m_masks, m_texts = vllm_generate_calc_fn(
            llm=llm,
            prompt_id_lists=mt_pids,
            tokenizer=tokenizer,
            max_new_tokens=max_new_tokens,
            temperature=0.85,
            seed=seed + 444,
            stop_strings=("</answer>",),
            logprobs_k=1,
            max_tool_calls=max_tool_calls,
            problems=g_probs,
            calc_feedback=True,
            calc_invalid_feedback=calc_invalid_feedback,
        )
        for loc_i, (orig_i, prev_t) in enumerate(still_failed):
            prob = failed_problems[orig_i]
            best_mt: tuple[int, str, list[int], list[bool]] | None = None
            for g in range(mt_g):
                flat = loc_i * mt_g + g
                txt = m_texts[flat]
                if compute_reward(txt, prob) <= 0.5 or not has_strict_single_answer_format(txt) or count_unpaired_out_tags(txt) > 0:
                    continue
                n_calc = len(re.findall(r"<calc>", txt))
                if best_mt is None or n_calc < best_mt[0]:
                    best_mt = (n_calc, txt, m_toks[flat], m_masks[flat])
            if best_mt is not None:
                _, win_txt, t_seq, m_seq = best_mt
                p_ids = naked_prompts[orig_i]
                if distill_mode == "stitch_self_correct":
                    stitched = stitch_multiturn_self_correct(prev_t, mt_fbs[loc_i], win_txt)
                    discovered.append(tokenize_completion_with_out_mask(p_ids, stitched, tokenizer))
                else:
                    discovered.append((list(p_ids) + list(t_seq), [False] * len(p_ids) + list(m_seq)))
    return discovered


def compute_anchor_nll_loss(
    trainer: Any,
    records: list[tuple[list[int], list[bool]]],
    pad_id: int,
    device: torch.device,
) -> Tensor:
    """Compute masked NLL loss over a mini-batch of `(full_ids, loss_mask)` anchor/hint records."""
    cur_bs = len(records)
    max_len = max(len(ids) for ids, _ in records)
    input_ids = torch.full((cur_bs, max_len), pad_id, dtype=torch.long, device=device)
    attn_mask = torch.zeros((cur_bs, max_len), dtype=torch.long, device=device)
    labels = torch.full((cur_bs, max_len), -100, dtype=torch.long, device=device)
    for i, (ids, msk) in enumerate(records):
        L = len(ids)
        input_ids[i, :L] = torch.tensor(ids, dtype=torch.long, device=device)
        attn_mask[i, :L] = 1
        lbl_row = [tok if keep else -100 for tok, keep in zip(ids, msk)]
        labels[i, :L] = torch.tensor(lbl_row, dtype=torch.long, device=device)
    pos_ids = (attn_mask.cumsum(dim=-1) - 1).clamp_min(0)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        out = trainer(
            input_ids=input_ids,
            attention_mask=attn_mask,
            position_ids=pos_ids,
            labels=labels,
            use_cache=False,
        )
    return out.loss.float()
