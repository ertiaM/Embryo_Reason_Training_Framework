#!/usr/bin/env python3
"""
verl 自定义 reward —— AI4Health FET 妊娠结局二分类（GRPO 阶段）。

评分方案（三档）：
  · 格式正确 + 回答正确  → +1.0
  · 格式正确 + 回答错误  → -1.0
  · 格式不正确           → -1.5   （最重罚：格式错比答错更严重，且不再看对错）

「格式正确」需同时满足：
  1. 恰好一个 </think>；
     推理内容是否允许为空由 REWARD_ALLOW_EMPTY_THINK 控制（默认关闭，见下）；
  2. </think> 之后恰好一个 <answer>...</answer> 块（全文也只能有这一个 answer 块）；
  3. <answer> 内容严格为 "阳性" 或 "阴性"。

注意：**不检查开头的 <think>**。Qwen3-VL-Thinking 的 chat template 已把 <think> 作为
prompt 结尾喂给模型，模型续写的 solution_str 里天然不含 <think>（实测 307/307 皆如此），
因此只校验闭合标签 </think> 与 <answer> 块。

即模型输出形如（<think> 由 template 提供，不在 solution_str 中）：
    ……推理……
    </think>
    <answer>阳性</answer>

── 空 think（v4/v5 无 CoT 训练）──────────────────────────────────────────────
v4/v5 数据集训练目标就是空 <think></think>（不蒸馏推理轨迹，见 build_dataset_v45.py），
用这份 reward 对它们做 GRPO 时，若仍按 v3 的规则把「推理为空」判成格式错，
compute_score 会对所有 rollout 一律返回 SCORE_BAD_FORMAT，reward 没有区分度，
GRPO 训不动（eval_fet_staged.py 对已训完的 v4/v5 sft-all 模型跑评估就复现了这个问题：
format_ok_rate=0.0、reward_mean 死锁在 -1.5，但 answer 本身是能正常解析对错的）。

开关   REWARD_ALLOW_EMPTY_THINK=1   允许 </think> 前推理为空（v4/v5 用这个）
       默认（不设或为 0）           推理必须非空，与 v3 原行为一致，不影响旧脚本

verl 调用签名：compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs)

── 打分日志 ──────────────────────────────────────────────────────────────────
每次调用都会把「模型输出 + ground truth + 判定结果 + 分数」以 JSON Lines 追加落盘。

  开关   REWARD_LOG=0            关闭（默认开启）
  目录   REWARD_LOG_DIR=<路径>   默认 <本文件所在目录>/logs/reward
  截断   REWARD_LOG_MAX_CHARS=N  单条 solution 最多记 N 字符，0 表示不截断（默认 4000）

reward 是多进程并发调用的（reward.num_workers），因此按进程分文件写
    <REWARD_LOG_DIR>/reward_<YYYYmmdd>_<pid>.jsonl
避免多进程追加长文本互相撕碎。事后合并看全量：
    cat <REWARD_LOG_DIR>/reward_*.jsonl | python3 -m json.tool --json-lines

日志失败一律吞掉，绝不影响训练。
"""
import json
import os
import re
import threading
import time

_END_THINK = "</think>"
_ANSWER = re.compile(r'<answer>(.*?)</answer>', re.DOTALL)

SCORE_CORRECT = 1.0     # 格式正确 + 答对
SCORE_WRONG = -1.0      # 格式正确 + 答错
SCORE_BAD_FORMAT = -1.5 # 格式错误（含缺标签 / 多标签 / 非法答案，及 v3 模式下的空 think）

_ALLOW_EMPTY_THINK = os.environ.get("REWARD_ALLOW_EMPTY_THINK", "0") not in ("0", "false", "False", "")


# ── 打分日志 ────────────────────────────────────────────────────────────────
_LOG_ENABLED = os.environ.get("REWARD_LOG", "1") not in ("0", "false", "False", "")
# Default to ./logs/reward under the working directory, not inside the installed
# package tree, so training runs never write into site-packages.
_LOG_DIR = os.environ.get("REWARD_LOG_DIR", os.path.join(os.getcwd(), "logs", "reward"))
try:
    _LOG_MAX_CHARS = int(os.environ.get("REWARD_LOG_MAX_CHARS", "4000"))
except ValueError:
    _LOG_MAX_CHARS = 4000

_log_lock = threading.Lock()
_log_fh = None          # 惰性打开，且只在本进程内复用
_log_pid = None         # 记录打开时的 pid，fork 后自动重开


def _clip(s):
    """按 REWARD_LOG_MAX_CHARS 截断，并标注被截掉多少。"""
    if s is None:
        return None
    s = str(s)
    if _LOG_MAX_CHARS and len(s) > _LOG_MAX_CHARS:
        return s[:_LOG_MAX_CHARS] + f"...<truncated {len(s) - _LOG_MAX_CHARS} chars>"
    return s


def _get_fh():
    """返回本进程的日志句柄；失败返回 None（调用方负责静默）。"""
    global _log_fh, _log_pid
    pid = os.getpid()
    if _log_fh is not None and _log_pid == pid:
        return _log_fh
    os.makedirs(_LOG_DIR, exist_ok=True)
    path = os.path.join(_LOG_DIR, f"reward_{time.strftime('%Y%m%d')}_{pid}.jsonl")
    _log_fh = open(path, "a", encoding="utf-8", buffering=1)  # 行缓冲，边跑边能 tail
    _log_pid = pid
    return _log_fh


def _log(record):
    if not _LOG_ENABLED:
        return
    try:
        line = json.dumps(record, ensure_ascii=False, default=str)
        with _log_lock:
            fh = _get_fh()
            fh.write(line + "\n")
    except Exception:
        pass  # 日志绝不拖累训练


def _norm(s):
    """把任意含 阳/阴 的字符串归一为 '阳性'/'阴性'，否则 None。"""
    if s is None:
        return None
    if "阳" in s:
        return "阳性"
    if "阴" in s:
        return "阴性"
    return None


def check_format(text):
    """返回 (format_ok: bool, label: str|None, reason: str)。

    label 仅在 format_ok 时有意义（'阳性'/'阴性'）；reason 用于日志排查。
    """
    if not text:
        return False, None, "empty_output"

    # 1) </think>：恰好一个；其前的推理内容是否可为空由 REWARD_ALLOW_EMPTY_THINK 控制
    #    （不校验 <think>，见模块 docstring）
    n_end_think = text.count(_END_THINK)
    if n_end_think != 1:
        return False, None, f"end_think_count={n_end_think}"
    end_think = text.find(_END_THINK)
    if not _ALLOW_EMPTY_THINK and not text[:end_think].strip():
        return False, None, "empty_think"

    # 2) answer 块：全文恰好一个，且位于 </think> 之后
    answers = _ANSWER.findall(text)
    if len(answers) != 1:
        return False, None, f"answer_count={len(answers)}"
    tail = text[end_think + len(_END_THINK):]
    if len(_ANSWER.findall(tail)) != 1:
        return False, None, "answer_not_after_think"

    # 3) answer 内容严格为 阳性/阴性
    ans = answers[0].strip()
    if ans not in ("阳性", "阴性"):
        return False, None, f"bad_answer={ans[:20]!r}"

    return True, ans, "ok"


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    ok, pred, reason = check_format(solution_str)
    gt = _norm(ground_truth) or ground_truth
    if not ok:
        score = SCORE_BAD_FORMAT
    else:
        score = SCORE_CORRECT if pred == gt else SCORE_WRONG

    _log({
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "pid": os.getpid(),
        "data_source": data_source,
        "ground_truth": ground_truth,
        "gt_norm": gt,
        "format_ok": ok,
        "reason": reason,
        "pred": pred,
        "score": score,
        "solution_len": len(solution_str) if solution_str else 0,
        "solution_str": _clip(solution_str),
        "extra_info": extra_info,
    })
    return score


if __name__ == "__main__":
    # 自测：(solution, gt, expected)
    # 注意：solution_str 是模型「续写」的部分，开头的 <think> 由 chat template 提供，不在其中。
    cases = [
        # ── 真实形态（无开头 <think>）────────────────────────────────────
        ("综合分析\n</think>\n<answer>阳性</answer>", "阳性", 1.0),            # 格式对+答对
        ("综合分析\n</think>\n<answer>阴性</answer>", "阳性", -1.0),           # 格式对+答错
        ("推理</think>\n<answer>阴性</answer>", "阴性", 1.0),                  # 单行推理
        ("推理</think><answer>阳性</answer>", "阳性", 1.0),                    # 标签紧邻也算对
        ("推理</think>\n\n最终判断\n<answer>阳性</answer>", "阳性", 1.0),      # </think> 与 answer 间有杂字，仍算对
        # ── 兼容：模型若真吐出 <think> 也不算错 ─────────────────────────
        ("<think>综合分析</think>\n<answer>阳性</answer>", "阳性", 1.0),
        # ── 格式错（与 REWARD_ALLOW_EMPTY_THINK 无关，两种模式下都错）──────
        ("推理<answer>阳性</answer>", "阳性", -1.5),                           # 无 </think> → 格式错
        ("推理</think>再想</think>\n<answer>阳性</answer>", "阳性", -1.5),     # 多个 </think> → 格式错
        ("推理</think>", "阳性", -1.5),                                        # 无 answer → 格式错
        ("推理</think>\n<answer>阳性</answer><answer>阴性</answer>", "阳性", -1.5),  # 多 answer → 格式错
        ("推理</think>\n<answer>不确定</answer>", "阳性", -1.5),               # 非法答案 → 格式错
        ("<answer>阳性</answer>\n推理</think>", "阳性", -1.5),                 # answer 在 </think> 前 → 格式错
        ("综合判断：阳性", "阳性", -1.5),                                      # 裸文本 → 格式错
    ]
    # 只在「空 think」判定上分叉的用例：v3 模式（默认）判错，v4/v5 模式（REWARD_ALLOW_EMPTY_THINK=1）判对
    empty_think_cases = [
        ("</think>\n<answer>阳性</answer>", "阳性"),      # 推理为空
        ("   </think>\n<answer>阳性</answer>", "阳性"),   # 推理仅空白
    ]

    def run(cases, label):
        ok_n = 0
        for sol, gt, exp in cases:
            got = compute_score("ai4health_fet", sol, gt, extra_info={"selftest": True})
            flag = "✓" if got == exp else "✗"
            ok_n += got == exp
            print(f"  {flag} gt={gt} exp={exp:>4} got={got:>4}  | {sol[:45]!r}")
        print(f"[{label}] {ok_n}/{len(cases)} 通过")
        return ok_n == len(cases)

    all_ok = True
    print(f"REWARD_ALLOW_EMPTY_THINK 当前环境值: {_ALLOW_EMPTY_THINK}")
    all_ok &= run(cases, "通用用例")

    print("\n-- 空 think 用例：模拟 v3 模式（不允许） --")
    _ALLOW_EMPTY_THINK = False
    all_ok &= run([(s, g, -1.5) for s, g in empty_think_cases], "v3 模式")

    print("\n-- 空 think 用例：模拟 v4/v5 模式（允许，REWARD_ALLOW_EMPTY_THINK=1） --")
    _ALLOW_EMPTY_THINK = True
    all_ok &= run([(s, g, 1.0) for s, g in empty_think_cases], "v4/v5 模式")

    print(f"\n{'全部通过' if all_ok else '有用例未通过'}")
    if _LOG_ENABLED:
        print(f"打分日志目录: {_LOG_DIR}")

