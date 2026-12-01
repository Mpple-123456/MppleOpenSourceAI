#!/usr/bin/env python3
"""Generate complete-program code/instruction samples for fine-tuning.

Unlike synthesize.py, every sample here is a full compilable program with a
problem statement, greedy strategy explanation and complexity analysis.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from string import Template

from common import PROJECT_ROOT, human_size, parse_size

LANGS = ("cpp", "python", "java", "go")
ALGORITHMS = ("activity", "merge_intervals", "fractional_knapsack", "stock_profit")

CPP_HEADER = {
    "activity": """#include <bits/stdc++.h>
using namespace std;

struct Activity { int start, end; };

vector<Activity> $func(vector<Activity> $items) {
    sort($items.begin(), $items.end(), [](const Activity& a, const Activity& b) {
        return a.end < b.end;
    });
    vector<Activity> ans;
    int last = INT_MIN;
    for (const auto& x : $items) {
        if (x.start >= last) { ans.push_back(x); last = x.end; }
    }
    return ans;
}
""",
    "merge_intervals": """#include <bits/stdc++.h>
using namespace std;

vector<pair<int,int>> $func(vector<pair<int,int>> $items) {
    sort($items.begin(), $items.end());
    vector<pair<int,int>> ans;
    for (auto x : $items) {
        if (ans.empty() || x.first > ans.back().second) ans.push_back(x);
        else ans.back().second = max(ans.back().second, x.second);
    }
    return ans;
}
""",
    "fractional_knapsack": """#include <bits/stdc++.h>
using namespace std;

struct Item { double value, weight; };

double $func(vector<Item> $items, double capacity) {
    sort($items.begin(), $items.end(), [](const Item& a, const Item& b) {
        return a.value / a.weight > b.value / b.weight;
    });
    double total = 0.0;
    for (const auto& it : $items) {
        if (capacity <= 0) break;
        double take = min(capacity, it.weight);
        total += take * it.value / it.weight;
        capacity -= take;
    }
    return total;
}
""",
    "stock_profit": """#include <bits/stdc++.h>
using namespace std;

int $func(const vector<int>& $items) {
    int profit = 0;
    for (size_t i = 1; i < $items.size(); ++i) {
        if ($items[i] > $items[i - 1]) profit += $items[i] - $items[i - 1];
    }
    return profit;
}
""",
}

CPP_MAIN = {
    "activity": """int main() {
    vector<Activity> $items = {$sample};
    auto picked = $func($items);
    cout << "count=" << picked.size() << '\\n';
    for (const auto& x : picked) cout << '[' << x.start << ',' << x.end << "]\\n";
    return 0;
}
""",
    "merge_intervals": """int main() {
    vector<pair<int,int>> $items = {$sample};
    auto merged = $func($items);
    for (auto x : merged) cout << '[' << x.first << ',' << x.second << "]\\n";
    return 0;
}
""",
    "fractional_knapsack": """int main() {
    vector<Item> $items = {$sample};
    cout << fixed << setprecision(4) << $func($items, $capacity) << '\\n';
    return 0;
}
""",
    "stock_profit": """int main() {
    vector<int> $items = {$sample};
    cout << $func($items) << '\\n';
    return 0;
}
""",
}

PY_CODE = {
    "activity": """from dataclasses import dataclass

@dataclass
class Activity:
    start: int
    end: int

def $func($items):
    $items = sorted($items, key=lambda x: x.end)
    ans, last = [], float('-inf')
    for x in $items:
        if x.start >= last:
            ans.append(x)
            last = x.end
    return ans

if __name__ == '__main__':
    $items = [$sample]
    picked = $func($items)
    print('count=', len(picked))
    for x in picked:
        print(f'[{x.start},{x.end}]')
""",
    "merge_intervals": """def $func($items):
    $items = sorted($items)
    ans = []
    for lo, hi in $items:
        if not ans or lo > ans[-1][1]:
            ans.append([lo, hi])
        else:
            ans[-1][1] = max(ans[-1][1], hi)
    return ans

if __name__ == '__main__':
    $items = $sample
    for lo, hi in $func($items):
        print(f'[{lo},{hi}]')
""",
    "fractional_knapsack": """def $func($items, capacity):
    items = sorted($items, key=lambda x: x[0] / x[1], reverse=True)
    total = 0.0
    for value, weight in items:
        if capacity <= 0:
            break
        take = min(capacity, weight)
        total += take * value / weight
        capacity -= take
    return total

if __name__ == '__main__':
    $items = $sample
    print(f'{$func($items, $capacity):.4f}')
""",
    "stock_profit": """def $func($items):
    return sum(max(0, b - a) for a, b in zip($items, $items[1:]))

if __name__ == '__main__':
    $items = $sample
    print($func($items))
""",
}

JAVA_CODE = {
    "activity": """import java.util.*;

public class Main {
    static class Activity { int start, end; Activity(int s, int e) { start=s; end=e; } }
    static List<Activity> $func(List<Activity> $items) {
        $items.sort(Comparator.comparingInt(a -> a.end));
        List<Activity> ans = new ArrayList<>();
        int last = Integer.MIN_VALUE;
        for (Activity x : $items) {
            if (x.start >= last) { ans.add(x); last = x.end; }
        }
        return ans;
    }
    public static void main(String[] args) {
        List<Activity> $items = Arrays.asList($sample);
        List<Activity> ans = $func($items);
        System.out.println("count=" + ans.size());
    }
}
""",
    "merge_intervals": """import java.util.*;

public class Main {
    static int[][] $func(int[][] $items) {
        Arrays.sort($items, Comparator.comparingInt(a -> a[0]));
        List<int[]> ans = new ArrayList<>();
        for (int[] x : $items) {
            if (ans.isEmpty() || x[0] > ans.get(ans.size()-1)[1]) ans.add(x.clone());
            else ans.get(ans.size()-1)[1] = Math.max(ans.get(ans.size()-1)[1], x[1]);
        }
        return ans.toArray(new int[0][]);
    }
    public static void main(String[] args) {
        int[][] $items = $sample;
        System.out.println($func($items).length);
    }
}
""",
    "fractional_knapsack": """import java.util.*;

public class Main {
    static double $func(double[][] $items, double capacity) {
        Arrays.sort($items, Comparator.comparingDouble((double[] x) -> x[0]/x[1]).reversed());
        double total = 0;
        for (double[] it : $items) {
            if (capacity <= 0) break;
            double take = Math.min(capacity, it[1]);
            total += take * it[0] / it[1];
            capacity -= take;
        }
        return total;
    }
    public static void main(String[] args) {
        double[][] $items = $sample;
        System.out.printf("%.4f%n", $func($items, $capacity));
    }
}
""",
    "stock_profit": """import java.util.*;

public class Main {
    static int $func(int[] $items) {
        int profit = 0;
        for (int i = 1; i < $items.length; i++) {
            if ($items[i] > $items[i-1]) profit += $items[i] - $items[i-1];
        }
        return profit;
    }
    public static void main(String[] args) {
        int[] $items = $sample;
        System.out.println($func($items));
    }
}
""",
}

GO_CODE = {
    "activity": """package main

import (
    "fmt"
    "sort"
    "math"
)

type Activity struct { Start, End int }

func $func($items []Activity) []Activity {
    sort.Slice($items, func(i, j int) bool { return $items[i].End < $items[j].End })
    ans := []Activity{}
    last := math.MinInt32
    for _, x := range $items {
        if x.Start >= last { ans = append(ans, x); last = x.End }
    }
    return ans
}

func main() {
    $items := []Activity{$sample}
    fmt.Println("count=", len($func($items)))
}
""",
    "merge_intervals": """package main

import (
    "fmt"
    "sort"
)

func $func($items [][2]int) [][2]int {
    sort.Slice($items, func(i, j int) bool { return $items[i][0] < $items[j][0] })
    ans := [][2]int{}
    for _, x := range $items {
        if len(ans) == 0 || x[0] > ans[len(ans)-1][1] {
            ans = append(ans, x)
        } else if x[1] > ans[len(ans)-1][1] {
            ans[len(ans)-1][1] = x[1]
        }
    }
    return ans
}

func main() {
    $items := [][2]int{$sample}
    fmt.Println($func($items))
}
""",
    "fractional_knapsack": """package main

import (
    "fmt"
    "math"
    "sort"
)

type Item struct { Value, Weight float64 }

func $func($items []Item, capacity float64) float64 {
    sort.Slice($items, func(i, j int) bool {
        return $items[i].Value/$items[i].Weight > $items[j].Value/$items[j].Weight
    })
    total := 0.0
    for _, it := range $items {
        if capacity <= 0 { break }
        take := math.Min(capacity, it.Weight)
        total += take * it.Value / it.Weight
        capacity -= take
    }
    return total
}

func main() {
    $items := []Item{$sample}
    fmt.Printf("%.4f\\n", $func($items, $capacity))
}
""",
    "stock_profit": """package main

import "fmt"

func $func($items []int) int {
    profit := 0
    for i := 1; i < len($items); i++ {
        if $items[i] > $items[i-1] { profit += $items[i] - $items[i-1] }
    }
    return profit
}

func main() {
    $items := []int{$sample}
    fmt.Println($func($items))
}
""",
}

PROBLEMS = {
    "activity": ("活动选择问题", "按结束时间升序排序，每次选择结束最早且不与已选活动重叠的活动。", "O(n log n)"),
    "merge_intervals": ("区间合并问题", "按左端点排序，依次扫描；若当前区间与结果最后一个区间重叠则合并右端点。", "O(n log n)"),
    "fractional_knapsack": ("分数背包问题", "按价值密度 value/weight 降序排序，优先装密度最高的物品，可拆分。", "O(n log n)"),
    "stock_profit": ("股票最大利润问题", "只要明天价格高于今天，就把这段上涨计入利润，累加所有正收益。", "O(n)"),
}


def existing_examples(out_dir: Path) -> int:
    count = 0
    for path in sorted(out_dir.glob("full-*.jsonl")):
        with path.open("rb") as handle:
            for _ in handle:
                count += 1
    return count


def sample_values(algo: str, rng: random.Random) -> tuple[str, float]:
    if algo == "activity":
        n = rng.randint(5, 12)
        pairs = []
        for _ in range(n):
            start = rng.randint(0, 20)
            end = start + rng.randint(1, 8)
            pairs.append(f"{{{start}, {end}}}")
        return ", ".join(pairs), 0.0
    if algo == "merge_intervals":
        n = rng.randint(5, 12)
        pairs = []
        for _ in range(n):
            lo = rng.randint(0, 20)
            hi = lo + rng.randint(0, 8)
            pairs.append(f"{{{lo}, {hi}}}")
        return ", ".join(pairs), 0.0
    if algo == "fractional_knapsack":
        n = rng.randint(4, 9)
        items = [f"{{{rng.randint(5, 50)}, {rng.randint(1, 12)}}}" for _ in range(n)]
        return ", ".join(items), float(rng.randint(10, 30))
    n = rng.randint(8, 20)
    return ", ".join(str(rng.randint(50, 200)) for _ in range(n)), 0.0


def cpp_code(algo: str, lang: str, rng: random.Random) -> str:
    func = rng.choice([f"greedy{algo.title().replace('_','')}", "solveGreedy", "selectBest", "maximizeResult"])
    var = rng.choice(["items", "data", "nums", "tasks"])
    sample, capacity = sample_values(algo, rng)
    header = Template(CPP_HEADER[algo]).substitute(func=func, items=var)
    main = Template(CPP_MAIN[algo]).substitute(func=func, items=var, sample=sample, capacity=int(capacity))
    return header + "\n" + main


def other_code(algo: str, lang: str, rng: random.Random) -> str:
    func = rng.choice([f"greedy_{algo}", "solve_greedy", "select_best", "maximize_result"])
    var = rng.choice(["items", "data", "nums", "tasks"])
    sample, capacity = sample_values(algo, rng)
    template = {"python": PY_CODE, "java": JAVA_CODE, "go": GO_CODE}[lang][algo]
    if lang == "python":
        sample_repr = "[" + sample.replace("{", "(").replace("}", ")") + "]" if "{" in sample else "[" + sample + "]"
        return Template(template).substitute(func=func, items=var, sample=sample_repr, capacity=capacity)
    if lang == "java":
        sample_repr = sample.replace("{", "new int[]{").replace("}", "}") if algo in ("activity", "merge_intervals", "stock_profit") else sample
        if algo == "activity":
            sample_repr = ", ".join(f"new Activity({x.strip('{}').replace(', ', ',')})" for x in sample.split(", {"))
        return Template(template).substitute(func=func, items=var, sample=sample_repr, capacity=int(capacity))
    sample_repr = sample.replace("{", "{").replace("}", "}") if "{" in sample else sample
    return Template(template).substitute(func=func, items=var, sample=sample_repr, capacity=capacity)


def render(lang: str, rng: random.Random) -> dict[str, str]:
    algo = rng.choice(ALGORITHMS)
    title, strategy, complexity = PROBLEMS[algo]
    code = cpp_code(algo, lang, rng) if lang == "cpp" else other_code(algo, lang, rng)
    language_label = {"cpp": "C++", "python": "Python", "java": "Java", "go": "Go"}[lang]
    instruction = f"用{language_label}写一个完整可编译的贪心算法程序，解决{title}。"
    response = (
        f"思路：{strategy}\n\n"
        f"复杂度：{complexity}。\n\n"
        f"```{lang}\n{code}\n```\n"
        "上面代码包含完整入口、输入示例和输出逻辑，可直接编译运行。"
    )
    text = f"### 指令:\n{instruction}\n\n### 回复:\n{response}\n<eos>"
    return {"source": "full_program", "lang": lang, "algorithm": algo, "text": text}


def parse_size_or_number(value: str) -> int:
    return parse_size(value)


def main() -> None:
    parser = argparse.ArgumentParser(description="生成完整程序型训练数据")
    parser.add_argument("--out-dir", default=str(PROJECT_ROOT / "data" / "raw" / "full_programs"))
    parser.add_argument("--target-bytes", default="5GB")
    parser.add_argument("--shard-bytes", default="128MB")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--reset", action="store_true")
    args = parser.parse_args()

    target = parse_size_or_number(args.target_bytes)
    shard_target = parse_size(args.shard_bytes)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.reset:
        for p in out_dir.glob("full-*.jsonl"):
            p.unlink()

    written = sum(p.stat().st_size for p in out_dir.glob("full-*.jsonl"))
    prior = existing_examples(out_dir)
    if written >= target:
        print(f"已有 {human_size(written)} >= 目标 {human_size(target)}，无需生成。")
        return

    rng = random.Random(args.seed + prior)
    shard_index = len(list(out_dir.glob("full-*.jsonl")))
    path = out_dir / f"full-{shard_index:05d}.jsonl"
    handle = path.open("a", encoding="utf-8")
    started = time.time()
    print(f"开始生成完整程序数据：目标 {human_size(target)}，已有 {human_size(written)}")

    try:
        while written < target:
            record = render(rng.choice(LANGS), rng)
            line = json.dumps(record, ensure_ascii=False) + "\n"
            data = line.encode("utf-8")
            handle.write(line)
            written += len(data)
            prior += 1
            if handle.tell() >= shard_target:
                handle.close()
                shard_index += 1
                path = out_dir / f"full-{shard_index:05d}.jsonl"
                handle = path.open("a", encoding="utf-8")
            if prior % 10000 == 0:
                print(f"  已写 {prior:,} 条 / {human_size(written)}")
    finally:
        handle.close()

    print(f"完成：新增 {prior:,} 条，总大小 {human_size(written)}，目录 {out_dir}")


if __name__ == "__main__":
    main()
