#!/usr/bin/env python3
"""Generate multilingual code-training data locally.

The generator writes JSONL shards that can be used directly by
train_tokenizer.py / build_dataset.py.  It is intentionally dependency-free.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

from common import PROJECT_ROOT, format_training_example, human_size, load_identity_pairs, parse_size

DEFAULT_LANGS = [
    "python", "javascript", "typescript", "java", "cpp", "c", "csharp", "go",
    "rust", "php", "ruby", "swift", "kotlin", "sql", "bash", "html", "css",
]

LANG_WEIGHTS = {
    "python": 18, "javascript": 12, "typescript": 8, "java": 8, "cpp": 7,
    "c": 4, "csharp": 5, "go": 6, "rust": 5, "php": 4, "ruby": 3,
    "swift": 3, "kotlin": 3, "sql": 6, "bash": 5, "html": 4, "css": 4,
}

ALIASES = {
    "py": "python", "js": "javascript", "ts": "typescript", "c++": "cpp",
    "c-sharp": "csharp", "cs": "csharp", "golang": "go", "rs": "rust",
    "shell": "bash", "sh": "bash", "text": "text", "md": "markdown",
}

COMMENTS = {
    "python": "#", "javascript": "//", "typescript": "//", "java": "//",
    "cpp": "//", "c": "//", "csharp": "//", "go": "//", "rust": "//",
    "php": "//", "ruby": "#", "swift": "//", "kotlin": "//", "sql": "--",
    "bash": "#", "html": "<!--", "css": "/*",
}

FENCES = {
    "cpp": "cpp", "csharp": "csharp", "bash": "bash", "sql": "sql",
    "html": "html", "css": "css", "javascript": "javascript",
    "typescript": "typescript", "python": "python", "java": "java",
    "c": "c", "go": "go", "rust": "rust", "php": "php", "ruby": "ruby",
    "swift": "swift", "kotlin": "kotlin",
}

NAMES = ["Alice", "Bob", "Carol", "Dave", "Erin", "Frank", "Grace", "Hao", "Lin", "Mei"]
COLORS = ["red", "blue", "green", "purple", "orange", "cyan"]
TABLES = ["users", "orders", "products", "events", "logs", "scores"]
URLS = ["https://api.example.com/v1/items", "https://httpbin.org/get", "https://example.org/data.json"]


def _t(zh: str, en: str, code: str) -> dict[str, str]:
    return {"zh": zh, "en": en, "code": code.strip("\n")}


TEMPLATES: dict[str, list[dict[str, str]]] = {
    "python": [
        _t("用 Python 写一个二分查找函数，在已排序列表中返回目标下标，找不到返回 -1。",
           "Write a Python binary search function returning the index of a target in a sorted list, or -1.",
           '''
def %FN%(items, target):
    """在已排序的 items 中查找 target，返回下标或 -1。"""
    left, right = 0, len(items) - 1
    while left <= right:
        mid = (left + right) // 2
        if items[mid] == target:
            return mid
        if items[mid] < target:
            left = mid + 1
        else:
            right = mid - 1
    return -1
'''),
        _t("用 Python 实现带记忆化的斐波那契数列函数。",
           "Implement a memoized Fibonacci function in Python.",
           '''
from functools import lru_cache

@lru_cache(maxsize=None)
def %FN%(n: int) -> int:
    """返回第 n 个斐波那契数，n 从 0 开始。"""
    if n < 0:
        raise ValueError("n must be non-negative")
    if n < 2:
        return n
    return %FN%(n - 1) + %FN%(n - 2)
'''),
        _t("用 Python 按字段把一组字典分组。",
           "Group a list of dictionaries by a key in Python.",
           '''
def %FN%(rows, key):
    """把 rows 按 key 的值分组，返回 dict。"""
    result = {}
    for row in rows:
        result.setdefault(row.get(key), []).append(row)
    return result
'''),
        _t("用 Python 写一个带重试的 HTTP GET 请求函数。",
           "Write a Python HTTP GET helper with retries.",
           '''
import time
import urllib.request

def %FN%(url: str, retries: int = 3, timeout: float = 5.0) -> str:
    """GET url，失败时最多重试 retries 次。"""
    last_error = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as resp:
                return resp.read().decode("utf-8")
        except Exception as exc:
            last_error = exc
            time.sleep(0.1 * (attempt + 1))
    raise RuntimeError("request failed") from last_error
'''),
        _t("用 Python 实现一个简易 LRU 缓存类。",
           "Implement a small LRU cache class in Python.",
           '''
from collections import OrderedDict

class %FN%:
    def __init__(self, capacity: int = 128):
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self.data = OrderedDict()

    def get(self, key):
        if key not in self.data:
            return None
        self.data.move_to_end(key)
        return self.data[key]

    def put(self, key, value):
        self.data[key] = value
        self.data.move_to_end(key)
        if len(self.data) > self.capacity:
            self.data.popitem(last=False)
'''),
        _t("用 Python 统计字符串中每个字符出现的次数。",
           "Count character frequencies in a string with Python.",
           '''
def %FN%(text: str) -> dict:
    """返回字符到出现次数的映射。"""
    counts = {}
    for char in text:
        counts[char] = counts.get(char, 0) + 1
    return counts
'''),
    ],
    "javascript": [
        _t("用 JavaScript 实现防抖函数。",
           "Implement a debounce helper in JavaScript.",
           '''
function %FN%(fn, wait = 200) {
  let timer = null;
  return function (...args) {
    clearTimeout(timer);
    timer = setTimeout(() => fn.apply(this, args), wait);
  };
}
'''),
        _t("用 JavaScript 深拷贝一个可序列化对象。",
           "Deep-clone a serializable object in JavaScript.",
           '''
function %FN%(value) {
  if (value === null || typeof value !== "object") return value;
  if (Array.isArray(value)) return value.map(item => %FN%(item));
  const out = {};
  for (const [key, item] of Object.entries(value)) {
    out[key] = %FN%(item);
  }
  return out;
}
'''),
        _t("用 JavaScript 写一个 fetch JSON 的异步函数。",
           "Write an async JavaScript function that fetches JSON.",
           '''
async function %FN%(url, options = {}) {
  const response = await fetch(url, {
    ...options,
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
  });
  if (!response.ok) {
    throw new Error("HTTP " + response.status);
  }
  return response.json();
}
'''),
        _t("用 JavaScript 按字段给数组分组。",
           "Group an array of objects by a field in JavaScript.",
           '''
function %FN%(rows, field) {
  return rows.reduce((acc, row) => {
    const key = row[field];
    (acc[key] ||= []).push(row);
    return acc;
  }, {});
}
'''),
        _t("用 JavaScript 实现快速排序。",
           "Implement quicksort in JavaScript.",
           '''
function %FN%(items) {
  if (items.length <= 1) return items;
  const pivot = items[Math.floor(items.length / 2)];
  const left = items.filter(x => x < pivot);
  const middle = items.filter(x => x === pivot);
  const right = items.filter(x => x > pivot);
  return [...%FN%(left), ...middle, ...%FN%(right)];
}
'''),
        _t("用 JavaScript 写一个简单的事件发射器类。",
           "Write a small EventEmitter class in JavaScript.",
           '''
class %FN% {
  constructor() {
    this.listeners = new Map();
  }
  on(event, handler) {
    if (!this.listeners.has(event)) this.listeners.set(event, new Set());
    this.listeners.get(event).add(handler);
    return this;
  }
  emit(event, payload) {
    for (const handler of this.listeners.get(event) || []) handler(payload);
  }
}
'''),
    ],
    "typescript": [
        _t("用 TypeScript 写一个类型安全的分组函数。",
           "Write a type-safe groupBy function in TypeScript.",
           '''
function %FN%<T, K extends keyof T>(rows: T[], field: K): Map<T[K], T[]> {
  const result = new Map<T[K], T[]>();
  for (const row of rows) {
    const key = row[field];
    const bucket = result.get(key) || [];
    bucket.push(row);
    result.set(key, bucket);
  }
  return result;
}
'''),
        _t("用 TypeScript 定义结果类型并写一个安全解析函数。",
           "Define a Result type and a safe parse helper in TypeScript.",
           '''
type Result<T, E = Error> = { ok: true; value: T } | { ok: false; error: E };

function %FN%<T>(raw: string, parse: (text: string) => T): Result<T> {
  try {
    return { ok: true, value: parse(raw) };
  } catch (error) {
    return { ok: false, error: error as Error };
  }
}
'''),
        _t("用 TypeScript 写一个带泛型的 LRU 缓存。",
           "Write a generic LRU cache in TypeScript.",
           '''
class %FN%<K, V> {
  private items = new Map<K, V>();
  constructor(private readonly capacity: number = 128) {}

  get(key: K): V | undefined {
    const value = this.items.get(key);
    if (value === undefined) return undefined;
    this.items.delete(key);
    this.items.set(key, value);
    return value;
  }

  set(key: K, value: V): void {
    this.items.set(key, value);
    if (this.items.size > this.capacity) {
      const oldest = this.items.keys().next().value;
      if (oldest !== undefined) this.items.delete(oldest);
    }
  }
}
'''),
        _t("用 TypeScript 写一个异步重试函数。",
           "Write an async retry helper in TypeScript.",
           '''
async function %FN%<T>(task: () => Promise<T>, retries = 3): Promise<T> {
  let lastError: unknown;
  for (let attempt = 0; attempt < retries; attempt++) {
    try {
      return await task();
    } catch (error) {
      lastError = error;
      await new Promise(resolve => setTimeout(resolve, 100 * (attempt + 1)));
    }
  }
  throw lastError;
}
'''),
    ],
    "java": [
        _t("用 Java 写一个二分查找方法。",
           "Write a binary search method in Java.",
           '''
public class %FN% {
    public static int search(int[] values, int target) {
        int left = 0;
        int right = values.length - 1;
        while (left <= right) {
            int mid = left + (right - left) / 2;
            if (values[mid] == target) return mid;
            if (values[mid] < target) left = mid + 1;
            else right = mid - 1;
        }
        return -1;
    }
}
'''),
        _t("用 Java 实现一个线程安全计数器。",
           "Implement a thread-safe counter in Java.",
           '''
import java.util.concurrent.atomic.AtomicInteger;

public class %FN% {
    private final AtomicInteger value = new AtomicInteger();

    public int increment() {
        return value.incrementAndGet();
    }

    public int get() {
        return value.get();
    }
}
'''),
        _t("用 Java 写一个 DTO 类，包含字段、构造方法和访问器。",
           "Write a Java DTO with fields, constructor and accessors.",
           '''
public class %FN% {
    private final String name;
    private final int score;

    public %FN%(String name, int score) {
        this.name = name;
        this.score = score;
    }

    public String getName() { return name; }
    public int getScore() { return score; }

    @Override
    public String toString() {
        return name + ":" + score;
    }
}
'''),
        _t("用 Java 按字段对 List 分组。",
           "Group a Java List by a field.",
           '''
import java.util.*;
import java.util.stream.Collectors;

public class %FN% {
    public static <T, K> Map<K, List<T>> group(List<T> rows, java.util.function.Function<T, K> keyFn) {
        return rows.stream().collect(Collectors.groupingBy(keyFn));
    }
}
'''),
        _t("用 Java 读取文件并统计行数。",
           "Read a file and count lines in Java.",
           '''
import java.nio.file.*;
import java.io.IOException;

public class %FN% {
    public static long countLines(String path) throws IOException {
        try (var lines = Files.lines(Path.of(path))) {
            return lines.count();
        }
    }
}
'''),
    ],
    "cpp": [
        _t("用 C++ 在有序 vector 中二分查找目标值。",
           "Binary search a target in a sorted C++ vector.",
           '''
#include <vector>

int %FN%(const std::vector<int>& values, int target) {
    int left = 0;
    int right = static_cast<int>(values.size()) - 1;
    while (left <= right) {
        int mid = left + (right - left) / 2;
        if (values[mid] == target) return mid;
        if (values[mid] < target) left = mid + 1;
        else right = mid - 1;
    }
    return -1;
}
'''),
        _t("用 C++ 实现快速排序模板函数。",
           "Implement a quicksort template in C++.",
           '''
#include <vector>

template <typename T>
void %FN%(std::vector<T>& items, int left, int right) {
    if (left >= right) return;
    int i = left, j = right;
    T pivot = items[left + (right - left) / 2];
    while (i <= j) {
        while (items[i] < pivot) ++i;
        while (items[j] > pivot) --j;
        if (i <= j) {
            std::swap(items[i], items[j]);
            ++i;
            --j;
        }
    }
    %FN%(items, left, j);
    %FN%(items, i, right);
}
'''),
        _t("用 C++ 写一个 BFS 求最短路的示例。",
           "Write a C++ BFS shortest-path example.",
           '''
#include <vector>
#include <queue>

int %FN%(const std::vector<std::vector<int>>& graph, int start, int target) {
    std::vector<int> dist(graph.size(), -1);
    std::queue<int> q;
    dist[start] = 0;
    q.push(start);
    while (!q.empty()) {
        int node = q.front();
        q.pop();
        if (node == target) return dist[node];
        for (int next : graph[node]) {
            if (dist[next] == -1) {
                dist[next] = dist[node] + 1;
                q.push(next);
            }
        }
    }
    return -1;
}
'''),
        _t("用 C++ RAII 写一个自动关闭文件的小类。",
           "Write a small RAII file wrapper in C++.",
           '''
#include <cstdio>
#include <stdexcept>

class %FN% {
public:
    explicit %FN%(const char* path) : file_(std::fopen(path, "rb")) {
        if (!file_) throw std::runtime_error("cannot open file");
    }
    ~%FN%() { if (file_) std::fclose(file_); }
    %FN%(const %FN%&) = delete;
    %FN%& operator=(const %FN%&) = delete;
    std::FILE* get() const { return file_; }
private:
    std::FILE* file_;
};
'''),
    ],
    "c": [
        _t("用 C 语言写二分查找函数。",
           "Write a binary search function in C.",
           '''
int %FN%(const int *values, int length, int target) {
    int left = 0;
    int right = length - 1;
    while (left <= right) {
        int mid = left + (right - left) / 2;
        if (values[mid] == target) return mid;
        if (values[mid] < target) left = mid + 1;
        else right = mid - 1;
    }
    return -1;
}
'''),
        _t("用 C 语言实现安全的字符串拼接。",
           "Implement safe string concatenation in C.",
           '''
#include <string.h>

int %FN%(char *dest, size_t cap, const char *a, const char *b) {
    size_t la = strlen(a);
    size_t lb = strlen(b);
    if (la + lb + 1 > cap) return -1;
    memcpy(dest, a, la);
    memcpy(dest + la, b, lb + 1);
    return 0;
}
'''),
        _t("用 C 语言写一个单链表节点插入函数。",
           "Write a singly linked list insert function in C.",
           '''
typedef struct Node {
    int value;
    struct Node *next;
} Node;

int %FN%(Node **head, int value) {
    Node *node = (Node *)malloc(sizeof(Node));
    if (!node) return -1;
    node->value = value;
    node->next = *head;
    *head = node;
    return 0;
}
'''),
        _t("用 C 语言复制一个文本文件。",
           "Copy a text file in C.",
           '''
#include <stdio.h>

int %FN%(const char *src, const char *dst) {
    FILE *in = fopen(src, "rb");
    FILE *out = fopen(dst, "wb");
    if (!in || !out) {
        if (in) fclose(in);
        if (out) fclose(out);
        return -1;
    }
    char buffer[4096];
    size_t n;
    while ((n = fread(buffer, 1, sizeof(buffer), in)) > 0) {
        fwrite(buffer, 1, n, out);
    }
    fclose(in);
    fclose(out);
    return 0;
}
'''),
    ],
    "csharp": [
        _t("用 C# 写一个异步获取 JSON 的方法。",
           "Write an async JSON fetch method in C#.",
           '''
using System.Net.Http;
using System.Threading.Tasks;

public class %FN% {
    private readonly HttpClient client = new HttpClient();

    public async Task<string> GetAsync(string url) {
        using var response = await client.GetAsync(url);
        response.EnsureSuccessStatusCode();
        return await response.Content.ReadAsStringAsync();
    }
}
'''),
        _t("用 C# record 定义一个用户 DTO。",
           "Define a C# record user DTO.",
           '''
public record %FN%(int Id, string Name, string Email)
{
    public string Display => Name + " <" + Email + ">";
}
'''),
        _t("用 C# LINQ 按字段分组。",
           "Group data with LINQ in C#.",
           '''
using System.Collections.Generic;
using System.Linq;

public static class %FN% {
    public static Dictionary<TKey, List<TSource>> Group<TSource, TKey>(
        IEnumerable<TSource> rows, System.Func<TSource, TKey> keySelector) {
        return rows.GroupBy(keySelector).ToDictionary(g => g.Key, g => g.ToList());
    }
}
'''),
        _t("用 C# 实现 IDisposable 资源包装类。",
           "Implement an IDisposable wrapper in C#.",
           '''
using System;

public sealed class %FN% : IDisposable {
    private bool disposed;
    public void DoWork() {
        if (disposed) throw new ObjectDisposedException(nameof(%FN%));
    }
    public void Dispose() {
        if (disposed) return;
        disposed = true;
        GC.SuppressFinalize(this);
    }
}
'''),
    ],
    "go": [
        _t("用 Go 写一个 HTTP handler 返回 JSON。",
           "Write a Go HTTP handler that returns JSON.",
           '''
package main

import (
    "encoding/json"
    "net/http"
)

func %FN%(w http.ResponseWriter, r *http.Request) {
    w.Header().Set("Content-Type", "application/json")
    json.NewEncoder(w).Encode(map[string]string{
        "status": "ok",
        "name":   "%NAME%",
    })
}
'''),
        _t("用 Go 实现 worker pool。",
           "Implement a worker pool in Go.",
           '''
package main

func %FN%(jobs <-chan int, results chan<- int) {
    for job := range jobs {
        results <- job * job
    }
}
'''),
        _t("用 Go 写一个带 context 的重试函数。",
           "Write a retry helper with context in Go.",
           '''
package main

import (
    "context"
    "time"
)

func %FN%(ctx context.Context, attempts int, fn func() error) error {
    var err error
    for i := 0; i < attempts; i++ {
        if err = fn(); err == nil {
            return nil
        }
        select {
        case <-ctx.Done():
            return ctx.Err()
        case <-time.After(time.Duration(i+1) * 100 * time.Millisecond):
        }
    }
    return err
}
'''),
        _t("用 Go 结构体演示 JSON 序列化。",
           "Demonstrate JSON marshaling with a Go struct.",
           '''
package main

import "encoding/json"

type %FN% struct {
    ID   int    `json:"id"`
    Name string `json:"name"`
}

func Encode(v %FN%) ([]byte, error) {
    return json.Marshal(v)
}
'''),
    ],
    "rust": [
        _t("用 Rust 实现二分查找函数。",
           "Implement binary search in Rust.",
           '''
pub fn %FN%(items: &[i64], target: i64) -> Option<usize> {
    let mut left = 0usize;
    let mut right = items.len();
    while left < right {
        let mid = left + (right - left) / 2;
        match items[mid].cmp(&target) {
            std::cmp::Ordering::Less => left = mid + 1,
            std::cmp::Ordering::Greater => right = mid,
            std::cmp::Ordering::Equal => return Some(mid),
        }
    }
    None
}
'''),
        _t("用 Rust 定义一个带方法的结构体。",
           "Define a Rust struct with methods.",
           '''
#[derive(Debug, Clone)]
pub struct %FN% {
    pub name: String,
    pub score: i32,
}

impl %FN% {
    pub fn new(name: &str, score: i32) -> Self {
        Self { name: name.to_string(), score }
    }

    pub fn passed(&self) -> bool {
        self.score >= 60
    }
}
'''),
        _t("用 Rust 写一个返回 Result 的安全除法。",
           "Write a Rust safe division returning Result.",
           '''
#[derive(Debug)]
pub enum %FN%Error {
    DivideByZero,
}

pub fn %FN%(a: i64, b: i64) -> Result<i64, %FN%Error> {
    if b == 0 {
        Err(%FN%Error::DivideByZero)
    } else {
        Ok(a / b)
    }
}
'''),
        _t("用 Rust 写一个线程安全计数器。",
           "Write a thread-safe counter in Rust.",
           '''
use std::sync::{Arc, Mutex};

pub fn %FN%() -> Arc<Mutex<i64>> {
    let counter = Arc::new(Mutex::new(0));
    let clone = Arc::clone(&counter);
    std::thread::spawn(move || {
        let mut value = clone.lock().unwrap();
        *value += 1;
    })
    .join()
    .unwrap();
    counter
}
'''),
    ],
    "php": [
        _t("用 PHP 和 PDO 查询用户列表。",
           "Query users with PHP and PDO.",
           '''
<?php
function %FN%(PDO $pdo, int $limit): array {
    $stmt = $pdo->prepare("SELECT id, name FROM users ORDER BY id DESC LIMIT :limit");
    $stmt->bindValue(":limit", $limit, PDO::PARAM_INT);
    $stmt->execute();
    return $stmt->fetchAll(PDO::FETCH_ASSOC);
}
'''),
        _t("用 PHP 按字段给数组分组。",
           "Group an array by a field in PHP.",
           '''
<?php
function %FN%(array $rows, string $field): array {
    $result = [];
    foreach ($rows as $row) {
        $key = $row[$field] ?? null;
        $result[$key][] = $row;
    }
    return $result;
}
'''),
        _t("用 PHP 写一个安全的 HTML 转义函数。",
           "Write a safe HTML escaping helper in PHP.",
           '''
<?php
function %FN%(string $text): string {
    return htmlspecialchars($text, ENT_QUOTES | ENT_SUBSTITUTE, "UTF-8");
}
'''),
        _t("用 PHP 写一个简单的 cURL GET 请求。",
           "Write a simple cURL GET request in PHP.",
           '''
<?php
function %FN%(string $url): ?string {
    $ch = curl_init($url);
    curl_setopt_array($ch, [
        CURLOPT_RETURNTRANSFER => true,
        CURLOPT_TIMEOUT => 10,
        CURLOPT_FOLLOWLOCATION => true,
    ]);
    $body = curl_exec($ch);
    curl_close($ch);
    return $body === false ? null : $body;
}
'''),
    ],
    "ruby": [
        _t("用 Ruby 按字段给数组分组。",
           "Group an array by a field in Ruby.",
           '''
def %FN%(rows, field)
  rows.each_with_object(Hash.new { |h, k| h[k] = [] }) do |row, result|
    result[row[field]] << row
  end
end
'''),
        _t("用 Ruby 写一个带重试的方法执行器。",
           "Write a retrying method runner in Ruby.",
           '''
def %FN%(attempts: 3)
  last_error = nil
  attempts.times do |i|
    begin
      return yield
    rescue => error
      last_error = error
      sleep(0.1 * (i + 1))
    end
  end
  raise last_error
end
'''),
        _t("用 Ruby 定义一个带验证的用户类。",
           "Define a Ruby user class with validation.",
           '''
class %FN%
  attr_reader :name, :score

  def initialize(name, score)
    raise ArgumentError, "name required" if name.to_s.empty?
    @name = name
    @score = score.to_i
  end

  def passed?
    score >= 60
  end
end
'''),
        _t("用 Ruby 统计文件行数与词数。",
           "Count lines and words in a file with Ruby.",
           '''
def %FN%(path)
  lines = 0
  words = 0
  File.foreach(path) do |line|
    lines += 1
    words += line.split.size
  end
  { lines: lines, words: words }
end
'''),
    ],
    "swift": [
        _t("用 Swift 写泛型二分查找函数。",
           "Write a generic binary search function in Swift.",
           '''
func %FN%<T: Comparable>(_ items: [T], target: T) -> Int? {
    var left = 0
    var right = items.count
    while left < right {
        let mid = left + (right - left) / 2
        if items[mid] < target {
            left = mid + 1
        } else if items[mid] > target {
            right = mid
        } else {
            return mid
        }
    }
    return nil
}
'''),
        _t("用 Swift 定义 Codable 模型。",
           "Define a Codable model in Swift.",
           '''
struct %FN%: Codable, Equatable {
    let id: Int
    let name: String
    let tags: [String]

    init(id: Int, name: String, tags: [String] = []) {
        self.id = id
        self.name = name
        self.tags = tags
    }
}
'''),
        _t("用 Swift 写一个异步下载 JSON 的函数。",
           "Write an async JSON download function in Swift.",
           '''
import Foundation

func %FN%(from url: URL) async throws -> Data {
    let (data, response) = try await URLSession.shared.data(from: url)
    guard let http = response as? HTTPURLResponse, (200..<300).contains(http.statusCode) else {
        throw URLError(.badServerResponse)
    }
    return data
}
'''),
        _t("用 Swift 给 Collection 写扩展求平均值。",
           "Write a Collection extension for average in Swift.",
           '''
extension Collection where Element: BinaryInteger {
    func %FN%() -> Double {
        guard !isEmpty else { return 0 }
        let sum = reduce(0) { $0 + Int($1) }
        return Double(sum) / Double(count)
    }
}
'''),
    ],
    "kotlin": [
        _t("用 Kotlin 定义 data class。",
           "Define a Kotlin data class.",
           '''
data class %FN%(
    val id: Int,
    val name: String,
    val tags: List<String> = emptyList()
) {
    fun label(): String = "$name#$id"
}
'''),
        _t("用 Kotlin 写扩展函数统计单词数。",
           "Write a Kotlin extension function to count words.",
           '''
fun String.%FN%(): Int {
    return if (isBlank()) 0 else trim().split(Regex("\\s+")).size
}
'''),
        _t("用 Kotlin 写泛型二分查找。",
           "Write generic binary search in Kotlin.",
           '''
fun <T : Comparable<T>> %FN%(items: List<T>, target: T): Int {
    var left = 0
    var right = items.lastIndex
    while (left <= right) {
        val mid = left + (right - left) / 2
        when {
            items[mid] == target -> return mid
            items[mid] < target -> left = mid + 1
            else -> right = mid - 1
        }
    }
    return -1
}
'''),
        _t("用 Kotlin 密封类表示加载结果。",
           "Use a Kotlin sealed class to model load results.",
           '''
sealed class %FN%<out T> {
    data class Success<T>(val value: T) : %FN%<T>()
    data class Failure(val error: Throwable) : %FN%<Nothing>()
    object Loading : %FN%<Nothing>()
}
'''),
    ],
    "sql": [
        _t("写一条 SQL 查询每个用户最近一条订单。",
           "Write a SQL query for the latest order per user.",
           '''
SELECT u.id, u.name, o.id AS order_id, o.created_at
FROM users u
JOIN orders o ON o.user_id = u.id
WHERE o.created_at = (
    SELECT MAX(o2.created_at)
    FROM orders o2
    WHERE o2.user_id = u.id
);
'''),
        _t("用窗口函数查询每个分组分数最高的三条记录。",
           "Use a window function to get the top 3 rows per group.",
           '''
WITH ranked AS (
    SELECT id, %TABLE%_id, score,
           ROW_NUMBER() OVER (PARTITION BY %TABLE%_id ORDER BY score DESC) AS rn
    FROM scores
)
SELECT id, %TABLE%_id, score
FROM ranked
WHERE rn <= 3;
'''),
        _t("写一条 UPSERT SQL 语句更新用户分数。",
           "Write an UPSERT SQL statement for user scores.",
           '''
INSERT INTO scores (user_id, score)
VALUES (%N%, %M%)
ON CONFLICT (user_id)
DO UPDATE SET score = EXCLUDED.score, updated_at = CURRENT_TIMESTAMP;
'''),
        _t("用递归 CTE 生成 1 到 N 的序号。",
           "Generate numbers 1 to N with a recursive CTE.",
           '''
WITH RECURSIVE nums(n) AS (
    SELECT 1
    UNION ALL
    SELECT n + 1 FROM nums WHERE n < %N%
)
SELECT n FROM nums;
'''),
        _t("写 SQL 删除重复邮箱只保留最小 id。",
           "Write SQL to remove duplicate emails keeping the smallest id.",
           '''
DELETE FROM users
WHERE id NOT IN (
    SELECT MIN(id) FROM users GROUP BY email
);
'''),
    ],
    "bash": [
        _t("写一个安全的 Bash 脚本模板。",
           "Write a safe Bash script template.",
           '''
#!/usr/bin/env bash
set -euo pipefail

main() {
    local target="${1:-.}"
    echo "working on: $target"
}

main "$@"
'''),
        _t("用 Bash 统计日志里 ERROR 的次数。",
           "Count ERROR lines in a log with Bash.",
           '''
#!/usr/bin/env bash
set -euo pipefail
file="${1:-app.log}"
count=$(grep -c "ERROR" "$file" || true)
echo "ERROR count: $count"
'''),
        _t("用 Bash 批量备份指定目录下的文件。",
           "Back up files in a directory with Bash.",
           '''
#!/usr/bin/env bash
set -euo pipefail
src="${1:-.}"
dst="${2:-./backup}"
mkdir -p "$dst"
for file in "$src"/*; do
    [ -f "$file" ] || continue
    cp -p "$file" "$dst/"
done
'''),
        _t("用 Bash 循环重试 curl 下载。",
           "Retry a curl download in Bash.",
           '''
#!/usr/bin/env bash
set -euo pipefail
url="${1:-%URL%}"
for attempt in 1 2 3; do
    if curl -fsSL --max-time 20 "$url" -o /tmp/download.bin; then
        echo "downloaded on attempt $attempt"
        exit 0
    fi
    sleep "$attempt"
done
echo "download failed" >&2
exit 1
'''),
    ],
    "html": [
        _t("写一个包含 label 的无障碍登录表单 HTML。",
           "Write an accessible login form in HTML.",
           '''
<form action="/login" method="post">
  <h1>Login</h1>
  <label for="username">用户名</label>
  <input id="username" name="username" type="text" autocomplete="username" required>

  <label for="password">密码</label>
  <input id="password" name="password" type="password" autocomplete="current-password" required>

  <button type="submit">登录</button>
</form>
'''),
        _t("写一个语义化的文章页面 HTML。",
           "Write a semantic article page in HTML.",
           '''
<article>
  <header>
    <h1>%TITLE%</h1>
    <p>作者：%NAME% · 2026</p>
  </header>
  <section>
    <h2>简介</h2>
    <p>这是一个关于代码示例的段落。</p>
  </section>
  <footer><small>版权所有</small></footer>
</article>
'''),
        _t("写一个响应式卡片列表 HTML。",
           "Write a responsive card list in HTML.",
           '''
<div class="card-grid">
  <div class="card"><h2>%TITLE%</h2><p>%COLOR% card description.</p></div>
  <div class="card"><h2>Example</h2><p>Another card.</p></div>
</div>
'''),
    ],
    "css": [
        _t("用 CSS 实现水平垂直居中。",
           "Center an element with CSS.",
           '''
.container {
  display: flex;
  align-items: center;
  justify-content: center;
  min-height: 100vh;
}
'''),
        _t("用 CSS Grid 写响应式卡片布局。",
           "Write a responsive card grid with CSS Grid.",
           '''
.card-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
  gap: 16px;
  padding: 16px;
}
.card {
  border: 1px solid #ddd;
  border-radius: 8px;
  padding: 16px;
}
'''),
        _t("用 CSS 变量实现明暗主题。",
           "Implement light and dark theme with CSS variables.",
           '''
:root {
  --bg: #ffffff;
  --fg: #222222;
}
@media (prefers-color-scheme: dark) {
  :root {
    --bg: #111111;
    --fg: #eeeeee;
  }
}
body {
  background: var(--bg);
  color: var(--fg);
}
'''),
        _t("用 CSS 写一个按钮的悬停与禁用状态。",
           "Write CSS for button hover and disabled states.",
           '''
.btn {
  padding: 8px 16px;
  border: 0;
  border-radius: 6px;
  cursor: pointer;
  background: #2563eb;
  color: white;
}
.btn:hover { background: #1d4ed8; }
.btn:disabled { opacity: 0.5; cursor: not-allowed; }
'''),
    ],
}


def normalize_lang(lang: str) -> str:
    lang = lang.strip().lower()
    return ALIASES.get(lang, lang)


def make_vars(rng: random.Random) -> dict[str, str]:
    return {
        "FN": rng.choice([
            "solve", "find_index", "compute", "handle_request", "safe_call",
            "group_items", "load_data", "process", "build_index", "run_task",
            "binary_search", "quick_sort", "fetch_json", "retry_task",
        ]),
        "NAME": rng.choice(NAMES),
        "COLOR": rng.choice(COLORS),
        "TABLE": rng.choice(TABLES),
        "URL": rng.choice(URLS),
        "TITLE": rng.choice(["Quick Guide", "Code Notes", "Example", "Overview", "Tips"]),
        "N": str(rng.randint(5, 500)),
        "M": str(rng.randint(1, 100)),
    }


def inject_vars(text: str, variables: dict[str, str]) -> str:
    for key, value in variables.items():
        text = text.replace("%" + key + "%", value)
    return text


def render_example(lang: str, rng: random.Random) -> dict[str, Any]:
    templates = TEMPLATES[lang]
    template = rng.choice(templates)
    variables = make_vars(rng)
    instruction = inject_vars(template[rng.choice(["zh", "en"])], variables)
    code = inject_vars(template["code"], variables)

    if rng.random() < 0.55:
        marker = COMMENTS.get(lang, "#")
        note = rng.choice([
            "Generated example for practice.",
            "练习示例：可直接修改后复用。",
            "Keep it simple and readable.",
            "注意边界条件与异常处理。",
        ])
        if marker == "<!--":
            code = f"<!-- {note} -->\n" + code
        elif marker == "/*":
            code = f"/* {note} */\n" + code
        else:
            code = f"{marker} {note}\n" + code

    response = f"```{FENCES.get(lang, lang)}\n{code}\n```"
    text = format_training_example(instruction, response, lang=lang, source="synthetic")
    return {"source": "synthetic", "lang": lang, "text": text}


def render_identity_pair(question: str, answer: str, rng: random.Random) -> dict[str, Any]:
    prefix = rng.choice(["", "请回答：", "用户问：", "Question: "])
    instruction = prefix + question
    text = format_training_example(instruction, answer, lang="text", source="identity")
    return {"source": "identity", "lang": "text", "text": text}


def existing_bytes(out_dir: Path) -> tuple[int, int]:
    files = sorted(out_dir.glob("synthetic-*.jsonl"))
    return sum(p.stat().st_size for p in files), len(files)


def existing_examples(out_dir: Path) -> int:
    count = 0
    for path in sorted(out_dir.glob("synthetic-*.jsonl")):
        with path.open("rb") as handle:
            for _ in handle:
                count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description="生成多语言代码训练数据（JSONL 分片）")
    parser.add_argument("--out-dir", default=str(PROJECT_ROOT / "data" / "raw" / "synthetic"))
    parser.add_argument("--target-bytes", default="5GB", help="目标总字节数，支持 5GB / 500MB")
    parser.add_argument("--shard-bytes", default="64MB")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--languages", default=",".join(DEFAULT_LANGS))
    parser.add_argument("--identity-file", default=str(PROJECT_ROOT / "xunlian.json"))
    parser.add_argument("--identity-every", type=int, default=200, help="每 N 条插入一条身份问答")
    parser.add_argument("--max-examples", type=int, default=0, help="0 表示不限制")
    parser.add_argument("--reset", action="store_true", help="先删除本目录下的 synthetic-*.jsonl")
    parser.add_argument("--sample", action="store_true", help="快速生成约 2MB 样例")
    args = parser.parse_args()

    target = 2 * 1024 ** 2 if args.sample else parse_size(args.target_bytes)
    shard_target = parse_size(args.shard_bytes)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.reset:
        for path in out_dir.glob("synthetic-*.jsonl"):
            path.unlink()

    current, shard_count = existing_bytes(out_dir)
    if current >= target:
        print(f"已有 {current} 字节 >= 目标 {target}，无需生成。")
        return

    prior_examples = 0 if args.reset else existing_examples(out_dir)
    print(f"已有 {prior_examples} 条样本，随机种子偏移 {prior_examples}（避免续写重复）。")

    langs = [normalize_lang(x) for x in args.languages.split(",") if x.strip()]
    langs = [x for x in langs if x in TEMPLATES]
    if not langs:
        raise SystemExit("没有可用的语言，请检查 --languages。")
    weights = [LANG_WEIGHTS.get(x, 5) for x in langs]

    identity_pairs = load_identity_pairs(args.identity_file)
    rng = random.Random(args.seed + prior_examples)

    shard_index = shard_count
    shard_path = out_dir / f"synthetic-{shard_index:05d}.jsonl"
    shard_size = shard_path.stat().st_size if shard_path.exists() else 0
    handle = shard_path.open("a", encoding="utf-8")

    written = current
    examples = 0
    started = time.time()
    print(f"开始生成：目标 {target} 字节，已有 {current} 字节，语言 {len(langs)} 种。")

    try:
        while written < target and (args.max_examples == 0 or examples < args.max_examples):
            if identity_pairs and args.identity_every > 0 and examples % args.identity_every == 0:
                q, a = rng.choice(identity_pairs)
                record = render_identity_pair(q, a, rng)
            else:
                lang = rng.choices(langs, weights=weights, k=1)[0]
                record = render_example(lang, rng)

            line = json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
            encoded = line.encode("utf-8")
            handle.write(line)
            shard_size += len(encoded)
            written += len(encoded)
            examples += 1

            if shard_size >= shard_target and written < target:
                handle.close()
                shard_index += 1
                shard_path = out_dir / f"synthetic-{shard_index:05d}.jsonl"
                shard_size = 0
                handle = shard_path.open("w", encoding="utf-8")

            if examples % 5000 == 0:
                handle.flush()
                elapsed = max(time.time() - started, 0.001)
                print(f"  已写 {examples} 条 / {human_size(written)}，速度 {human_size(int(written / elapsed))}/s")
    finally:
        handle.close()

    print(f"完成：新增 {examples} 条，总大小 {human_size(written)}，目录 {out_dir}")


if __name__ == "__main__":
    main()
