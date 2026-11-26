# 废纸磅房估重服务 (FastAPI)

录入一组**整数回归树**（阈值、叶值均为整数），在固定毛重与纸类下，对一个
**含水率整数刻度区间**求“修正估重”：

- 原估重 `f(x)` = 各棵树在含水率刻度 `x` 命中的叶值之和（整数）；
- 修正值 `g(x)` 必须随含水率**单调不增**；
- 录入的实测干重锚点 `(a, d)` 处必须严格取实测值 `g(a) = d`；
- 在以上约束下，使每个整数刻度等权的平方偏差和
  `Σ (g(x) − f(x))²` 最小；修正值可以是小数；
- 区间最多含 **10 亿个整数**，求解**不逐点展开**；
- 补录锚点后增量重算；锚点相互矛盾时**拒绝补录、原结果原样保留**。

## 目录结构

```
app/
  models.py    Pydantic 请求/响应模型与输入校验 (整数强约束、10 亿上限)
  trees.py     整数回归树求值、阈值收集、结构校验
  solver.py    核心求解器: 分段 + 锚点屏障 + 有界 PAVA (Fraction 精确运算)
  storage.py   进程内任务存储、补录事务 (先草稿重算, 失败不替换)
  main.py      FastAPI 路由
tests/         pytest: 300 组随机实例与精确暴力 DP 最优解交叉验证等 22 项
scripts/demo.py  仅标准库的端到端演示
Dockerfile, docker-compose.yml, requirements*.txt
```

## 算法说明（为什么能处理 10 亿刻度）

1. **分段常数**：树对含水率的分裂规则是 `x <= t 走左子树`，阶跃只发生在
   `t+1`。把所有树的含水率阈值（去重后 `T` 个）与锚点位置作为切点，
   整个区间被切成 `O(T + A)` 个段，每段内 `f` 为常数、每段权重为整数长度。
   求解只遍历这些段，与区间内整数个数无关。
2. **锚点屏障**：锚点独占单刻度段且值不可变。先校验相邻锚点
   `d_i >= d_{i+1}`，不满足即锚点矛盾。
3. **有界单调回归**：相邻锚点之间的自由段独立求解，盒边界为左右锚点值
   （区间两端无界）。先跑标准 PAVA 得到不增块均值，再把越上/下界的端部块
   钳到边界常量——这是盒约束凸投影的精确最优解，全局 SSE 最小。
4. **精确数值**：权重、求和、均值全部用 `fractions.Fraction`，仅 HTTP
   输出时转 `float`，因此修正值可以是小数且锚点值严格精确。
5. **查询**：解保存为块右端点数组，查询刻度用二分定位，`O(log 段数)`。

## HTTP 接口

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `POST` | `/tasks` | 创建估重任务（可带初始锚点） |
| `GET`  | `/tasks` | 列出任务摘要 |
| `GET`  | `/tasks/{id}` | 任务详情 |
| `GET`  | `/tasks/{id}/estimate?moisture=x` | 查询刻度 `x` 的原估重与修正值 |
| `POST` | `/tasks/{id}/anchors` | 补录锚点；矛盾返回 `409` 且不改变原结果 |
| `GET`  | `/tasks/{id}/anchors` | 查看当前锚点 |
| `GET`  | `/health` | 健康检查 |

交互式文档：启动后访问 `http://localhost:8000/docs`（Swagger UI）。

### 请求体示例

```json
{
  "gross_weight": 1000,
  "paper_type": "OCC",
  "moisture_feature": "moisture",
  "base_features": {},
  "lo": 0,
  "hi": 999999999,
  "trees": [
    {
      "feature": "moisture",
      "threshold": 5,
      "left": {"value": 100},
      "right": {
        "feature": "moisture",
        "threshold": 9,
        "left": {"value": 80},
        "right": {"value": 60}
      }
    }
  ],
  "anchors": [
    {"moisture": 8, "measured_dry_weight": 92.5}
  ]
}
```

节点二选一：叶节点 `{"value": 整数}`；分裂节点
`{"feature", "threshold"(整数), "left", "right"}`。
树可引用 `base_features` 中的固定特征、自动注入的 `gross_weight`，
以及 `moisture_feature` 指定的含水率特征；引用缺失特征返回 `422`。

### 矛盾判定与状态码

- 同刻度重复补录但数值不同 → `409 anchor_contradiction`；
- 新锚点与既有锚点无法满足单调不增（相邻锚点值递增）→ `409`；
- 同刻度同值重复提交 → 幂等无操作，返回 `200`；
- 创建时自带矛盾锚点、区间超 10 亿、叶值/阈值非整数等 → `422`。
- 任何 `409` 都先在草稿上重算，确认失败后**不替换**现有解。

## 用 Docker Compose 启动

```bash
docker compose up --build
# 服务监听 http://localhost:8000, 文档 http://localhost:8000/docs
```

健康检查已内置在镜像与 compose 配置中。

## 本地无 Docker 运行（开发/自测）

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-dev.txt   # 含 pytest
.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000
# 另开终端:
.venv/bin/python scripts/demo.py
.venv/bin/python -m pytest --cov=app -q
```

## 自测结果

- `pytest` 22 项全部通过，覆盖率 94%（见交付说明）。
- 求解器在 300 组随机小实例上与**精确暴力动态规划**的最小 SSE 逐项一致
  （容差 1e-8），并校验单调性与锚点精确性。
- 10 亿刻度区间实测：求解仅产生个位数分段、毫秒级返回。
- `scripts/demo.py` 对真实 HTTP 服务跑通“补测前查询 → 补录 → 补测后查询
  → 两类矛盾补录被 409 拒绝 → 原结果保留”的完整链路。

## 已知限制 / 未完成项

- 任务与锚点保存在**进程内存**，重启即清空；多副本部署不共享状态。
  如需持久化/水平扩展，需接数据库并把分段解序列化存储。
- 无鉴权与多租户隔离，定位为磅房内网服务。
- 实测干重锚点接受整数或小数；回归树的阈值与叶值按需求严格限定为整数。
