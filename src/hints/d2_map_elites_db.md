lede: AlphaEvolve / OpenEvolve 的程序库决定了搜索是“一路爬山”还是“保持多样性”：多个隔离的岛，每个岛一张 MAP-Elites 网格，每格只留最好的；每隔几代把各岛的精英复制给邻居。评测很贵，相同代码只评一次。
# D2 · MAP-Elites 程序库：岛屿、精英替换、迁移

## 题面速览

- **在系统中的位置**：OpenEvolve 的 [[openevolve:openevolve/database.py@ProgramDatabase|ProgramDatabase]]：加入程序在 [[openevolve:openevolve/database.py@ProgramDatabase._add|_add]]，比较在 [[openevolve:openevolve/database.py@ProgramDatabase._is_better|_is_better]] / [[openevolve:openevolve/database.py@ProgramDatabase._program_rank_key|_program_rank_key]]，迁移在 [[openevolve:openevolve/database.py@ProgramDatabase.migrate_programs|migrate_programs]] 和 [[openevolve:openevolve/database.py@ProgramDatabase._migrate_one|_migrate_one]]。
- **你要实现**：`ProgramDB`（cell、better、add、get、island_members、best、end_generation、should_migrate、migrate）和 `EvalCache`。`Program` 已经给出。
- **难点在这几条规则**：
  1. 子代继承父代的岛；显式指定的目标岛优先。
  2. 同一格子只留更好的；评测失败的永远排在有效分数之后；平局保留原住民。
  3. 迁移先规划、后执行；迁移副本不再迁移；目标岛有相同代码就跳过。
  4. 两个岛时，左右邻居是同一个岛，只发一次。

**验收要点**：分箱与截断 · 比较规则 · 同格替换与拒绝 · 不同格共存 · 子代继承岛 · best 的平局与全失败 · 迁移时机 · 迁移副本可能顶掉原住民 · 副本不再迁移 · 两个岛与重复代码 · 单岛不迁移 · 评测缓存 · 600 步随机搜索后每格最多一个程序。

## 直觉与类比

::: callout analogy 群岛上的物种
几座岛彼此隔离，各自演化（岛屿）。每座岛按“体型 × 速度”划分生态位（网格），每个生态位只能活一个物种，新来的更强才能取代它。偶尔有几只最强的个体漂到相邻的岛上（迁移），带去新基因；但漂过去的个体不会再漂走，否则最强的物种会迅速占满所有岛，多样性就没了。
:::

## 图解：一次 add 和一次 migrate

::: flow 程序库的两条主路径
cfg cw=195 rh=96 nw=160
n new 0 0 "新程序" "score, features" k=dark
n isl 1 0 "选岛" "目标 > 父代 > 当前" k=acc
n cell 2 0 "算格子" "分箱 + 截断" k=acc
n rep 3 0.5 "替换或拒绝" "更好才替换" k=warn
n plan 1 1 "规划迁移者" "每岛 top-k 非副本" k=vio
n mig 2 1 "复制到邻岛" "跳过相同代码" k=vio
e new -> isl
e isl -> cell
e cell -> rep
e plan -> mig
e mig -> rep
cap: 迁移副本也走 add，同样受格子替换规则约束——所以副本可能顶掉邻岛同格的原住民。
:::

## 逐步演示

::: steps 3 个岛、4×4 网格、migration_rate = 0.5
::: flow
cfg cw=190 rh=84 nw=140
n i0 0 0 "岛 0" "a(5.0), b(1.0)" k=acc
n i1 1 0 "岛 1" "c(2.0)" k=acc
n i2 2 0 "岛 2" "空" k=ghost
e i0 -> i1 "a"
e i1 -> i2
:::
--- step 同格替换 {hl=i0}
单岛时 add(a=1.0) → 岛 0；add(b=0.5) 落在同一格且更差 → 返回 None，不存入；add(c=2.0) 同格更好 → 替换 a，库里只剩 c。
--- step 规划迁移 {hl=i0,i1}
岛 0 的非副本 [a, b]，k = max(1, int(2×0.5)) = 1 → a 发往岛 1、岛 2；岛 1 的 [c]，k = 1 → c 发往岛 2、岛 0。
--- step 执行迁移 {hl=i1,i2}
a@1 落在岛 1 与 c 相同的格子，5.0 > 2.0 → 替换 c；a@2 进入岛 2。轮到 c 的两次迁移时，c 已经不在库里，跳过。结果：岛 0 `[a, b]`，岛 1 `[a@1]`，岛 2 `[a@2]`。
--- step 再迁移一次 {hl=i0,i1,i2}
岛 0 仍发 a，但岛 1、岛 2 已有相同代码，跳过；岛 1、2 只有副本，没有迁移者。库不变。
:::

## 易错点

- **失败的评测分数当 0 参与比较。** 一个报错程序会顶掉一个分数为负的有效程序；`test_better_ranks_failed_evaluations_last_and_keeps_incumbent_on_ties` 会抓到。
- **平局替换。** 同分程序来回替换，浪费迁移名额。
- **边迁移边选迁移者。** 岛刚收到的副本占了它自己的名额，或者在原住民迁出前把它们挤掉。
- **副本再次迁移。** 最强程序很快复制到所有岛，多样性消失。
- **两个岛时发两次。** 第二次会因为重复代码被跳过，但先要把目标去重。
- **被拒的程序仍留在库里**（`get` 能取到）。
- **用 `hash()` 作缓存 key。** Python 的字符串哈希每个进程不同；直接用代码字符串或稳定的哈希。

## 三级提示

::: hint 1 I/O 示例与关键问题
```python
d = ProgramDB(3, {"length": (0, 100), "speed": (0.0, 1.0)}, 4, 2, 0.5)
d.cell({"length": 49, "speed": 0.5})    # (1, 2)
d.add(P("a", 1.0)); d.add(P("b", 0.5)); d.add(P("c", 2.0))   # 0, None, 0
d.island_members(0)                      # ['c']
```

#### 关键问题

1. 为什么失败的评测要排在所有有效分数之后，而不是当作 0 分？
2. 迁移为什么必须“先规划、后执行”？
3. 迁移副本为什么不能再迁移？
4. 特征的分箱范围固定好，还是随数据自适应好？
:::

::: hint 2 思路与常见坑
- 状态：`programs: {id: Program}`，`grids: [ {cell: id} ] × n_islands`，`generations`，`last_migration_gen`，自增序号（记录加入顺序）。
- `add`：定岛 → 算格子 → 比较 → 替换时删除旧程序 → 记录岛和序号。
- 排序键：`(score is not None, score or 0, -序号)`。
- `migrate`：对每个岛收集非副本、排序、取 k 个，目标 `{(i+1)%n, (i-1)%n}` 去重，存进计划；再逐个执行：源程序不在了就跳过，目标岛有相同代码就跳过，否则复制、`add(copy, target_island=t)`。
:::

::: hint 3 详解：答案
::: answer 关键问题答案
1. 评测失败（编译错误、超时）的程序可能返回 `{"combined_score": 0}`。若当作 0 分，它会比一个分数为负的有效程序“更好”（例如 loss = −5），顶掉有效解。OpenEvolve 的 `_program_rank_key` 就是为修这个问题加的。
2. 边迁移边选，岛 B 刚收到的副本可能被选为 B 的迁移者（占名额），或者在 B 自己的程序迁出之前就把它们挤出格子。先规划可以让每个岛的迁移者都来自迁移前的原住民。
3. 副本再迁移，最好的程序几轮之内就会复制到所有岛，岛屿隔离失去意义，搜索退化成单一种群的爬山。
4. 固定范围简单、可复现，但范围设错时程序挤在边上几个格子。OpenEvolve 对自定义指标会动态更新统计并缩放（`_update_feature_stats`），代价是格子的含义会随时间漂移。
:::
:::

## 参考解

::: solution solutions/d2_map_elites_db.py
{{code: solutions/d2_map_elites_db.py}}
:::

## 面试官追问 & 对照源码

- OpenEvolve 加入新程序前还有“新颖性检查”（embedding 相似度 + 可选的 LLM 判断）：[[openevolve:openevolve/database.py@ProgramDatabase._is_novel|_is_novel]]。它放在评测之前还是之后更省钱？
- 父代采样在“探索 / 利用 / 随机”之间切换：[[openevolve:openevolve/database.py@ProgramDatabase._sample_parent|_sample_parent]]。如果只做利用会怎样？
- 用 OpenEvolve 去打 Kaggle 的 Squares in Squares 或者搜一个 kernel：特征维度你会选什么？评测器的正确性检查怎么防止 LLM 钻空子？
- 并行评测时，多个 worker 同时往库里加程序。哪些操作需要加锁？OpenEvolve 怎么处理并发？
